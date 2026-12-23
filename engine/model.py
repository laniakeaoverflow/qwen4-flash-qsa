"""Model adaptation utilities for Qwen4-35B-A3B R9 single-H200 training.

Key engineering components:
  1. `grouped_mm_experts_forward`: zero-copy `torch._grouped_mm` 256-expert dispatch with an
     atomic-free forward expert combine (collision-free `inv_order` bijection + FP32 `.sum(dim=1)`).
     NOTE on scope of determinism:
       - Forward expert combine eliminates the BF16 `index_add_` atomic race (which otherwise causes
         run-to-run element drift and non-zero KL at zero adapter perturbation).
       - Input-gather backward (`hidden_states.index_select(0, tok_idx)`) still routes through
         PyTorch's `index_add_` backward for repeated token destinations, so full MoE backward is
         NOT claimed to be bitwise deterministic.
       - `torch.bincount` introduces a known implicit host synchronization on PyTorch 2.14 CUDA.
  2. `patch_bf16_cast_lora`: keeps FP32 LoRA master weights, FP32 grads, and FP32 AdamW while casting
     LoRA A/B to BF16 inside each segment forward; strictly asserts `lora_dropout == 0.0`.
"""
from __future__ import annotations

import gc
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

QSA_ONLY_LORA_TARGET_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
)

DEFAULT_LORA_TARGET_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.out_proj",
    ".mlp.shared_expert.gate_proj",
    ".mlp.shared_expert.up_proj",
    ".mlp.shared_expert.down_proj",
)

_SHARD_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


@dataclass(frozen=True)
class SuffixShardPlan:
    """Minimal shard loading plan skipping L0..L(start_layer-1), visual, embed, and CPU PLE shards."""

    start_layer: int
    total_shards: int
    required_shards: tuple[str, ...]
    skipped_shards: tuple[str, ...]
    required_keys_count: int
    skipped_keys_count: int
    skipped_ple_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_suffix_shard_plan(
    snapshot_dir: str | Path,
    *,
    start_layer: int = 16,
) -> SuffixShardPlan:
    """Inspect `model.safetensors.index.json` to determine which shards are needed for L(start_layer)..L39.

    Eliminates reading the 40.96 GB PLE shards, L0..L(start_layer-1) weights, visual encoder, and
    `embed_tokens` when running suffix-only RL or cross-engine replay with captured `h15`.
    """
    snap = Path(snapshot_dir)
    index_path = snap / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing safetensors index: {index_path}")
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

    all_shards = set(weight_map.values())
    req_shards: set[str] = set()
    req_keys = 0
    skip_keys = 0
    ple_keys: list[str] = []

    for key, shard in weight_map.items():
        if ".ngram_embedding" in key or ".ple." in key:
            ple_keys.append(key)
            skip_keys += 1
            continue
        if ".visual." in key or key.startswith("visual.") or "embed_tokens" in key:
            skip_keys += 1
            continue
        m = _SHARD_LAYER_RE.search(key)
        if m is not None:
            li = int(m.group(1))
            if li < start_layer:
                skip_keys += 1
                continue
        req_shards.add(shard)
        req_keys += 1

    skipped = sorted(all_shards - req_shards)
    return SuffixShardPlan(
        start_layer=start_layer,
        total_shards=len(all_shards),
        required_shards=tuple(sorted(req_shards)),
        skipped_shards=tuple(skipped),
        required_keys_count=req_keys,
        skipped_keys_count=skip_keys,
        skipped_ple_keys=tuple(sorted(ple_keys)),
    )


class MoERouteContext:
    """Explicit span-addressed per-layer controller for capturing and replaying MoE Top-K routes.

    Why explicit `(start, end)` spans instead of an implicit cursor?
      - `gdn_layer_backward_segmented` walks segments in reverse order (`len(spans)-1 .. 0`),
        and skipped-layer activation recomputation invokes an extra forward pass on `pos - 1`.
      - Addressing `replay_routes[layer_idx][start:end]` via `set_span(layer_idx, s, e)` guarantees
        exact token-to-route alignment under forward, reverse-segment backward, and recomputation.
    """

    def __init__(
        self,
        *,
        capture: bool = False,
        replay_routes: dict[int, torch.Tensor] | None = None,
        replay_weights: dict[int, torch.Tensor] | None = None,
    ) -> None:
        self.capture = bool(capture)
        self.replay_routes: dict[int, torch.Tensor] = (
            {int(k): v.detach().cpu().contiguous() for k, v in replay_routes.items()}
            if replay_routes is not None
            else {}
        )
        self.replay_weights: dict[int, torch.Tensor] = (
            {int(k): v.detach().cpu().contiguous() for k, v in replay_weights.items()}
            if replay_weights is not None
            else {}
        )
        self._active_spans: dict[int, tuple[int, int]] = {}
        self._captured_indices: dict[int, dict[int, torch.Tensor]] = {}
        self._captured_weights: dict[int, dict[int, torch.Tensor]] = {}

    def set_span(self, layer_idx: int, start: int, end: int) -> None:
        self._active_spans[int(layer_idx)] = (int(start), int(end))

    def clear_spans(self) -> None:
        self._active_spans.clear()

    def clear_captures(self) -> None:
        self._captured_indices.clear()
        self._captured_weights.clear()

    def reset_all(self) -> None:
        self.clear_spans()
        self.clear_captures()

    def step_layer(
        self,
        layer_idx: int,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        *,
        router_logits: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        gate_mod: nn.Module | None = None,
        norm_topk_prob: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply explicit span capture and optional replay override for `layer_idx`.

        When `layer_idx in self.replay_routes` and `layer_idx not in self.replay_weights`,
        this ALWAYS recomputes differentiable router weights gathered at the replayed expert IDs
        (from `router_logits` or `(hidden_states, gate_mod)`). It never pairs replayed expert IDs
        with stale native top-K weights.
        """
        M = int(top_k_index.shape[0])
        cur, end = self._active_spans.get(layer_idx, (0, M))
        if (end - cur) != M:
            raise ValueError(
                f"MoERouteContext span mismatch on L{layer_idx}: active span [{cur}:{end}) has length "
                f"{end - cur}, but MoE received M={M} tokens"
            )

        if self.capture:
            self._captured_indices.setdefault(layer_idx, {})[cur] = top_k_index.detach().cpu().to(torch.int64)
            self._captured_weights.setdefault(layer_idx, {})[cur] = top_k_weights.detach().cpu().to(torch.float32)

        if layer_idx not in self.replay_routes:
            return top_k_index, top_k_weights

        src_idx = self.replay_routes[layer_idx]
        t_avail = int(src_idx.shape[0])
        if cur >= t_avail:
            return top_k_index, top_k_weights

        take_end = min(end, t_avail)
        n_rep = take_end - cur
        rep_idx = src_idx[cur:take_end].to(device=top_k_index.device, dtype=top_k_index.dtype)
        if n_rep < M:
            out_idx = top_k_index.clone()
            out_idx[:n_rep].copy_(rep_idx)
        else:
            out_idx = rep_idx

        if layer_idx in self.replay_weights:
            src_w = self.replay_weights[layer_idx]
            rep_w = src_w[cur:take_end].to(device=top_k_weights.device, dtype=top_k_weights.dtype)
        else:
            logits = router_logits
            if logits is None:
                if hidden_states is None or gate_mod is None or not hasattr(gate_mod, "weight"):
                    raise ValueError(
                        f"MoERouteContext replay on L{layer_idx} requires either explicit `replay_weights`, "
                        "`router_logits`, or `(hidden_states, gate_mod)` so replayed expert IDs are never "
                        "paired with mismatched native top-K weights."
                    )
                h_flat = hidden_states.reshape(-1, int(gate_mod.weight.shape[1]))
                gate_w = gate_mod.weight.to(device=h_flat.device, dtype=h_flat.dtype)
                gate_b = getattr(gate_mod, "bias", None)
                if gate_b is not None:
                    gate_b = gate_b.to(device=h_flat.device, dtype=h_flat.dtype)
                logits = F.linear(h_flat, gate_w, gate_b)
            rep_w = recompute_replayed_gate_weights(
                logits[:n_rep],
                rep_idx,
                norm_topk_prob=norm_topk_prob,
                out_dtype=top_k_weights.dtype,
            )

        if n_rep < M:
            out_w = torch.cat([rep_w, top_k_weights[n_rep:]], dim=0)
        else:
            out_w = rep_w

        return out_idx, out_w

    def get_captured_routes(self) -> dict[int, torch.Tensor]:
        out: dict[int, torch.Tensor] = {}
        for li, by_start in sorted(self._captured_indices.items()):
            out[li] = torch.cat([by_start[s] for s in sorted(by_start)], dim=0).contiguous()
        return out

    def get_captured_weights(self) -> dict[int, torch.Tensor]:
        out: dict[int, torch.Tensor] = {}
        for li, by_start in sorted(self._captured_weights.items()):
            out[li] = torch.cat([by_start[s] for s in sorted(by_start)], dim=0).contiguous()
        return out


def recompute_replayed_gate_weights(
    router_logits: torch.Tensor,   # [M, E]
    replayed_expert_ids: torch.Tensor,  # [M, K] int64
    *,
    norm_topk_prob: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Gather exact differentiable softmax probabilities from `router_logits` at `replayed_expert_ids`."""
    probs = F.softmax(router_logits.float(), dim=-1)
    gathered = probs.gather(-1, replayed_expert_ids.to(device=probs.device, dtype=torch.int64))
    if norm_topk_prob:
        denom = gathered.sum(dim=-1, keepdim=True).clamp(min=1e-20)
        gathered = gathered / denom
    return gathered.to(out_dtype if out_dtype is not None else router_logits.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope_single(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    c = cos.unsqueeze(unsqueeze_dim)
    s = sin.unsqueeze(unsqueeze_dim)
    rd = c.shape[-1]
    t_r, t_n = t[..., :rd], t[..., rd:]
    return torch.cat(((t_r * c) + (_rotate_half(t_r) * s), t_n), dim=-1)


def grouped_mm_experts_forward(
    experts_mod: nn.Module,
    hidden_states: torch.Tensor,   # [M, H]
    top_k_index: torch.Tensor,     # [M, K]
    top_k_weights: torch.Tensor,   # [M, K]
    *,
    combine_mode: str = "bijection_fp32",
) -> torch.Tensor:
    """Execute 256-expert MoE via `torch._grouped_mm` with configurable expert combine.

    `combine_mode`:
      - `"bijection_fp32"` (production default): atomic-free forward combine using collision-free
        inverse permutation `inv_order` + FP32 `.sum(dim=1)` reduction.
      - `"bf16_index_add"`: diagnostic baseline reproducing BF16 `index_add_` atomic drift.
      - `"fp32_index_add"`: diagnostic baseline isolating FP32 `index_add_` vs bijection combine.
    """
    M, H = hidden_states.shape
    K = int(top_k_index.shape[1])
    E = int(experts_mod.num_experts)

    flat_exp = top_k_index.reshape(-1)
    flat_w = top_k_weights.reshape(-1)
    order = torch.argsort(flat_exp, stable=True)
    tok_idx = order // K
    # Known PyTorch 2.14 CUDA limitation: torch.bincount performs an implicit host sync.
    counts = torch.bincount(flat_exp, minlength=E)
    offs = counts.cumsum(0).to(torch.int32)

    x_sorted = hidden_states.index_select(0, tok_idx)
    w_gu_t = experts_mod.gate_up_proj.transpose(1, 2)
    w_dn_t = experts_mod.down_proj.transpose(1, 2)
    gu = torch._grouped_mm(x_sorted, w_gu_t, offs=offs)
    gate, up = gu.chunk(2, dim=-1)
    act = experts_mod.act_fn(gate) * up
    out_sorted = torch._grouped_mm(act, w_dn_t, offs=offs)
    out_sorted = out_sorted * flat_w.index_select(0, order).unsqueeze(-1).to(out_sorted.dtype)

    if combine_mode == "bijection_fp32":
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
        return (
            out_sorted.index_select(0, inv_order)
            .view(M, K, H)
            .sum(dim=1, dtype=torch.float32)
            .to(hidden_states.dtype)
        )
    if combine_mode == "bf16_index_add":
        out = torch.zeros((M, H), device=hidden_states.device, dtype=hidden_states.dtype)
        out.index_add_(0, tok_idx, out_sorted.to(hidden_states.dtype))
        return out
    if combine_mode == "fp32_index_add":
        out = torch.zeros((M, H), device=hidden_states.device, dtype=torch.float32)
        out.index_add_(0, tok_idx, out_sorted.float())
        return out.to(hidden_states.dtype)
    raise ValueError(f"Unknown combine_mode: {combine_mode!r}")


def patch_moe_grouped_mm(
    layers: nn.ModuleList,
    layer_indices: list[int],
    enable: bool = True,
    *,
    combine_mode: str = "bijection_fp32",
    route_ctx: MoERouteContext | None = None,
) -> None:
    """Patch MoE expert blocks on selected layers to use atomic-free combine and exact MoE-R3 replay."""
    for li in layer_indices:
        mlp = layers[li].mlp
        exp = mlp.experts
        gate_mod = getattr(mlp, "gate", None)
        norm_topk_prob = bool(
            getattr(gate_mod, "norm_topk_prob", getattr(mlp, "norm_topk_prob", True))
        )
        if not hasattr(exp, "_orig_eager_forward"):
            exp._orig_eager_forward = exp.forward
        if enable:
            def _make_fwd(m: nn.Module, layer_id: int, g_mod: nn.Module | None, norm_prob: bool):
                def _fwd(h: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                    if route_ctx is not None:
                        idx, w = route_ctx.step_layer(
                            layer_id,
                            idx,
                            w,
                            hidden_states=h,
                            gate_mod=g_mod,
                            norm_topk_prob=norm_prob,
                        )
                    return grouped_mm_experts_forward(m, h, idx, w, combine_mode=combine_mode)
                return _fwd
            exp.forward = _make_fwd(exp, li, gate_mod, norm_topk_prob)
        else:
            exp.forward = exp._orig_eager_forward


def patch_bf16_cast_lora(model: nn.Module, enable: bool = True) -> int:
    """Cast FP32 LoRA A/B -> BF16 inside each segment call while keeping master weights & grads FP32.

    Enforces `lora_dropout == 0.0` so segmented activation recomputation sees identical outputs.
    """
    from peft.tuners.lora.layer import Linear as LoraLinear

    count = 0
    for mod in model.modules():
        if isinstance(mod, LoraLinear):
            for ak in mod.active_adapters:
                drop_mod = mod.lora_dropout[ak]
                p_drop = float(getattr(drop_mod, "p", 0.0))
                if p_drop != 0.0:
                    raise ValueError(
                        f"lora_dropout={p_drop} != 0.0 is forbidden under segmented recomputation!"
                    )
            if not hasattr(mod, "_orig_peft_forward"):
                mod._orig_peft_forward = mod.forward
            if enable:
                def _make_bf16_lora_fwd(m: LoraLinear):
                    active_key = m.active_adapters[0]
                    lora_A = m.lora_A[active_key]
                    lora_B = m.lora_B[active_key]
                    scaling = float(m.scaling[active_key])
                    base_layer = m.get_base_layer()

                    def _fwd(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                        res = base_layer(x, *args, **kwargs)
                        if m.disable_adapters or m.merged:
                            return res
                        dt = x.dtype
                        h_a = F.linear(x, lora_A.weight.to(dt))
                        delta = F.linear(h_a, lora_B.weight.to(dt))
                        return res + delta * scaling

                    return _fwd

                mod.forward = _make_bf16_lora_fwd(mod)
            else:
                mod.forward = mod._orig_peft_forward
            count += 1
    return count


def get_fla_delta_fn():
    """Return FLA Triton `chunk_gated_delta_rule` wrapped for Qwen4 GQA head broadcast."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_dr

    def _fn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw: Any):
        if q.shape[2] != v.shape[2]:
            rep = v.shape[2] // q.shape[2]
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)
        return fla_dr(q, k, v, **kw)

    return _fn


def select_lora_target_modules(
    model: nn.Module,
    *,
    start_layer: int = 16,
    target_suffixes: tuple[str, ...] = DEFAULT_LORA_TARGET_SUFFIXES,
) -> list[str]:
    """Select exact L16..L39 non-routed linear targets for FP32 LoRA."""
    targets: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if ".layers." not in name or ".experts." in name or ".gate." in name:
            continue
        if not any(name.endswith(sfx) for sfx in target_suffixes):
            continue
        # Parse layer index strictly
        after = name.split(".layers.", 1)[1]
        layer_idx = int(after.split(".", 1)[0])
        if layer_idx >= start_layer:
            targets.append(name)
    return sorted(targets)


def load_suffix_model_with_fp32_lora(
    snapshot_dir: str | Path,
    *,
    start_layer: int = 16,
    lora_r: int = 32,
    lora_alpha: int = 64,
    seed: int = 42,
    init_nonzero_b_std: float = 0.0,
    target_suffixes: tuple[str, ...] = DEFAULT_LORA_TARGET_SUFFIXES,
    combine_mode: str = "bijection_fp32",
    route_ctx: MoERouteContext | None = None,
) -> tuple[nn.Module, list[tuple[str, nn.Parameter]], dict[str, Any]]:
    """Load Qwen4-35B-A3B L16..L39 to GPU, discard L0..L15/visual/embed, and attach FP32 LoRA.

    Returns `(peft_model, named_trainable_fp32, load_stats)`.
    """
    from accelerate.hooks import remove_hook_from_module
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen4MoeForConditionalGeneration

    snap = Path(snapshot_dir).resolve()
    index_data = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    ple_mods = sorted(
        {k.split(".ngram_embedding")[0] + ".ngram_embedding" for k in index_data["weight_map"] if ".ngram_embedding" in k}
    )
    device_map = {"": 0} | {pm: "cpu" for pm in ple_mods}

    t0 = time.perf_counter()
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(snap),
        dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    lm = model.model.language_model
    for p in model.parameters():
        p.requires_grad = False
    for li in range(start_layer):
        lm.layers[li] = nn.Identity()
    if hasattr(model.model, "visual"):
        model.model.visual = nn.Identity()
    lm.embed_tokens = nn.Identity()
    remove_hook_from_module(model, recurse=True)
    gc.collect()
    torch.cuda.empty_cache()

    targets = select_lora_target_modules(
        model, start_layer=start_layer, target_suffixes=target_suffixes
    )
    torch.manual_seed(seed)
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=targets,
            task_type="CAUSAL_LM",
        ),
    )

    named_trainable: list[tuple[str, nn.Parameter]] = []
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
            if init_nonzero_b_std > 0.0 and ".lora_B." in n:
                p.data.normal_(mean=0.0, std=init_nonzero_b_std)
            assert p.dtype == torch.float32, f"LoRA param {n} not FP32"
            assert ".experts." not in n and ".gate." not in n
            named_trainable.append((n, p))

    n_patched = patch_bf16_cast_lora(model, enable=True)
    active_lm = model.get_base_model().model.language_model
    layer_indices = list(range(start_layer, len(active_lm.layers)))
    patch_moe_grouped_mm(
        active_lm.layers,
        layer_indices,
        enable=True,
        combine_mode=combine_mode,
        route_ctx=route_ctx,
    )

    stats = {
        "load_s": round(time.perf_counter() - t0, 2),
        "start_layer": start_layer,
        "num_trainable_layers": len(layer_indices),
        "num_lora_modules": n_patched,
        "num_trainable_tensors": len(named_trainable),
        "num_trainable_params": sum(int(p.numel()) for _, p in named_trainable),
        "vram_after_load_gib": round(torch.cuda.memory_allocated() / (1024**3), 2),
    }
    return model, named_trainable, stats
