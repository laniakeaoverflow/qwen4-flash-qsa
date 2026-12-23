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
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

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


def patch_moe_grouped_mm(layers: nn.ModuleList, layer_indices: list[int], enable: bool = True) -> None:
    """Patch MoE expert blocks on selected layers to use atomic-free forward combine."""
    for li in layer_indices:
        exp = layers[li].mlp.experts
        if not hasattr(exp, "_orig_eager_forward"):
            exp._orig_eager_forward = exp.forward
        if enable:
            def _make_fwd(m: nn.Module):
                return lambda h, idx, w: grouped_mm_experts_forward(m, h, idx, w)
            exp.forward = _make_fwd(exp)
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

    targets = select_lora_target_modules(model, start_layer=start_layer)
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
    patch_moe_grouped_mm(active_lm.layers, layer_indices, enable=True)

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
