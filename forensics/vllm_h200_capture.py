"""Single-H200 in-process vLLM Stage-0 capture, introspection, and 5-level LoRA probe runner.

Runs vLLM with `VLLM_ENABLE_V1_MULTIPROCESSING=0` so hooks can directly inspect the live
`qwen4_exp` model inside the single-GPU worker without modifying upstream vLLM source files:
  - Inspects `layers[15]`, `layers[16]`, `layers[19]` attributes & `fuse_indexer_projection`.
  - Measures same-engine repeatability floor on identical fixed sequences.
  - Captures exact sampled `token_ids`, FP32 `behavior_logprobs`, materialized L16-entry `h15`,
    QSA `topg` block IDs (`L19,23,27,31,35,39`), and MoE Top-8 logical expert IDs (`L16..L39`).
  - Runs the 5-level LoRA diagnostic probe (`base_no_lora`, `lora_enabled_inactive`,
    `lora_zero_delta`, `lora_controlled_nonzero`, `lora_merged_bf16`) and optional $\theta^+$
    re-scoring for deployed policy-update fidelity `E_update`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from forensics.metrics import compute_logprob_discrepancy
from forensics.replay import (
    QWEN4_HC_COUNT,
    QWEN4_HIDDEN_SIZE,
    QWEN4_MOE_TOP_K,
    QWEN4_NUM_EXPERTS,
    QWEN4_SUFFIX_QSA_LAYERS,
    QWEN4_SUFFIX_START,
    REQUIRED_BOUNDARY_CAPTURE_POINT,
    BoundaryProvenance,
    BoundaryState,
    encode_moe_routes_uint8,
)
from forensics.trajectory import CrossEngineTrajectory, PolicyIdentity, save_trajectory


def locate_vllm_model(llm: Any) -> nn.Module:
    """Resolve the underlying PyTorch `nn.Module` from a vLLM `LLM` instance across V0/V1 APIs."""
    # vLLM V1 (VLLM_ENABLE_V1_MULTIPROCESSING=0)
    eng = getattr(llm, "llm_engine", llm)
    candidates = [
        ("engine_core", "engine_core", "model_executor", "driver_worker", "worker", "model_runner", "model"),
        ("engine_core", "engine_core", "model_executor", "driver_worker", "model_runner", "model"),
        ("model_executor", "driver_worker", "worker", "model_runner", "model"),
        ("model_executor", "driver_worker", "model_runner", "model"),
    ]
    for path in candidates:
        cur = eng
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.Module):
            return cur
    raise RuntimeError(
        "Could not locate underlying nn.Module inside vLLM LLM object. "
        "Ensure VLLM_ENABLE_V1_MULTIPROCESSING=0 is set before importing vllm."
    )


def find_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the 40-layer Qwen4 decoder `ModuleList` across vLLM / HF wrappers."""
    for path in (
        ("language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) >= 40:
            return cur
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) == 40:
            return mod
    raise RuntimeError("Could not locate 40-layer Qwen4 decoder ModuleList inside vLLM model")


def introspect_qwen4_vllm_model(model: nn.Module) -> dict[str, Any]:
    """Return a JSON-serializable structural report of Qwen4 vLLM hook points & QSA flags."""
    layers = find_decoder_layers(model)
    info: dict[str, Any] = {
        "model_class": type(model).__name__,
        "num_layers": len(layers),
        "sample_layers": {},
    }
    for li in (0, 3, 15, 16, 19):
        ly = layers[li]
        children = {name: type(child).__name__ for name, child in ly.named_children()}
        attn = getattr(ly, "self_attn", None)
        qsa_info: dict[str, Any] = {}
        if attn is not None:
            qsa_info["attn_class"] = type(attn).__name__
            qsa_info["fuse_indexer_projection"] = getattr(attn, "fuse_indexer_projection", None)
            qsa_info["attn_children"] = {n: type(c).__name__ for n, c in attn.named_children()}
            idx = getattr(attn, "indexer", None)
            if idx is not None:
                qsa_info["indexer_class"] = type(idx).__name__
        mlp = getattr(ly, "mlp", None)
        mlp_children = {n: type(c).__name__ for n, c in mlp.named_children()} if mlp is not None else {}
        info["sample_layers"][f"L{li}"] = {
            "layer_class": type(ly).__name__,
            "children": children,
            "qsa": qsa_info,
            "mlp_children": mlp_children,
        }
    return info


class AdaptiveQwen4VLLMRecorder:
    """Attach non-invasive forward hooks to vLLM's Qwen4 model to capture `h15`, QSA `topg`, and MoE IDs.

    Gracefully adapts to exact submodule names found via `introspect_qwen4_vllm_model`:
      - `h15`: prefers `L16.attn_hyper_connection` (or any child containing `hyper` / `hc` / `combine`)
        and verifies materialized `[T, 4, 2048]` / `[T, 8192]` shape! Also records pre-hook inputs on
        L16 so any pending residual delay is immediately auditable.
      - QSA `topg`: hooks `self_attn.indexer` on suffix QSA layers (`19,23,27,31,35,39`) and extracts
        the `int32` `[M, K]` block-ID tensor from its return value (tensor or tuple).
      - MoE `top-8`: hooks `mlp.experts` or `mlp.gate` on `L16..L39` to capture logical expert IDs as a
        fallback/cross-check alongside vLLM's built-in `return_routed_experts`.
    """

    def __init__(self, model: nn.Module, *, suffix_start: int = QWEN4_SUFFIX_START) -> None:
        self.layers = find_decoder_layers(model)
        self.suffix_start = suffix_start
        self._handles: list[Any] = []
        self.h15_chunks: list[torch.Tensor] = []
        self.l16_raw_input_meta: list[dict[str, Any]] = []
        self.qsa_chunks: dict[int, list[torch.Tensor]] = {li: [] for li in QWEN4_SUFFIX_QSA_LAYERS}
        self.moe_chunks: dict[int, list[torch.Tensor]] = {li: [] for li in range(suffix_start, len(self.layers))}
        self.hook_notes: dict[str, Any] = {}

    def _find_4stream_tensor(self, obj: Any) -> torch.Tensor | None:
        flat_dim = QWEN4_HC_COUNT * QWEN4_HIDDEN_SIZE
        cands: list[torch.Tensor] = []
        if isinstance(obj, torch.Tensor):
            cands.append(obj)
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                if isinstance(item, torch.Tensor):
                    cands.append(item)
        for t in cands:
            if t.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                continue
            if t.ndim == 3 and t.shape[1] == QWEN4_HC_COUNT and t.shape[2] == QWEN4_HIDDEN_SIZE:
                return t.detach().cpu().to(torch.bfloat16).contiguous()
            if t.ndim == 2 and t.shape[1] == flat_dim:
                return t.detach().cpu().to(torch.bfloat16).view(t.shape[0], QWEN4_HC_COUNT, QWEN4_HIDDEN_SIZE).contiguous()
            if t.ndim == 3 and t.shape[0] == 1 and t.shape[2] == flat_dim:
                return t.detach().cpu().to(torch.bfloat16).view(t.shape[1], QWEN4_HC_COUNT, QWEN4_HIDDEN_SIZE).contiguous()
        return None

    def _find_int_2d_tensor(self, obj: Any, *, min_cols: int, max_cols: int) -> torch.Tensor | None:
        cands: list[torch.Tensor] = []
        if isinstance(obj, torch.Tensor):
            cands.append(obj)
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                if isinstance(item, torch.Tensor):
                    cands.append(item)
        for t in cands:
            if t.ndim == 2 and t.dtype in (torch.int32, torch.int64, torch.int16, torch.uint8):
                if min_cols <= int(t.shape[1]) <= max_cols:
                    return t.detach().cpu().contiguous()
        return None

    def attach(self) -> AdaptiveQwen4VLLMRecorder:
        # 1. Hook L16 entry with `with_kwargs=True` (vLLM calls decoder layers with keyword args!)
        # Materialize pending L15 residual via vLLM's own `attn_hyper_connection.combine(...)`.
        l16 = self.layers[self.suffix_start]
        hc_mod = getattr(l16, "attn_hyper_connection", None)
        self.h15_raw_uncombined_chunks: list[torch.Tensor] = []

        if hc_mod is not None and hasattr(hc_mod, "combine"):
            self.hook_notes["h15_hook"] = f"layers[{self.suffix_start}].pre_hook(with_kwargs=True) -> attn_hyper_connection.combine"

            def _l16_pre(_m: nn.Module, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                if len(self.l16_raw_input_meta) < 3:
                    pos_shapes = [tuple(x.shape) if isinstance(x, torch.Tensor) else type(x).__name__ for x in inputs]
                    kw_shapes = {
                        k: (tuple(v.shape) if isinstance(v, torch.Tensor) else type(v).__name__)
                        for k, v in kwargs.items()
                    }
                    self.l16_raw_input_meta.append({"pos": pos_shapes, "kw": kw_shapes})

                h_in = inputs[0] if len(inputs) >= 1 else kwargs.get("hidden_states")
                prev_out = inputs[1] if len(inputs) >= 2 else kwargs.get("prev_block_output")
                prev_inj = inputs[2] if len(inputs) >= 3 else kwargs.get("prev_injection")
                if h_in is None:
                    return
                if prev_out is not None and prev_inj is not None:
                    with torch.no_grad():
                        h_mat = hc_mod.combine(h_in, prev_out, prev_inj)
                    t4 = self._find_4stream_tensor(h_mat)
                    t4_raw = self._find_4stream_tensor(h_in)
                    if t4_raw is not None:
                        self.h15_raw_uncombined_chunks.append(t4_raw)
                else:
                    t4 = self._find_4stream_tensor(h_in)
                if t4 is not None:
                    self.h15_chunks.append(t4)

            self._handles.append(l16.register_forward_pre_hook(_l16_pre, with_kwargs=True))
        else:
            self.hook_notes["h15_hook"] = "NOT_FOUND_AUTOMATICALLY"

        # 2. Hook QSA indexers on suffix QSA layers (`QSAIndexer.forward` returns `(out_int32, main_outputs)`)
        qsa_hooked = []
        for li in QWEN4_SUFFIX_QSA_LAYERS:
            attn = getattr(self.layers[li], "self_attn", None)
            indexer = getattr(attn, "indexer", None) if attn is not None else None
            if indexer is not None and isinstance(indexer, nn.Module):
                qsa_hooked.append(li)

                def _make_qsa_hook(layer_id: int):
                    def _qh(_m: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
                        t_idx = self._find_int_2d_tensor(out, min_cols=1, max_cols=512)
                        if t_idx is not None:
                            self.qsa_chunks[layer_id].append(t_idx.to(torch.int32))

                    return _qh

                self._handles.append(indexer.register_forward_hook(_make_qsa_hook(li)))
        self.hook_notes["qsa_hooked_layers"] = qsa_hooked

        # 3. Hook MoE router (`experts.router.select_experts`) on suffix layers L16..L39
        moe_hooked = []
        self._wrapped_selects: list[tuple[Any, str, Any]] = []
        for li in range(self.suffix_start, len(self.layers)):
            mlp = getattr(self.layers[li], "mlp", None)
            experts = getattr(mlp, "experts", None) if mlp is not None else None
            if experts is None:
                continue
            router = getattr(experts, "router", None)
            target_obj = router if (router is not None and hasattr(router, "select_experts")) else (
                experts if hasattr(experts, "select_experts") else None
            )
            if target_obj is not None:
                moe_hooked.append(li)
                orig_sel = target_obj.select_experts

                def _make_sel_wrap(layer_id: int, fn: Any):
                    def _wrapped(*a: Any, **kw: Any) -> Any:
                        res = fn(*a, **kw)
                        # MoERunner calls `topk_weights, topk_ids = self.router.select_experts(...)`
                        t_exp = self._find_int_2d_tensor(res, min_cols=QWEN4_MOE_TOP_K, max_cols=QWEN4_MOE_TOP_K)
                        if t_exp is not None:
                            self.moe_chunks[layer_id].append(t_exp.to(torch.int64))
                        return res

                    return _wrapped

                target_obj.select_experts = _make_sel_wrap(li, orig_sel)
                self._wrapped_selects.append((target_obj, "select_experts", orig_sel))
        self.hook_notes["moe_hooked_layers"] = moe_hooked
        return self

    def clear(self) -> None:
        self.h15_chunks.clear()
        self.h15_raw_uncombined_chunks.clear()
        self.l16_raw_input_meta.clear()
        for lst in self.qsa_chunks.values():
            lst.clear()
        for lst in self.moe_chunks.values():
            lst.clear()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for obj, attr, orig in getattr(self, "_wrapped_selects", []):
            setattr(obj, attr, orig)
        self._wrapped_selects = []

    def export_captured(
        self,
        *,
        seq_len: int,
        model_revision: str,
        adapter_hash: str,
    ) -> tuple[BoundaryState | None, dict[int, torch.Tensor] | None, dict[int, torch.Tensor] | None, dict[str, Any]]:
        diag: dict[str, Any] = {"hook_notes": self.hook_notes, "l16_raw_input_meta": self.l16_raw_input_meta}

        boundary: BoundaryState | None = None
        if self.h15_chunks:
            h_cat = torch.cat(self.h15_chunks, dim=0).contiguous()
            diag["h15_captured_shape"] = list(h_cat.shape)
            if int(h_cat.shape[0]) in (seq_len - 1, seq_len):
                prov = BoundaryProvenance(
                    model_revision=model_revision,
                    adapter_hash=adapter_hash,
                    source_engine="vllm",
                    prefix_end_layer=self.suffix_start,
                    capture_point=REQUIRED_BOUNDARY_CAPTURE_POINT,
                    materialized_post_pending_residual=True,
                )
                boundary = BoundaryState(tensor=h_cat, provenance=prov)

        qsa_routes: dict[int, torch.Tensor] = {}
        for li, chunks in self.qsa_chunks.items():
            if chunks:
                cat = torch.cat(chunks, dim=0).contiguous()
                if int(cat.shape[0]) in (seq_len - 1, seq_len):
                    qsa_routes[li] = cat
        diag["qsa_captured_shapes"] = {f"L{li}": list(v.shape) for li, v in qsa_routes.items()}

        moe_routes: dict[int, torch.Tensor] = {}
        for li, chunks in self.moe_chunks.items():
            if chunks:
                cat = torch.cat(chunks, dim=0).contiguous()
                if int(cat.shape[0]) in (seq_len - 1, seq_len):
                    moe_routes[li] = encode_moe_routes_uint8(
                        cat, num_experts=QWEN4_NUM_EXPERTS, top_k=QWEN4_MOE_TOP_K
                    )
        diag["moe_captured_count"] = len(moe_routes)

        return (
            boundary,
            qsa_routes if qsa_routes else None,
            moe_routes if moe_routes else None,
            diag,
        )


def _extract_prompt_logprobs_fp32(req_output: Any, token_ids: list[int]) -> torch.Tensor:
    """Extract exact FP32 per-token logprobs `[T]` (`NaN` at t=0) from a vLLM `RequestOutput`."""
    T = len(token_ids)
    lp = torch.full((T,), float("nan"), dtype=torch.float32)
    p_lps = getattr(req_output, "prompt_logprobs", None)
    if p_lps is None:
        raise RuntimeError("vLLM RequestOutput missing prompt_logprobs")
    for t in range(1, min(len(p_lps), T)):
        entry = p_lps[t]
        if entry is None:
            continue
        tok = int(token_ids[t])
        if tok in entry:
            val = entry[tok]
            lp[t] = float(getattr(val, "logprob", val))
    return lp


def _score_fixed_sequence(
    llm: Any,
    token_ids: list[int],
    *,
    lora_request: Any = None,
) -> tuple[torch.Tensor, float, Any]:
    """Score an exact token-ID sequence via vLLM (`max_tokens=1`, `prompt_logprobs=1`, `temperature=1.0`)."""
    from vllm import SamplingParams

    sp = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=1,
        prompt_logprobs=1,
        logprobs=1,
        detokenize=False,
    )
    t0 = time.perf_counter()
    outputs = llm.generate(
        [{"prompt_token_ids": token_ids}],
        sampling_params=sp,
        lora_request=lora_request,
        use_tqdm=False,
    )
    wall_s = time.perf_counter() - t0
    req_out = outputs[0]
    lp = _extract_prompt_logprobs_fp32(req_out, token_ids)
    return lp, wall_s, req_out


def _generate_sequence(
    llm: Any,
    prompt_token_ids: list[int],
    *,
    max_new_tokens: int = 128,
    seed: int = 20261223,
    lora_request: Any = None,
) -> tuple[list[int], torch.Tensor, float]:
    """Generate `max_new_tokens` at `temperature=1.0` unrestricted sampling and capture behavior logprobs."""
    from vllm import SamplingParams

    sp = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=max_new_tokens,
        seed=seed,
        logprobs=1,
        prompt_logprobs=1,
        detokenize=False,
    )
    t0 = time.perf_counter()
    outputs = llm.generate(
        [{"prompt_token_ids": prompt_token_ids}],
        sampling_params=sp,
        lora_request=lora_request,
        use_tqdm=False,
    )
    wall_s = time.perf_counter() - t0
    req_out = outputs[0]
    comp = req_out.outputs[0]
    gen_ids = [int(x) for x in comp.token_ids]
    full_ids = list(prompt_token_ids) + gen_ids
    T = len(full_ids)
    lp = torch.full((T,), float("nan"), dtype=torch.float32)

    # Fill prompt logprobs (1..len(prompt)-1)
    p_lps = getattr(req_out, "prompt_logprobs", None)
    if p_lps is not None:
        for t in range(1, min(len(p_lps), len(prompt_token_ids))):
            entry = p_lps[t]
            if entry is not None and full_ids[t] in entry:
                val = entry[full_ids[t]]
                lp[t] = float(getattr(val, "logprob", val))

    # Fill generated behavior logprobs (len(prompt)..T-1)
    c_lps = getattr(comp, "logprobs", None)
    if c_lps is None or len(c_lps) != len(gen_ids):
        raise RuntimeError(f"Generated logprobs missing or misaligned: {len(c_lps or [])} vs {len(gen_ids)}")
    base_off = len(prompt_token_ids)
    for k, entry in enumerate(c_lps):
        tok = gen_ids[k]
        val = entry[tok]
        lp[base_off + k] = float(getattr(val, "logprob", val))

    return full_ids, lp, wall_s


def main(argv: list[str] | None = None) -> None:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    parser = argparse.ArgumentParser(prog="python -m forensics.vllm_h200_capture")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--revision", default="c93e56b88723044caa5fb44d752795e41f7a0cc8")
    parser.add_argument("--fixtures-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", choices=("base_capture", "lora_probe", "lora_probe_all", "score_adapter"), required=True)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--diag-loras-root", default=None)
    parser.add_argument("--adapter-hash", default="base")
    parser.add_argument("--policy-step", type=int, default=0)
    parser.add_argument("--enable-lora", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--trace-dir-to-rescore", default=None)
    args = parser.parse_args(argv)

    import vllm
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vllm_ver = str(getattr(vllm, "__version__", "unknown"))

    llm_kwargs: dict[str, Any] = {
        "model": args.model_path,
        "tensor_parallel_size": 1,
        "dtype": "bfloat16",
        "max_model_len": int(args.max_model_len),
        "max_num_seqs": 4,
        "gpu_memory_utilization": 0.85,
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "trust_remote_code": True,
    }
    if args.enable_lora:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 32
        llm_kwargs["max_loras"] = 2

    t_init = time.perf_counter()
    try:
        llm = LLM(**llm_kwargs, language_model_only=True)
    except TypeError:
        llm = LLM(**llm_kwargs)
    init_s = time.perf_counter() - t_init

    model = locate_vllm_model(llm)
    introspection = introspect_qwen4_vllm_model(model)
    introspection["vllm_version"] = vllm_ver
    introspection["init_wall_s"] = round(init_s, 2)
    introspection["enable_lora"] = bool(args.enable_lora)
    (out_dir / f"vllm_introspection_{args.mode}.json").write_text(
        json.dumps(introspection, indent=2) + "\n", encoding="utf-8"
    )

    recorder = AdaptiveQwen4VLLMRecorder(model).attach()
    try:
        if args.mode == "base_capture":
            summary: dict[str, Any] = {"init_wall_s": round(init_s, 2), "runs": {}}
            for length in (2051, 2052, 4097, 16384):
                fpath = Path(args.fixtures_dir) / f"wikitext_T{length}.pt"
                if not fpath.is_file():
                    fpath = Path(args.fixtures_dir) / "wikitext_T16384.pt"
                if not fpath.is_file():
                    fpath = Path(args.fixtures_dir) / f"fixture_tokens_T{length}.pt"
                data = torch.load(fpath, map_location="cpu", weights_only=True)
                key = "input_ids" if "input_ids" in data else "token_ids"
                prompt_ids = [int(x) for x in data[key].tolist()[: max(64, length - args.max_new_tokens)]]

                # Generate rollout sequence (measures real BF16 generation at 2K/4K/16K)
                recorder.clear()
                full_ids, gen_lp, gen_s = _generate_sequence(
                    llm, prompt_ids, max_new_tokens=args.max_new_tokens
                )
                T_full = len(full_ids)
                resp_mask = torch.zeros(T_full, dtype=torch.bool)
                resp_mask[len(prompt_ids) :] = True

                # Score identical full sequence twice to capture clean prefill routes + repeatability root cause!
                recorder.clear()
                lp_prefill_1, sc1_s, _ = _score_fixed_sequence(llm, full_ids)
                boundary, qsa_r, moe_r, cap_diag = recorder.export_captured(
                    seq_len=T_full, model_revision=args.revision, adapter_hash="base"
                )
                raw_h15_sample = (
                    torch.cat(recorder.h15_raw_uncombined_chunks, dim=0).contiguous()
                    if recorder.h15_raw_uncombined_chunks
                    else None
                )
                recorder.clear()
                lp_prefill_2, sc2_s, _ = _score_fixed_sequence(llm, full_ids)
                boundary_2, qsa_r2, moe_r2, _ = recorder.export_captured(
                    seq_len=T_full, model_revision=args.revision, adapter_hash="base"
                )

                from forensics.metrics import (
                    compute_moe_routing_metrics,
                    compute_qsa_routing_metrics,
                    compute_vector_discrepancy,
                )

                repeat_metrics = compute_logprob_discrepancy(lp_prefill_1, lp_prefill_2, mask=resp_mask)
                gen_vs_prefill = compute_logprob_discrepancy(lp_prefill_1, gen_lp, mask=resp_mask)

                repeat_root_cause: dict[str, Any] = {}
                if boundary is not None and boundary_2 is not None:
                    repeat_root_cause["h15_repeat"] = compute_vector_discrepancy(
                        boundary.as_four_stream(), boundary_2.as_four_stream()
                    ).to_dict()
                if boundary is not None and raw_h15_sample is not None and raw_h15_sample.shape == boundary.as_four_stream().shape:
                    repeat_root_cause["h15_combined_vs_raw_uncombined"] = compute_vector_discrepancy(
                        boundary.as_four_stream(), raw_h15_sample
                    ).to_dict()
                if qsa_r and qsa_r2:
                    repeat_root_cause["qsa_repeat_L19"] = compute_qsa_routing_metrics(
                        qsa_r[19], qsa_r2[19]
                    ).to_dict()
                if moe_r and moe_r2:
                    repeat_root_cause["moe_repeat_L16"] = compute_moe_routing_metrics(
                        moe_r[16].to(torch.int64), moe_r2[16].to(torch.int64)
                    ).to_dict()
                    repeat_root_cause["moe_repeat_L39"] = compute_moe_routing_metrics(
                        moe_r[39].to(torch.int64), moe_r2[39].to(torch.int64)
                    ).to_dict()

                policy = PolicyIdentity(
                    model_repo="Qwen/Qwen4-35B-A3B",
                    model_revision=args.revision,
                    adapter_hash="base",
                    engine_name="vllm",
                    engine_version=vllm_ver,
                    policy_step=0,
                    quant_config={"weights": "bfloat16", "kv_cache": "bfloat16", "lora_mode": "none"},
                    sampling_config={"temperature": 1.0, "top_p": 1.0, "max_new_tokens": args.max_new_tokens},
                )
                traj = CrossEngineTrajectory(
                    trajectory_id=f"vllm_base_T{length}",
                    prompt_id=f"wikitext_T{length}",
                    policy=policy,
                    token_ids=torch.tensor(full_ids, dtype=torch.int64),
                    positions=torch.arange(T_full, dtype=torch.int64),
                    response_mask=resp_mask,
                    behavior_logprobs=gen_lp,
                    qsa_routes=qsa_r,
                    moe_routes=moe_r,
                    boundary_h15=boundary,
                    metadata={
                        "gen_wall_s": round(gen_s, 3),
                        "prefill_score_s": round(sc1_s, 3),
                        "repeat_floor": repeat_metrics.to_dict(),
                        "gen_vs_prefill": gen_vs_prefill.to_dict(),
                        "repeat_root_cause": repeat_root_cause,
                        "capture_diag": cap_diag,
                    },
                )
                save_trajectory(traj, out_dir / f"vllm_base_T{length}")
                # Also save prefill_1 logprobs trace separately so trainer prefill vs vllm prefill is exact!
                traj_prefill = CrossEngineTrajectory(
                    trajectory_id=f"vllm_prefill_T{length}",
                    prompt_id=f"wikitext_T{length}",
                    policy=policy,
                    token_ids=torch.tensor(full_ids, dtype=torch.int64),
                    positions=torch.arange(T_full, dtype=torch.int64),
                    response_mask=resp_mask,
                    behavior_logprobs=lp_prefill_1,
                    qsa_routes=qsa_r,
                    moe_routes=moe_r,
                    boundary_h15=boundary,
                    metadata={"prefill_score_s": round(sc1_s, 3), "repeat_root_cause": repeat_root_cause},
                )
                save_trajectory(traj_prefill, out_dir / f"vllm_prefill_T{length}")
                summary["runs"][f"T{length}"] = {
                    "T_full": T_full,
                    "gen_wall_s": round(gen_s, 3),
                    "prefill_score_s": round(sc1_s, 3),
                    "repeat_floor": repeat_metrics.to_dict(),
                    "gen_vs_prefill": gen_vs_prefill.to_dict(),
                    "repeat_root_cause": repeat_root_cause,
                    "has_h15": boundary is not None,
                    "n_qsa_layers_captured": len(qsa_r or {}),
                    "n_moe_layers_captured": len(moe_r or {}),
                }
            (out_dir / "vllm_base_capture_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )

        elif args.mode == "lora_probe_all":
            from forensics.trajectory import load_trajectory

            assert args.trace_dir_to_rescore is not None and args.diag_loras_root is not None
            ref_traj = load_trajectory(args.trace_dir_to_rescore)
            full_ids = [int(x) for x in ref_traj.token_ids.tolist()]
            root = Path(args.diag_loras_root)
            probe_cases = [
                ("lora_enabled_inactive", None, "base"),
                ("lora_zero_delta", root / "qsa_suffix_zero_r32", "diag_zero"),
                ("lora_controlled_nonzero", root / "qsa_suffix_controlled_nonzero_r32", "diag_nonzero"),
            ]
            probe_summary: dict[str, Any] = {"enable_lora": bool(args.enable_lora), "cases": {}}
            for idx_c, (cname, adir, ahash) in enumerate(probe_cases, start=1):
                try:
                    lreq = LoRARequest(cname, idx_c, str(adir.resolve())) if adir is not None else None
                    recorder.clear()
                    lp_s, sc_s, _ = _score_fixed_sequence(llm, full_ids, lora_request=lreq)
                    _, qsa_r, moe_r, cap_diag = recorder.export_captured(
                        seq_len=len(full_ids), model_revision=args.revision, adapter_hash=ahash
                    )
                    vs_ref = compute_logprob_discrepancy(lp_s, ref_traj.behavior_logprobs, mask=ref_traj.response_mask)
                    probe_summary["cases"][cname] = {
                        "ok": True,
                        "score_wall_s": round(sc_s, 3),
                        "vs_base_prefill": vs_ref.to_dict(),
                    }
                    p_traj = CrossEngineTrajectory(
                        trajectory_id=f"vllm_{cname}",
                        prompt_id=ref_traj.prompt_id,
                        policy=PolicyIdentity(
                            model_repo="Qwen/Qwen4-35B-A3B",
                            model_revision=args.revision,
                            adapter_hash=ahash,
                            engine_name="vllm",
                            engine_version=vllm_ver,
                            policy_step=0,
                            quant_config={"weights": "bfloat16", "lora_probe": cname},
                        ),
                        token_ids=ref_traj.token_ids.clone(),
                        positions=ref_traj.positions.clone(),
                        response_mask=ref_traj.response_mask.clone(),
                        behavior_logprobs=lp_s,
                        qsa_routes=qsa_r,
                        moe_routes=moe_r,
                    )
                    save_trajectory(p_traj, out_dir / f"vllm_{cname}")
                except Exception as exc:
                    probe_summary["cases"][cname] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            (out_dir / "vllm_lora_probe_summary.json").write_text(
                json.dumps(probe_summary, indent=2) + "\n", encoding="utf-8"
            )

        elif args.mode in ("lora_probe", "score_adapter"):
            from forensics.trajectory import load_trajectory

            assert args.trace_dir_to_rescore is not None, "--trace-dir-to-rescore required"
            ref_traj = load_trajectory(args.trace_dir_to_rescore)
            full_ids = [int(x) for x in ref_traj.token_ids.tolist()]
            lora_req = None
            if args.adapter_dir:
                lora_req = LoRARequest("diag_adapter", 1, str(Path(args.adapter_dir).resolve()))

            recorder.clear()
            lp_scored, sc_s, _ = _score_fixed_sequence(llm, full_ids, lora_request=lora_req)
            boundary, qsa_r, moe_r, cap_diag = recorder.export_captured(
                seq_len=len(full_ids), model_revision=args.revision, adapter_hash=args.adapter_hash
            )
            policy = PolicyIdentity(
                model_repo="Qwen/Qwen4-35B-A3B",
                model_revision=args.revision,
                adapter_hash=args.adapter_hash,
                engine_name="vllm",
                engine_version=vllm_ver,
                policy_step=int(args.policy_step),
                quant_config={
                    "weights": "bfloat16",
                    "enable_lora": bool(args.enable_lora),
                    "adapter_dir": args.adapter_dir,
                },
                sampling_config={"temperature": 1.0, "mode": args.mode},
            )
            out_traj = CrossEngineTrajectory(
                trajectory_id=f"vllm_{args.mode}_{args.adapter_hash[:12]}_step{args.policy_step}",
                prompt_id=ref_traj.prompt_id,
                policy=policy,
                token_ids=ref_traj.token_ids.clone(),
                positions=ref_traj.positions.clone(),
                response_mask=ref_traj.response_mask.clone(),
                behavior_logprobs=lp_scored,
                qsa_routes=qsa_r,
                moe_routes=moe_r,
                boundary_h15=boundary,
                metadata={"score_wall_s": round(sc_s, 3), "capture_diag": cap_diag},
            )
            save_trajectory(out_traj, out_dir / f"vllm_{args.mode}_step{args.policy_step}")
    finally:
        recorder.remove()
        del llm
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
