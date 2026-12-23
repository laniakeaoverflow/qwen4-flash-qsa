"""Stage-1A Experiment 0: Upstream-grade kernel reproducer, permutation proof, overhead, and LoRA matrix.

Directly satisfies Astra §B & §C minimum submission checks before opening/commenting on upstream vLLM:
  1. `microbench`:
     - 100-repeat identical-logit test on `torch.ops._C.persistent_topk` separating ordering vs
       membership non-determinism and cutoff ties across `visible ∈ {511, 512, 513, 1024, 4096}`
       and dispatch row counts `{64, 65, 256, 4097}`.
     - Frozen-QKV isolated index-permutation test proving index ordering alone causes FP attention
       output divergence in QSA online softmax.
     - Synchronized CUDA-event median & p95 overhead of canonical sort (both masked & sync-free
       maskless `torch.where` sort!) at `T ∈ {4097, 16384, 32768}`.
  2. `e2e_overhead`:
     - Full vLLM prefill + decode median/p95 wall-clock overhead & matched `temperature=1.0`
       `gen_vs_prefill` comparison before vs after sync-free canonical sort across `4K, 16K, 32K`.
  3. `lora_matrix`:
     - Complete 3 × 3 LoRA reduction matrix (`atomic`, `split_k=1`, `kernel`) × (`inactive`, `zero`,
       `active r32`) with QSA canonical sort OFF and ON (run one engine config per subprocess).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


def sync_free_canonical_sort_block_indices(block_indices: torch.Tensor) -> torch.Tensor:
    """Sort selected QSA block indices ascending without any host-device sync (`-1` padding stays at tail).

    Maps `-1` sentinel padding to `INT32_MAX`, sorts ascending, and maps `INT32_MAX` back to `-1`.
    Works uniformly for both dense (`visible <= block_topk`) and sparse (`visible > block_topk`) rows,
    with zero boolean indexing, zero host sync, and CUDA-graph compatibility!
    """
    INT32_MAX = 2147483647
    mapped = torch.where(block_indices < 0, torch.full_like(block_indices, INT32_MAX), block_indices)
    sorted_vals = torch.sort(mapped, dim=-1).values
    return torch.where(sorted_vals == INT32_MAX, torch.full_like(sorted_vals, -1), sorted_vals)


def patch_vllm_qsa_canonical_sort(enable: bool = True) -> None:
    """Runtime patch on `vllm.models.qwen4_exp.nvidia.ops.qsa_indexer._topk` (sync-free canonical sort)."""
    import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as qi

    if not hasattr(qi, "_orig_unpatched_topk"):
        qi._orig_unpatched_topk = qi._topk
    if not enable:
        qi._topk = qi._orig_unpatched_topk
        return

    orig_topk = qi._orig_unpatched_topk

    def _canonical_topk(
        logits,
        visible_blocks,
        token_topk,
        compress_ratio,
        block_indices,
        topk_workspace,
        topk_backend,
        prefill,
    ):
        orig_topk(
            logits,
            visible_blocks,
            token_topk,
            compress_ratio,
            block_indices,
            topk_workspace,
            topk_backend,
            prefill,
        )
        block_indices.copy_(sync_free_canonical_sort_block_indices(block_indices))

    qi._topk = _canonical_topk


def patch_vllm_lora_reduction_mode(mode: str) -> None:
    """Configure `lora_shrink_op` reduction mode: `'atomic'` (default), `'split_k_1'`, or `'kernel'`."""
    import vllm.lora.ops.triton_ops.utils as ltu
    import vllm.lora.ops.triton_ops.lora_shrink_op as lso

    if mode == "atomic":
        ltu.use_lora_kernel_reduction = lambda split_k_reduction="atomic": False
        lso.use_lora_kernel_reduction = lambda split_k_reduction="atomic": False
    elif mode == "kernel":
        ltu.use_lora_kernel_reduction = lambda split_k_reduction="atomic": True
        lso.use_lora_kernel_reduction = lambda split_k_reduction="atomic": True
    elif mode == "split_k_1":
        ltu.use_lora_kernel_reduction = lambda split_k_reduction="atomic": False
        lso.use_lora_kernel_reduction = lambda split_k_reduction="atomic": False
        orig_get_cfg = getattr(ltu, "get_lora_op_configs", None)
        if orig_get_cfg is not None:
            def _forced_sk1(*a, **kw):
                cfg = dict(orig_get_cfg(*a, **kw))
                if "split_k" in cfg:
                    cfg["split_k"] = 1
                return cfg
            ltu.get_lora_op_configs = _forced_sk1
            if hasattr(lso, "get_lora_op_configs"):
                lso.get_lora_op_configs = _forced_sk1
    else:
        raise ValueError(f"Unknown lora reduction mode: {mode!r}")


def _cuda_time_ms(fn, *, warmup: int = 5, iters: int = 30) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(float(ev0.elapsed_time(ev1)))
    times.sort()
    p95_idx = min(len(times) - 1, int(0.95 * len(times)))
    return {
        "median_ms": round(statistics.median(times), 4),
        "p95_ms": round(times[p95_idx], 4),
        "min_ms": round(times[0], 4),
        "max_ms": round(times[-1], 4),
    }


def cmd_microbench(out_json: str) -> None:
    import vllm._custom_ops  # noqa: F401
    from flash_qsa import triton_flash_qsa_fwd

    report: dict[str, Any] = {"persistent_topk_100rep": {}, "dispatch_boundaries": {}, "frozen_qkv_permutation": {}, "sort_overhead": {}}
    K = 512
    ws = torch.empty(1024 * 1024, dtype=torch.uint8, device="cuda")

    # 1. 100-repeat identical-logit test across visible = {511, 512, 513, 1024, 4096}
    for vis_val in (511, 512, 513, 1024, 4096):
        B = 128
        W = max(512, ((vis_val + 15) // 16) * 16)
        gen = torch.Generator(device="cuda").manual_seed(1234 + vis_val)
        logits = torch.randn((B, W), dtype=torch.float32, device="cuda", generator=gen)
        visible = torch.full((B,), vis_val, dtype=torch.int32, device="cuda")

        # Count exact ties at the k-th cutoff
        tie_rows = 0
        if vis_val > K:
            top_k1 = torch.topk(logits[:, :vis_val], K + 1, dim=-1).values
            tie_rows = int((top_k1[:, K - 1] == top_k1[:, K]).sum().item())

        out0 = torch.empty((B, K), dtype=torch.int32, device="cuda")
        torch.ops._C.persistent_topk(logits, visible, out0, ws, K, W)
        ref_sorted = (
            torch.topk(logits[:, :vis_val], min(K, vis_val), dim=-1).indices.to(torch.int32).sort(dim=-1).values
            if vis_val > K
            else torch.arange(vis_val, dtype=torch.int32, device="cuda").unsqueeze(0).expand(B, -1)
        )
        out0_sorted = sync_free_canonical_sort_block_indices(out0)

        ordered_match_rates = []
        set_match_rates = []
        ref_set_match_rates = []
        out_cur = torch.empty_like(out0)
        for _ in range(100):
            torch.ops._C.persistent_topk(logits, visible, out_cur, ws, K, W)
            ordered_match_rates.append(float((out_cur == out0).all(dim=-1).float().mean().item()))
            cur_sorted = sync_free_canonical_sort_block_indices(out_cur)
            set_match_rates.append(float((cur_sorted == out0_sorted).all(dim=-1).float().mean().item()))
            if vis_val > K:
                ref_set_match_rates.append(float((cur_sorted == ref_sorted).all(dim=-1).float().mean().item()))
            else:
                ref_set_match_rates.append(float((cur_sorted[:, :vis_val] == ref_sorted).all(dim=-1).float().mean().item()))

        report["persistent_topk_100rep"][f"visible_{vis_val}"] = {
            "rows": B,
            "width": W,
            "cutoff_tie_rows": tie_rows,
            "ordered_match_mean": round(statistics.mean(ordered_match_rates), 6),
            "ordered_match_min": round(min(ordered_match_rates), 6),
            "set_match_vs_run0_mean": round(statistics.mean(set_match_rates), 6),
            "set_match_vs_run0_min": round(min(set_match_rates), 6),
            "set_match_vs_torch_topk_min": round(min(ref_set_match_rates), 6),
        }

    # 2. Dispatch boundary test around 64 / 65 rows (cooperative_topk vs persistent_topk)
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _topk as vllm_raw_topk
    for rows in (64, 65, 256, 4097):
        W = 1024
        gen = torch.Generator(device="cuda").manual_seed(9000 + rows)
        logits = torch.randn((rows, W), dtype=torch.float32, device="cuda", generator=gen)
        visible = torch.full((rows,), 768, dtype=torch.int32, device="cuda")
        o1 = torch.empty((rows, K), dtype=torch.int32, device="cuda")
        o2 = torch.empty((rows, K), dtype=torch.int32, device="cuda")
        vllm_raw_topk(logits, visible, 2048, 4, o1, ws, "auto", prefill=True)
        vllm_raw_topk(logits, visible, 2048, 4, o2, ws, "auto", prefill=True)
        torch.cuda.synchronize()
        report["dispatch_boundaries"][f"rows_{rows}"] = {
            "ordered_match": float((o1 == o2).all(dim=-1).float().mean().item()),
            "set_match": float(
                (sync_free_canonical_sort_block_indices(o1) == sync_free_canonical_sort_block_indices(o2))
                .all(dim=-1)
                .float()
                .mean()
                .item()
            ),
        }

    # 3. Frozen-QKV isolated index-permutation proof (Flash-QSA Triton online softmax)
    # Exact Qwen4-35B-A3B QSA geometry: 2 KV heads, GQA ratio 8 (16 Q heads), head_dim 256
    T_qkv = 4097
    H_kv, GQA, D = 2, 8, 256
    gen = torch.Generator(device="cuda").manual_seed(42)
    q = torch.randn((T_qkv, H_kv, GQA, D), dtype=torch.bfloat16, device="cuda", generator=gen)
    k = torch.randn((H_kv, T_qkv, D), dtype=torch.bfloat16, device="cuda", generator=gen)
    v = torch.randn((H_kv, T_qkv, D), dtype=torch.bfloat16, device="cuda", generator=gen)
    # Build two different permutations of the EXACT same valid top-512 block set per query
    topg_canon = torch.full((T_qkv, K), -1, dtype=torch.int32, device="cuda")
    topg_perm1 = torch.full((T_qkv, K), -1, dtype=torch.int32, device="cuda")
    topg_perm2 = torch.full((T_qkv, K), -1, dtype=torch.int32, device="cuda")
    for pos in range(T_qkv):
        cg = (pos + 1) // 4
        if cg <= K:
            if cg > 0:
                ids = torch.arange(cg, dtype=torch.int32, device="cuda")
                topg_canon[pos, :cg] = ids
                topg_perm1[pos, :cg] = ids
                topg_perm2[pos, :cg] = ids
        else:
            sel = torch.randperm(cg, device="cuda", generator=gen)[:K].to(torch.int32)
            topg_canon[pos] = sel.sort().values
            topg_perm1[pos] = sel
            topg_perm2[pos] = sel[torch.randperm(K, device="cuda", generator=gen)]

    out_c1, _ = triton_flash_qsa_fwd(q, k, v, topg_canon)
    out_c2, _ = triton_flash_qsa_fwd(q, k, v, topg_canon)
    out_p1, _ = triton_flash_qsa_fwd(q, k, v, topg_perm1)
    out_p2, _ = triton_flash_qsa_fwd(q, k, v, topg_perm2)
    torch.cuda.synchronize()

    def _diff_stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
        d = (a.float() - b.float())
        return {
            "max_abs": float(d.abs().max().item()),
            "mean_abs": float(d.abs().mean().item()),
            "rel_l2": float(torch.linalg.norm(d).item() / max(float(torch.linalg.norm(a.float()).item()), 1e-12)),
            "bit_mismatch_rate": float((a != b).float().mean().item()),
        }

    # Evaluate on sparse query rows (pos >= 2051)
    report["frozen_qkv_permutation"] = {
        "canonical_repeat_sparse_rows": _diff_stats(out_c1[2051:], out_c2[2051:]),
        "perm1_vs_canonical_sparse_rows": _diff_stats(out_c1[2051:], out_p1[2051:]),
        "perm1_vs_perm2_sparse_rows": _diff_stats(out_p1[2051:], out_p2[2051:]),
    }

    # 4. Synchronized CUDA-event sort overhead at T = 4097, 16384, 32768
    for T in (4097, 16384, 32768):
        W = max(1024, ((T // 4 + 15) // 16) * 16)
        logits = torch.randn((T, W), dtype=torch.float32, device="cuda")
        visible = (torch.arange(T, dtype=torch.int32, device="cuda") + 1) // 4
        out_b = torch.empty((T, K), dtype=torch.int32, device="cuda")

        t_topk = _cuda_time_ms(lambda: torch.ops._C.persistent_topk(logits, visible, out_b, ws, K, W))
        t_sort_syncfree = _cuda_time_ms(lambda: out_b.copy_(sync_free_canonical_sort_block_indices(out_b)))

        def _masked_sort():
            sm = visible > K
            if sm.any():
                out_b[sm] = out_b[sm].sort(dim=-1).values

        t_sort_masked = _cuda_time_ms(_masked_sort)
        report["sort_overhead"][f"T_{T}"] = {
            "persistent_topk_ms": t_topk,
            "sync_free_sort_ms": t_sort_syncfree,
            "masked_sort_ms": t_sort_masked,
            "overhead_pct_of_topk": round(100.0 * t_sort_syncfree["median_ms"] / max(t_topk["median_ms"], 1e-6), 2),
        }

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def cmd_e2e_overhead(model_path: str, fixtures_dir: str, out_json: str, *, canonical_sort: bool) -> None:
    from vllm import SamplingParams
    from forensics.metrics import compute_logprob_discrepancy
    from forensics.stage0_rootcause_proofs import make_llm, score_prefill

    patch_vllm_qsa_canonical_sort(enable=canonical_sort)
    llm = make_llm(model_path, enable_lora=False, max_model_len=33024)
    report: dict[str, Any] = {"canonical_sort": canonical_sort, "lengths": {}}

    src_32k = torch.load(Path(fixtures_dir) / "wikitext_T32768.pt", map_location="cpu", weights_only=True)
    tok_key = "input_ids" if "input_ids" in src_32k else "token_ids"
    all_toks = [int(x) for x in src_32k[tok_key].tolist()]

    for T in (4097, 16384, 32768):
        seq = all_toks[:T]
        # Warmup + 5 timed prefill calls
        score_prefill(llm, seq)
        pf_times = []
        lp_runs = []
        for i in range(5):
            lp, dt = score_prefill(llm, seq)
            pf_times.append(dt * 1000.0)
            if i < 2:
                lp_runs.append(lp)
        pf_times.sort()
        rep = compute_logprob_discrepancy(lp_runs[0], lp_runs[1]).to_dict()

        # Matched temperature=1.0 generation (128 tokens) vs prefill rescore at T=4097 and T=16384
        gvp = None
        if T in (4097, 16384):
            prompt = seq[:-128]
            sp = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=128, seed=20261223, logprobs=1, detokenize=False)
            t0 = time.perf_counter()
            out = llm.generate([{"prompt_token_ids": prompt}], sp, use_tqdm=False)[0].outputs[0]
            gen_ms = (time.perf_counter() - t0) * 1000.0
            gen_ids = [int(x) for x in out.token_ids]
            gen_lp = torch.tensor([float(out.logprobs[i][gen_ids[i]].logprob) for i in range(len(gen_ids))], dtype=torch.float32)
            pf_lp, _ = score_prefill(llm, prompt + gen_ids)
            pf_comp = pf_lp[len(prompt) - 1 :]
            gvp = {
                "temperature": 1.0,
                "gen_wall_ms": round(gen_ms, 2),
                "metrics": compute_logprob_discrepancy(pf_comp, gen_lp).to_dict(),
            }

        report["lengths"][str(T)] = {
            "prefill_median_ms": round(statistics.median(pf_times), 2),
            "prefill_p95_ms": round(pf_times[-1], 2),
            "repeat": rep,
            "matched_temp1_gen_vs_prefill": gvp,
        }

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_json}")


def cmd_lora_cell(
    model_path: str,
    fixtures_dir: str,
    zero_lora: str,
    nonzero_lora: str,
    out_json: str,
    *,
    reduction_mode: str,
    canonical_sort: bool,
) -> None:
    from vllm.lora.request import LoRARequest
    from forensics.metrics import compute_logprob_discrepancy
    from forensics.stage0_rootcause_proofs import make_llm, score_prefill

    patch_vllm_qsa_canonical_sort(enable=canonical_sort)
    patch_vllm_lora_reduction_mode(reduction_mode)
    llm = make_llm(model_path, enable_lora=True, max_model_len=8192)
    req_zero = LoRARequest("zero", 1, zero_lora)
    req_nz = LoRARequest("nz", 2, nonzero_lora)

    src = torch.load(Path(fixtures_dir) / "wikitext_T16384.pt", map_location="cpu", weights_only=True)
    tok_key = "input_ids" if "input_ids" in src else "token_ids"
    all_toks = [int(x) for x in src[tok_key].tolist()]

    report: dict[str, Any] = {
        "reduction_mode": reduction_mode,
        "canonical_sort": canonical_sort,
        "lengths": {},
    }
    for T in (2051, 4097):
        seq = all_toks[:T]
        cases = {"inactive": None, "zero_lora": req_zero, "active_r32": req_nz}
        res_t = {}
        for cname, req in cases.items():
            lp1, dt1 = score_prefill(llm, seq, lora_req=req)
            lp2, dt2 = score_prefill(llm, seq, lora_req=req)
            res_t[cname] = {
                "wall_ms": [round(dt1 * 1000.0, 2), round(dt2 * 1000.0, 2)],
                "repeat": compute_logprob_discrepancy(lp1, lp2).to_dict(),
            }
        report["lengths"][str(T)] = res_t

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_json}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m forensics.stage1a_kernel_suite")
    sub = p.add_subparsers(dest="cmd", required=True)

    s0 = sub.add_parser("microbench")
    s0.add_argument("--out-json", required=True)

    s1 = sub.add_parser("e2e-overhead")
    s1.add_argument("--model-path", required=True)
    s1.add_argument("--fixtures-dir", required=True)
    s1.add_argument("--out-json", required=True)
    s1.add_argument("--canonical-sort", action="store_true")

    s2 = sub.add_parser("lora-cell")
    s2.add_argument("--model-path", required=True)
    s2.add_argument("--fixtures-dir", required=True)
    s2.add_argument("--zero-lora", required=True)
    s2.add_argument("--nonzero-lora", required=True)
    s2.add_argument("--out-json", required=True)
    s2.add_argument("--reduction-mode", choices=("atomic", "split_k_1", "kernel"), required=True)
    s2.add_argument("--canonical-sort", action="store_true")

    args = p.parse_args(argv)
    if args.cmd == "microbench":
        cmd_microbench(args.out_json)
    elif args.cmd == "e2e-overhead":
        cmd_e2e_overhead(args.model_path, args.fixtures_dir, args.out_json, canonical_sort=args.canonical_sort)
    elif args.cmd == "lora-cell":
        cmd_lora_cell(
            args.model_path,
            args.fixtures_dir,
            args.zero_lora,
            args.nonzero_lora,
            args.out_json,
            reduction_mode=args.reduction_mode,
            canonical_sort=args.canonical_sort,
        )


if __name__ == "__main__":
    main()
