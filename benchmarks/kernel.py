"""Operator-level benchmarks: Direct-Gather Triton Flash-QSA vs Union-SDPA baselines,
relaxed vs acq_rel atomic ordering, and `[2, T, 256]` vs `[T, 2, 256]` layout comparison.
"""
from __future__ import annotations

import statistics
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from flash_qsa import (
    HEAD_DIM,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    allocate_matching_kv_accumulator,
    triton_flash_qsa_bwd,
    triton_flash_qsa_fwd,
)
from .inputs import generate_synthetic_routes, measure_rho_64


def _time_cuda_op(fn, *, warmup: int = 2, repeats: int = 10) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    samples_ms: list[float] = []
    for _ in range(repeats):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        samples_ms.append(round(ev0.elapsed_time(ev1), 3))

    return {
        "median_ms": round(statistics.median(samples_ms), 3),
        "min_ms": min(samples_ms),
        "max_ms": max(samples_ms),
        "samples_ms": samples_ms,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
    }


def run_union_sdpa_step(
    q_3d: torch.Tensor,      # [T, 16, 256] BF16
    k_hf: torch.Tensor,      # [2, T, 256] BF16
    v_hf: torch.Tensor,      # [2, T, 256] BF16
    topg: torch.Tensor,      # [T, 512] int32
    grad_out: torch.Tensor,  # [T, 16, 256] BF16
    *,
    backend: SDPBackend,
    block_q: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full 64-query Union-SDPA baseline (includes union build, gather, mask, SDPA, backward accumulate)."""
    T = int(q_3d.shape[0])
    dev = q_3d.device
    dq = torch.empty_like(q_3d)
    dk = torch.zeros((NUM_KV_HEADS, T, HEAD_DIM), device=dev, dtype=torch.float32)
    dv = torch.zeros_like(dk)
    q_4d = q_3d.view(T, NUM_KV_HEADS, 8, HEAD_DIM)
    go_4d = grad_out.view(T, NUM_KV_HEADS, 8, HEAD_DIM)

    with sdpa_kernel(backend):
        for s in range(0, T, block_q):
            e = min(s + block_q, T)
            bq = e - s
            g_blk = topg[s:e]
            # Include all selected complete groups + tail groups covering [s, e)
            tail_g_start = (s + 1) // 4
            tail_g_end = (e // 4) + 1
            tail_gs = torch.arange(tail_g_start, min(tail_g_end, (T + 3) // 4), device=dev, dtype=torch.int32)
            valid_g = g_blk[g_blk >= 0]
            union_g = torch.unique(torch.cat([valid_g, tail_gs])) if valid_g.numel() > 0 else tail_gs
            if union_g.numel() == 0:
                dq[s:e].zero_()
                continue

            toks = (union_g.to(torch.long)[:, None] * 4 + torch.arange(4, device=dev, dtype=torch.long)[None, :]).reshape(-1)
            toks = toks[toks < T]
            u_len = int(toks.numel())

            # Build per-query boolean mask [bq, u_len]
            # Map selected groups via searchsorted on sorted `union_g`
            q_glob = torch.arange(s, e, device=dev, dtype=torch.long)
            cg = (q_glob + 1) // 4
            mask_g = torch.zeros((bq, int(union_g.numel())), device=dev, dtype=torch.bool)
            pos_valid = (g_blk >= 0) & (g_blk < cg.unsqueeze(1))
            if bool(pos_valid.any().item()):
                r_idx, c_idx = pos_valid.nonzero(as_tuple=True)
                u_pos = torch.searchsorted(union_g, g_blk[r_idx, c_idx])
                mask_g[r_idx, u_pos] = True
            mask_tok = mask_g.unsqueeze(-1).expand(bq, int(union_g.numel()), 4).reshape(bq, -1)[:, :u_len]
            # Add exact causal tail
            tail_ok = (toks.unsqueeze(0) >= (cg * 4).unsqueeze(1)) & (toks.unsqueeze(0) <= q_glob.unsqueeze(1))
            attn_mask = (mask_tok | tail_ok).unsqueeze(0).unsqueeze(0)  # [1, 1, bq, u_len]

            qb = q_4d[s:e].permute(1, 2, 0, 3).contiguous().detach().requires_grad_(True)  # [2, 8, bq, 256]
            kb = k_hf.index_select(1, toks).unsqueeze(1).expand(NUM_KV_HEADS, 8, u_len, HEAD_DIM).contiguous().detach().requires_grad_(True)
            vb = v_hf.index_select(1, toks).unsqueeze(1).expand(NUM_KV_HEADS, 8, u_len, HEAD_DIM).contiguous().detach().requires_grad_(True)

            out = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=attn_mask)
            out.backward(go_4d[s:e].permute(1, 2, 0, 3).contiguous())

            dq[s:e].copy_(qb.grad.permute(2, 0, 1, 3).reshape(bq, NUM_Q_HEADS, HEAD_DIM))
            dk.index_add_(1, toks, kb.grad.float().sum(dim=1))
            dv.index_add_(1, toks, vb.grad.float().sum(dim=1))
    return dq, dk, dv


def run_synthetic_kernel_benchmarks(
    *,
    lengths: list[int] = (16384, 131072, 432821),
    rho_banks_list: list[int] = (1, 4, 12, 20, 32),
    short_repeats: int = 10,
    long_repeats: int = 3,
    cudnn_432k_repeats: int = 2,
    relaxed_repeats: int = 30,
    seed: int = 20261222,
) -> list[dict[str, Any]]:
    """Run all synthetic kernel benchmarks and return machine-readable records."""
    dev = torch.device("cuda:0")
    records: list[dict[str, Any]] = []

    # 1. Direct-QSA relaxed vs acq_rel across lengths (Zipf routes) + layout comparison at 131K & 432K
    for T in lengths:
        torch.manual_seed(seed + T)
        reps = short_repeats if T <= 16384 else long_repeats
        warm = 2 if T <= 16384 else 1
        q = (torch.randn(T, NUM_Q_HEADS, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.25)
        k_hf = (torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.25)
        v_hf = (torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.25)
        grad_out = torch.randn_like(q)
        topg = generate_synthetic_routes(T, pattern="zipf", n_groups=512, seed=seed + T, device=dev)
        rho = measure_rho_64(topg)

        for sem in ("acq_rel", "relaxed"):
            dk = allocate_matching_kv_accumulator(k_hf)
            dv = allocate_matching_kv_accumulator(v_hf)
            o_cache, lse_cache = triton_flash_qsa_fwd(q, k_hf, v_hf, topg, kv_layout="head_first")

            fwd_stats = _time_cuda_op(
                lambda: triton_flash_qsa_fwd(q, k_hf, v_hf, topg, kv_layout="head_first"),
                warmup=warm,
                repeats=reps,
            )

            def _bwd():
                dk.zero_()
                dv.zero_()
                triton_flash_qsa_bwd(q, k_hf, v_hf, topg, o_cache, lse_cache, grad_out, dk, dv, atomic_sem=sem)

            bwd_stats = _time_cuda_op(_bwd, warmup=warm, repeats=reps)
            records.append(
                {
                    "kind": "kernel_scaling",
                    "op": f"direct_qsa_{sem}",
                    "layout": "head_first",
                    "pattern": "zipf",
                    "T": T,
                    "rho_64_mean": rho["mean"],
                    "rho_64_max": rho["max"],
                    "fwd": fwd_stats,
                    "bwd": bwd_stats,
                    "total_median_ms": round(fwd_stats["median_ms"] + bwd_stats["median_ms"], 3),
                }
            )

        # Zero-copy token-major [T, 2, 256] layout comparison at 131K & 432K
        if T in (131072, 432821):
            k_tm = k_hf.transpose(0, 1).contiguous()
            v_tm = v_hf.transpose(0, 1).contiguous()
            dk_tm = torch.zeros_like(k_tm, dtype=torch.float32)
            dv_tm = torch.zeros_like(v_tm, dtype=torch.float32)
            o_tm, lse_tm = triton_flash_qsa_fwd(q, k_tm, v_tm, topg, kv_layout="token_major")
            fwd_tm = _time_cuda_op(
                lambda: triton_flash_qsa_fwd(q, k_tm, v_tm, topg, kv_layout="token_major"),
                warmup=warm,
                repeats=reps,
            )

            def _bwd_tm():
                dk_tm.zero_()
                dv_tm.zero_()
                triton_flash_qsa_bwd(
                    q, k_tm, v_tm, topg, o_tm, lse_tm, grad_out, dk_tm, dv_tm,
                    kv_layout="token_major", atomic_sem="relaxed",
                )

            bwd_tm = _time_cuda_op(_bwd_tm, warmup=warm, repeats=reps)
            records.append(
                {
                    "kind": "kernel_layout",
                    "op": "direct_qsa_relaxed",
                    "layout": "token_major_zero_copy",
                    "pattern": "zipf",
                    "T": T,
                    "fwd": fwd_tm,
                    "bwd": bwd_tm,
                    "total_median_ms": round(fwd_tm["median_ms"] + bwd_tm["median_ms"], 3),
                }
            )
            del k_tm, v_tm, dk_tm, dv_tm

        del q, k_hf, v_hf, grad_out, topg
        torch.cuda.empty_cache()

    # 2. Controlled rho_64 sweep at T = 131,072: Direct-QSA vs Union-SDPA (EFFICIENT + CUDNN)
    T_rho = 131_072
    torch.manual_seed(seed + 999)
    q_r = (torch.randn(T_rho, NUM_Q_HEADS, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.25)
    k_r = (torch.randn(NUM_KV_HEADS, T_rho, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.25)
    v_r = (torch.randn(NUM_KV_HEADS, T_rho, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.25)
    go_r = torch.randn_like(q_r)
    for r in rho_banks_list:
        topg_r = generate_synthetic_routes(T_rho, pattern="controlled_rho", n_groups=512, rho_banks=r, seed=seed + r, device=dev)
        rho_m = measure_rho_64(topg_r)
        dk_r = allocate_matching_kv_accumulator(k_r)
        dv_r = allocate_matching_kv_accumulator(v_r)

        def _dir_full():
            o, lse = triton_flash_qsa_fwd(q_r, k_r, v_r, topg_r, kv_layout="head_first")
            dk_r.zero_()
            dv_r.zero_()
            triton_flash_qsa_bwd(q_r, k_r, v_r, topg_r, o, lse, go_r, dk_r, dv_r, atomic_sem="relaxed")

        dir_t = _time_cuda_op(_dir_full, warmup=1, repeats=3)
        records.append(
            {
                "kind": "rho_sweep",
                "op": "direct_qsa_relaxed",
                "T": T_rho,
                "target_rho": r,
                "measured_rho_mean": rho_m["mean"],
                "measured_rho_max": rho_m["max"],
                "total": dir_t,
            }
        )

        # Union-SDPA EFFICIENT_ATTENTION
        try:
            eff_t = _time_cuda_op(
                lambda: run_union_sdpa_step(q_r, k_r, v_r, topg_r, go_r, backend=SDPBackend.EFFICIENT_ATTENTION),
                warmup=1,
                repeats=2,
            )
            records.append(
                {
                    "kind": "rho_sweep",
                    "op": "union_sdpa_efficient",
                    "T": T_rho,
                    "target_rho": r,
                    "measured_rho_mean": rho_m["mean"],
                    "measured_rho_max": rho_m["max"],
                    "total": eff_t,
                }
            )
        except Exception as exc:
            records.append({"kind": "rho_sweep", "op": "union_sdpa_efficient", "T": T_rho, "target_rho": r, "error": str(exc)})

        # Capped CUDNN_ATTENTION check (skip highest rho if too slow; cap at 2 repeats)
        if r in (1, 12, 32):
            try:
                cdn_t = _time_cuda_op(
                    lambda: run_union_sdpa_step(q_r, k_r, v_r, topg_r, go_r, backend=SDPBackend.CUDNN_ATTENTION),
                    warmup=1,
                    repeats=min(2, cudnn_432k_repeats),
                )
                records.append(
                    {
                        "kind": "rho_sweep",
                        "op": "union_sdpa_cudnn",
                        "T": T_rho,
                        "target_rho": r,
                        "measured_rho_mean": rho_m["mean"],
                        "measured_rho_max": rho_m["max"],
                        "total": cdn_t,
                    }
                )
            except Exception as exc:
                records.append({"kind": "rho_sweep", "op": "union_sdpa_cudnn", "T": T_rho, "target_rho": r, "error": str(exc)})
        del topg_r
        torch.cuda.empty_cache()

    del q_r, k_r, v_r, go_r
    torch.cuda.empty_cache()

    # 3. 30-repeat numerical spread of acq_rel vs relaxed at T = 4097 (hot shared groups)
    T_sp = 4097
    torch.manual_seed(seed + 4097)
    q_s = (torch.randn(T_sp, NUM_Q_HEADS, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.5)
    k_s = (torch.randn(NUM_KV_HEADS, T_sp, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.5)
    v_s = (torch.randn(NUM_KV_HEADS, T_sp, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.5)
    go_s = torch.randn_like(q_s)
    topg_s = generate_synthetic_routes(T_sp, pattern="zipf", n_groups=64, seed=seed + 4097, device=dev)
    topg_s[256:, :32] = torch.arange(32, device=dev, dtype=torch.int32)
    o_s, lse_s = triton_flash_qsa_fwd(q_s, k_s, v_s, topg_s, kv_layout="head_first")

    for sem in ("acq_rel", "relaxed"):
        dks = []
        times_ms = []
        for _ in range(relaxed_repeats):
            dk = allocate_matching_kv_accumulator(k_s)
            dv = allocate_matching_kv_accumulator(v_s)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            triton_flash_qsa_bwd(q_s, k_s, v_s, topg_s, o_s, lse_s, go_s, dk, dv, atomic_sem=sem)
            ev1.record()
            torch.cuda.synchronize()
            times_ms.append(round(ev0.elapsed_time(ev1), 3))
            dks.append(dk.cpu())
        base_dk = dks[0]
        base_norm = max(float(base_dk.double().norm().item()), 1e-8)
        abs_diffs = [float((d - base_dk).abs().max().item()) for d in dks[1:]]
        rel_l2s = [float((d.double() - base_dk.double()).norm().item() / base_norm) for d in dks[1:]]
        cos_vals = [
            float(F.cosine_similarity(d.double().reshape(1, -1), base_dk.double().reshape(1, -1)).item())
            for d in dks[1:]
        ]
        records.append(
            {
                "kind": "atomic_ordering_spread",
                "atomic_sem": sem,
                "T": T_sp,
                "repeats": relaxed_repeats,
                "bwd_median_ms": round(statistics.median(times_ms), 3),
                "fp32_dk_max_abs_spread": max(abs_diffs),
                "fp32_dk_max_rel_l2_spread": max(rel_l2s),
                "fp32_dk_min_cos": min(cos_vals),
            }
        )

    return records
