"""Reproducible GPU systems-forensics microbenchmarks for docs/engineering-report.md.

Probes:
  1. `probe_index_backward_contention`: `clamp_min(0)` vs single `sink_row_T` vs uniform `spread`
     on PyTorch `IndexBackward0` atomic contention.
  2. `probe_moe_combine_determinism`: 20-repeat 3-way comparison on frozen identical MoE expert
     outputs (`bf16_index_add` vs `fp32_index_add` vs atomic-free `bijection_fp32`) + separate
     backward repeatability check.
  3. `probe_pinned_allocation_overhead`: per-step `torch.empty(..., pin_memory=True)` vs one-time
     `PreAllocatedPinnedPool` reuse.
"""
from __future__ import annotations

import statistics
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.model import grouped_mm_experts_forward
from engine.offload import PreAllocatedPinnedPool


def probe_index_backward_contention(
    *,
    num_rows: int = 16384,
    dim: int = 256,
    num_slots: int = 2_097_152,
    invalid_frac: float = 0.5,
    repeats: int = 10,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Reproduce Finding 1: routing invalid indices to a single sink row preserves atomic contention."""
    dev = torch.device("cuda:0")
    torch.manual_seed(seed)
    n_invalid = int(num_slots * invalid_frac)
    n_valid = num_slots - n_invalid

    valid_idx = torch.randint(0, num_rows, (n_valid,), device=dev, dtype=torch.long)
    invalid_mask = torch.cat(
        [
            torch.zeros(n_valid, device=dev, dtype=torch.bool),
            torch.ones(n_invalid, device=dev, dtype=torch.bool),
        ]
    )
    perm = torch.randperm(num_slots, device=dev)
    invalid_mask = invalid_mask[perm]

    # Upstream gradient strictly zeroed on invalid slots (semantically valid forward/backward).
    grad_out = torch.randn((num_slots, dim), device=dev, dtype=torch.bfloat16)
    grad_out[invalid_mask] = 0.0

    strategies: dict[str, tuple[int, torch.Tensor]] = {}
    idx_clamp0 = torch.zeros(num_slots, device=dev, dtype=torch.long)
    idx_clamp0[~invalid_mask] = valid_idx
    strategies["clamp0"] = (num_rows, idx_clamp0)

    idx_sink = torch.full((num_slots,), num_rows, device=dev, dtype=torch.long)
    idx_sink[~invalid_mask] = valid_idx
    strategies["sink_row_T"] = (num_rows + 1, idx_sink)

    idx_spread = torch.arange(num_slots, device=dev, dtype=torch.long) % num_rows
    idx_spread[~invalid_mask] = valid_idx
    strategies["spread_diagnostic"] = (num_rows, idx_spread)

    out: dict[str, Any] = {
        "kind": "forensic_index_backward",
        "num_rows": num_rows,
        "dim": dim,
        "num_slots": num_slots,
        "invalid_frac": invalid_frac,
        "strategies": {},
    }

    for name, (table_rows, idx) in strategies.items():
        fwd_ms, bwd_ms = [], []
        for it in range(repeats + 2):
            src = torch.randn((table_rows, dim), device=dev, dtype=torch.bfloat16, requires_grad=True)
            e0, e1, e2 = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            e0.record()
            gathered = src.index_select(0, idx)
            e1.record()
            gathered.backward(grad_out)
            e2.record()
            torch.cuda.synchronize()
            if it >= 2:
                fwd_ms.append(round(e0.elapsed_time(e1), 3))
                bwd_ms.append(round(e1.elapsed_time(e2), 3))
        out["strategies"][name] = {
            "fwd_median_ms": round(statistics.median(fwd_ms), 3),
            "bwd_median_ms": round(statistics.median(bwd_ms), 3),
            "bwd_min_ms": min(bwd_ms),
            "bwd_max_ms": max(bwd_ms),
        }

    return out


def probe_moe_combine_determinism(
    *,
    num_tokens: int = 8192,
    hidden: int = 2048,
    inter: int = 512,
    num_experts: int = 256,
    top_k: int = 8,
    repeats: int = 20,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Reproduce Finding 5a: 3-way MoE forward combine determinism + separate backward repeatability."""
    dev = torch.device("cuda:0")
    torch.manual_seed(seed)

    class _BenchExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.gate_up_proj = nn.Parameter(
                torch.randn(num_experts, 2 * inter, hidden, device=dev, dtype=torch.bfloat16) * 0.02
            )
            self.down_proj = nn.Parameter(
                torch.randn(num_experts, hidden, inter, device=dev, dtype=torch.bfloat16) * 0.02
            )
            self.act_fn = F.silu

    mod = _BenchExperts()
    h = torch.randn((num_tokens, hidden), device=dev, dtype=torch.bfloat16)
    # Unique top-k experts per token
    logits = torch.randn((num_tokens, num_experts), device=dev)
    top_w, top_idx = torch.topk(logits, k=top_k, dim=-1)
    top_w = F.softmax(top_w, dim=-1).to(torch.bfloat16)
    grad_out = torch.randn_like(h)

    # Compute exact FP64 forward reference from frozen `out_sorted` once
    with torch.no_grad():
        flat_exp = top_idx.reshape(-1)
        flat_w = top_w.reshape(-1)
        order = torch.argsort(flat_exp, stable=True)
        tok_idx = order // top_k
        counts = torch.bincount(flat_exp, minlength=num_experts)
        offs = counts.cumsum(0).to(torch.int32)
        x_s = h.index_select(0, tok_idx)
        gu = torch._grouped_mm(x_s, mod.gate_up_proj.transpose(1, 2), offs=offs)
        gate, up = gu.chunk(2, dim=-1)
        out_s = torch._grouped_mm(mod.act_fn(gate) * up, mod.down_proj.transpose(1, 2), offs=offs)
        out_s = out_s * flat_w.index_select(0, order).unsqueeze(-1).to(out_s.dtype)
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(order.numel(), device=dev, dtype=order.dtype)
        fp64_ref = out_s.index_select(0, inv_order).view(num_tokens, top_k, hidden).double().sum(dim=1).cpu()

    report: dict[str, Any] = {
        "kind": "forensic_moe_determinism",
        "num_tokens": num_tokens,
        "hidden": hidden,
        "num_experts": num_experts,
        "top_k": top_k,
        "repeats": repeats,
        "modes": {},
    }

    for mode in ("bf16_index_add", "fp32_index_add", "bijection_fp32"):
        fwd_outs: list[torch.Tensor] = []
        fwd_times: list[float] = []
        with torch.no_grad():
            for it in range(repeats + 2):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                y = grouped_mm_experts_forward(mod, h, top_idx, top_w, combine_mode=mode)
                e1.record()
                torch.cuda.synchronize()
                if it >= 2:
                    fwd_times.append(round(e0.elapsed_time(e1), 3))
                    fwd_outs.append(y.cpu())

        y0 = fwd_outs[0]
        diff_fracs = [float((y != y0).float().mean().item()) for y in fwd_outs[1:]]
        max_abs_run = [float((y.float() - y0.float()).abs().max().item()) for y in fwd_outs[1:]]
        ref_rel_l2 = float(
            (y0.double() - fp64_ref).norm().item() / max(float(fp64_ref.norm().item()), 1e-8)
        )

        # Separate backward repeatability check (honestly reports input-gather `index_select` backward!)
        bwd_grads: list[torch.Tensor] = []
        for _ in range(min(repeats, 10)):
            h_req = h.detach().clone().requires_grad_(True)
            y = grouped_mm_experts_forward(mod, h_req, top_idx, top_w, combine_mode=mode)
            y.backward(grad_out)
            bwd_grads.append(h_req.grad.detach().cpu())
        g0 = bwd_grads[0]
        bwd_diff_frac = max(float((g != g0).float().mean().item()) for g in bwd_grads[1:])
        bwd_max_abs = max(float((g.float() - g0.float()).abs().max().item()) for g in bwd_grads[1:])

        report["modes"][mode] = {
            "fwd_median_ms": round(statistics.median(fwd_times), 3),
            "fwd_max_diff_element_pct": round(100.0 * max(diff_fracs), 4),
            "fwd_max_abs_run_to_run": max(max_abs_run),
            "fwd_rel_l2_vs_fp64": round(ref_rel_l2, 6),
            "bwd_dh_max_diff_element_pct": round(100.0 * bwd_diff_frac, 4),
            "bwd_dh_max_abs_run_to_run": bwd_max_abs,
        }

    return report


def probe_pinned_allocation_overhead(
    *,
    num_layers: int = 10,
    layer_gib: float = 2.0,
    repeats: int = 3,
) -> dict[str, Any]:
    """Reproduce Finding 4b: per-step `pin_memory=True` cudaHostAlloc vs flat pre-allocated pinned pool.

    Measures both fixed-shape repeats (where PyTorch's CachingHostAllocator hits after the first
    cold allocation) and varied-shape repeats (real variable-length trajectories where shape changes
    miss the host cache and re-trigger OS page-locking), vs slicing a flat uint8 pinned slab.
    """
    n_bytes = int(layer_gib * (1024**3))
    n_bf16 = n_bytes // 2

    fixed_shape_s: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        bufs = [torch.empty((n_bf16,), dtype=torch.bfloat16, pin_memory=True) for _ in range(num_layers)]
        del bufs
        fixed_shape_s.append(round(time.perf_counter() - t0, 3))

    varied_shape_s: list[float] = []
    for r in range(repeats):
        # Distinct trajectory lengths (+64 MiB per step) mimic real SFT/RL length variation
        n_var = n_bf16 + (r + 1) * (32 * 1024 * 1024)
        t0 = time.perf_counter()
        bufs = [torch.empty((n_var,), dtype=torch.bfloat16, pin_memory=True) for _ in range(num_layers)]
        del bufs
        varied_shape_s.append(round(time.perf_counter() - t0, 3))

    pool = PreAllocatedPinnedPool(pool_gib=layer_gib * num_layers + 1.0, pin_memory=True)
    reuse_s: list[float] = []
    for r in range(repeats):
        n_var = n_bf16 + (r + 1) * (8 * 1024 * 1024)
        t0 = time.perf_counter()
        slots = [pool.acquire_slot(i, (n_var,), torch.bfloat16) for i in range(num_layers)]
        del slots
        pool.release_all()
        reuse_s.append(round(time.perf_counter() - t0, 6))

    return {
        "kind": "forensic_pinned_alloc",
        "num_layers": num_layers,
        "layer_gib": layer_gib,
        "fixed_shape_cold_s": fixed_shape_s[0],
        "fixed_shape_cached_median_s": round(statistics.median(fixed_shape_s[1:]), 4) if len(fixed_shape_s) > 1 else fixed_shape_s[0],
        "varied_shape_alloc_median_s": round(statistics.median(varied_shape_s), 3),
        "varied_shape_samples_s": varied_shape_s,
        "pool_one_time_init_s": round(pool.init_s, 3),
        "pool_per_step_slice_median_s": round(statistics.median(reuse_s), 6),
    }
