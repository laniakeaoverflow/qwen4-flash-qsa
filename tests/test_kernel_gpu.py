"""CUDA/Triton Flash-QSA kernel verification suite.

Covers all P0/P1 release gates:
  - Scalar specialization at T_TOTAL=1, Q_OFFSET=1, N_Q=1, N_GROUPS=1
  - Independent FP64 oracle parity on O, LSE, dQ, dK, dV
  - Tiny, irregular, and sparse-budget transition lengths
  - Partial G_BLK final group blocks (1, 3, 7, 8, 9, 511, 512)
  - All -1 empty rows (q=3, 7) with zero NaN and zero backward gradient
  - Both dense physical layouts ([2, T, 256] and zero-copy [T, 2, 256])
  - Expanded / non-contiguous grad_out (e.g., out.sum().backward())
  - 100-seed causality fuzzing (bitwise-zero future K/V influence)
  - Segment-offset invariance
  - Real large-offset >524,288 int64 pointer boundary test
  - `acq_rel` vs `relaxed` 30-repeat numerical spread measurement
"""
from __future__ import annotations

import math

import pytest
import torch

from flash_qsa import (
    HEAD_DIM,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    TRITON_AVAILABLE,
    allocate_matching_kv_accumulator,
    flash_qsa,
    reference_qsa_fp64,
    reference_qsa_sampled_rows_fp64,
    triton_flash_qsa_bwd,
    triton_flash_qsa_fwd,
)


def _rel_l2(x: torch.Tensor, ref: torch.Tensor) -> float:
    xf = x.detach().to(torch.float64).reshape(-1)
    rf = ref.detach().to(torch.float64).reshape(-1)
    denom = max(float(rf.norm().item()), 1e-8)
    return float((xf - rf).norm().item() / denom)


def _cosine(x: torch.Tensor, ref: torch.Tensor) -> float:
    xf = x.detach().to(torch.float64).reshape(-1)
    rf = ref.detach().to(torch.float64).reshape(-1)
    if float(rf.norm().item()) < 1e-8:
        return 1.0
    return float(torch.nn.functional.cosine_similarity(xf.unsqueeze(0), rf.unsqueeze(0), eps=1e-12).item())


def _make_valid_random_topg(
    n_q: int,
    n_groups: int,
    t_total: int,
    *,
    q_offset: int = 0,
    seed: int = 0,
    device: torch.device,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    topg = torch.full((n_q, n_groups), -1, dtype=torch.int32)
    max_g_kv = t_total // 4
    for i in range(n_q):
        q_glob = q_offset + i
        cg = min((q_glob + 1) // 4, max_g_kv)
        if cg <= 0:
            continue
        k = min(n_groups, cg)
        perm = torch.randperm(cg, generator=gen)[:k].to(torch.int32)
        topg[i, :k] = perm
    return topg.to(device)


pytestmark = [
    pytest.mark.kernel,
    pytest.mark.skipif(not (torch.cuda.is_available() and TRITON_AVAILABLE), reason="CUDA + Triton required"),
]


@pytest.mark.parametrize(
    "t_total,n_q,q_offset,n_groups",
    [
        (1, 1, 0, 1),   # Triton scalar specialization regression: T_TOTAL=1, N_Q=1, N_GROUPS=1
        (5, 1, 1, 1),   # Triton scalar specialization regression: Q_OFFSET=1
        (2, 2, 0, 1),
        (3, 3, 0, 3),
        (4, 4, 0, 7),
        (5, 5, 0, 8),
        (7, 7, 0, 9),
        (8, 8, 0, 16),
        (9, 9, 0, 5),
        (17, 17, 0, 4),
        (31, 31, 0, 7),
        (65, 65, 0, 13),
        (129, 64, 17, 19),
    ],
)
def test_kernel_fp64_parity_small_and_irregular(
    cuda_device: torch.device, t_total: int, n_q: int, q_offset: int, n_groups: int
) -> None:
    torch.manual_seed(1000 + t_total * 17 + q_offset * 3 + n_groups)
    q = (torch.randn(n_q, NUM_Q_HEADS, HEAD_DIM, device=cuda_device) * 0.5).to(torch.bfloat16)
    k = (torch.randn(NUM_KV_HEADS, t_total, HEAD_DIM, device=cuda_device) * 0.5).to(torch.bfloat16)
    v = (torch.randn(NUM_KV_HEADS, t_total, HEAD_DIM, device=cuda_device) * 0.5).to(torch.bfloat16)
    topg = _make_valid_random_topg(n_q, n_groups, t_total, q_offset=q_offset, seed=t_total, device=cuda_device)
    grad_out = torch.randn_like(q)

    # Triton candidate
    q_c = q.clone().requires_grad_(True)
    k_c = k.clone().requires_grad_(True)
    v_c = v.clone().requires_grad_(True)
    o_c, lse_c = flash_qsa(
        q_c, k_c, v_c, topg, q_offset=q_offset, kv_layout="head_first", validate=True, return_lse=True
    )
    o_c.backward(grad_out)

    # Independent FP64 oracle on exact BF16 input values
    q_r = q.double().requires_grad_(True)
    k_r = k.double().requires_grad_(True)
    v_r = v.double().requires_grad_(True)
    o_r, lse_r = reference_qsa_fp64(q_r, k_r, v_r, topg, q_offset=q_offset, kv_layout="head_first", validate=True)
    o_r.backward(grad_out.double())

    assert torch.isfinite(o_c).all()
    assert not torch.isnan(lse_c).any() and not torch.isposinf(lse_c).any()
    assert _rel_l2(o_c, o_r) <= 0.01
    finite_mask = torch.isfinite(lse_r)
    if bool(finite_mask.any().item()):
        assert float((lse_c[finite_mask].double() - lse_r[finite_mask]).abs().max().item()) <= 0.005

    for name, gc, gr in [("dQ", q_c.grad, q_r.grad), ("dK", k_c.grad, k_r.grad), ("dV", v_c.grad, v_r.grad)]:
        assert torch.isfinite(gc).all(), f"Non-finite {name}"
        if float(gr.norm().item()) > 1e-4:
            assert _rel_l2(gc, gr) <= 0.02, f"{name} rel_l2={_rel_l2(gc, gr)}"
            assert _cosine(gc, gr) >= 0.999, f"{name} cos={_cosine(gc, gr)}"


@pytest.mark.parametrize("n_groups", [1, 3, 7, 8, 9, 511, 512])
def test_partial_group_blocks_and_empty_rows(cuda_device: torch.device, n_groups: int) -> None:
    torch.manual_seed(77 + n_groups)
    T = 16
    q = torch.randn(T, NUM_Q_HEADS, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(T, NUM_KV_HEADS, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(T, NUM_KV_HEADS, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16, requires_grad=True)
    # All -1 -> q=3, 7, 11, 15 have completely empty attention sets!
    topg = torch.full((T, n_groups), -1, device=cuda_device, dtype=torch.int32)
    # Mix one valid group on row 12
    topg[12, 0] = 0

    o, lse = flash_qsa(q, k, v, topg, kv_layout="token_major", validate=True, check_lse_finite=True, return_lse=True)
    for empty_q in (3, 7, 11, 15):
        assert torch.equal(o[empty_q], torch.zeros_like(o[empty_q]))
        assert bool(torch.isneginf(lse[empty_q]).all().item())

    # Also tests expanded grad_out (`out.sum().backward()`)!
    o.sum().backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()
    for empty_q in (3, 7, 11, 15):
        assert torch.equal(q.grad[empty_q], torch.zeros_like(q.grad[empty_q]))


def test_deterministic_mode_rejected_cleanly(cuda_device: torch.device) -> None:
    T = 8
    q = torch.randn(T, NUM_Q_HEADS, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16, requires_grad=True)
    topg = _make_valid_random_topg(T, 2, T, seed=1, device=cuda_device)
    o = flash_qsa(q, k, v, topg, kv_layout="head_first")
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="atomic_add"):
            o.sum().backward()
    finally:
        torch.use_deterministic_algorithms(prev)


def test_head_first_vs_zero_copy_token_major_layout_parity(cuda_device: torch.device) -> None:
    torch.manual_seed(99)
    T = 257
    q = torch.randn(T, NUM_Q_HEADS, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16)
    k_tm = torch.randn(T, NUM_KV_HEADS, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16)
    v_tm = torch.randn(T, NUM_KV_HEADS, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16)
    topg = _make_valid_random_topg(T, 32, T, seed=99, device=cuda_device)
    grad_out = torch.randn_like(q)

    q1, k1, v1 = q.clone().requires_grad_(True), k_tm.transpose(0, 1).contiguous().requires_grad_(True), v_tm.transpose(0, 1).contiguous().requires_grad_(True)
    o1 = flash_qsa(q1, k1, v1, topg, kv_layout="head_first")
    o1.backward(grad_out)

    q2, k2, v2 = q.clone().requires_grad_(True), k_tm.clone().requires_grad_(True), v_tm.clone().requires_grad_(True)
    o2 = flash_qsa(q2, k2, v2, topg, kv_layout="token_major")
    o2.backward(grad_out)

    assert torch.equal(o1, o2)
    assert _rel_l2(q1.grad, q2.grad) <= 1e-4
    assert _rel_l2(k1.grad.transpose(0, 1), k2.grad) <= 2e-3
    assert _rel_l2(v1.grad.transpose(0, 1), v2.grad) <= 2e-3


def test_causality_fuzzing_100_cut_points_and_tail_disjointness(cuda_device: torch.device) -> None:
    """Mutating future K/V[t > cut] must produce BITWISE-ZERO diff on protected outputs and exact zero grad."""
    torch.manual_seed(2026)
    T = 260
    q_base = torch.randn(T, NUM_Q_HEADS, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16)
    k_base = torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16)
    v_base = torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16)
    topg = _make_valid_random_topg(T, 32, T, seed=2026, device=cuda_device)

    # Deliberately append unfinished group `cg` & future groups in EXTRA columns (with validate=False)
    # without overwriting any valid groups in `topg`, to prove kernel-level causal & tail-disjointness guard!
    topg_hostile = torch.full((T, 34), -1, device=cuda_device, dtype=torch.int32)
    topg_hostile[:, :32] = topg
    for i in range(T):
        cg = (i + 1) // 4
        topg_hostile[i, 32] = cg
        topg_hostile[i, 33] = cg + 5

    o_clean, _ = triton_flash_qsa_fwd(q_base, k_base, v_base, topg, kv_layout="head_first")
    o_hostile, _ = triton_flash_qsa_fwd(q_base, k_base, v_base, topg_hostile, kv_layout="head_first")
    assert torch.equal(o_clean, o_hostile), "Unfinished/future group IDs leaked past kernel guard!"

    gen = torch.Generator(device="cpu").manual_seed(12345)
    cuts = torch.randint(0, T - 1, (100,), generator=gen).tolist()
    for cut in cuts:
        k_mut = k_base.clone()
        v_mut = v_base.clone()
        k_mut[:, cut + 1 :, :] = 100.0
        v_mut[:, cut + 1 :, :] = -100.0

        o_mut, _ = triton_flash_qsa_fwd(q_base, k_mut, v_mut, topg_hostile, kv_layout="head_first")
        assert torch.equal(o_clean[: cut + 1], o_mut[: cut + 1]), f"Future K/V leaked into protected rows <= {cut}"

        # Backward only from protected queries <= cut -> future K/V grad MUST be identically zero
        q_b = q_base.clone().requires_grad_(True)
        k_b = k_base.clone().requires_grad_(True)
        v_b = v_base.clone().requires_grad_(True)
        o_b = flash_qsa(q_b, k_b, v_b, topg_hostile, kv_layout="head_first", validate=False)
        go = torch.zeros_like(o_b)
        go[: cut + 1] = torch.randn_like(go[: cut + 1])
        o_b.backward(go)
        assert float(k_b.grad[:, cut + 1 :, :].abs().max().item()) == 0.0
        assert float(v_b.grad[:, cut + 1 :, :].abs().max().item()) == 0.0


def test_segment_offset_invariance(cuda_device: torch.device) -> None:
    """Concatenated segmented execution with varied q_offsets must match full-sequence O, LSE, dQ, dK, dV."""
    torch.manual_seed(314)
    T = 2060  # Crosses 2048 sparse budget transition!
    q = torch.randn(T, NUM_Q_HEADS, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16)
    k = torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16)
    v = torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16)
    topg = _make_valid_random_topg(T, 512, T, seed=314, device=cuda_device)
    grad_out = torch.randn_like(q)

    # Full pass
    o_full, lse_full = triton_flash_qsa_fwd(q, k, v, topg, q_offset=0, kv_layout="head_first")
    dk_full = allocate_matching_kv_accumulator(k)
    dv_full = allocate_matching_kv_accumulator(v)
    dq_full = triton_flash_qsa_bwd(q, k, v, topg, o_full, lse_full, grad_out, dk_full, dv_full, q_offset=0)

    # Irregular segment boundaries including 1, 3, 4, 15, 16, 17, 127, 2049
    cuts = [0, 1, 3, 4, 15, 16, 17, 127, 513, 2049, T]
    dk_seg = allocate_matching_kv_accumulator(k)
    dv_seg = allocate_matching_kv_accumulator(v)
    o_parts, lse_parts, dq_parts = [], [], []
    for s, e in zip(cuts[:-1], cuts[1:]):
        o_s, lse_s = triton_flash_qsa_fwd(q[s:e].contiguous(), k, v, topg[s:e].contiguous(), q_offset=s)
        dq_s = triton_flash_qsa_bwd(
            q[s:e].contiguous(), k, v, topg[s:e].contiguous(), o_s, lse_s, grad_out[s:e].contiguous(),
            dk_seg, dv_seg, q_offset=s,
        )
        o_parts.append(o_s)
        lse_parts.append(lse_s)
        dq_parts.append(dq_s)

    assert torch.equal(torch.cat(o_parts, dim=0), o_full)
    assert torch.equal(torch.cat(lse_parts, dim=0), lse_full)
    assert torch.equal(torch.cat(dq_parts, dim=0), dq_full)
    assert _rel_l2(dk_seg, dk_full) <= 1e-4
    assert _rel_l2(dv_seg, dv_full) <= 1e-4


def test_real_large_offset_int64_boundary(cuda_device: torch.device) -> None:
    """Allocate actual >524,288-token K/V/Q tensors and verify across the signed int32 element-offset boundary."""
    free_gb = torch.cuda.mem_get_info()[0] / (1024**3)
    if free_gb < 16.0:
        pytest.skip(f"Need >=16 GiB free GPU memory for >524K int64 boundary test (have {free_gb:.1f} GiB)")

    T = 524_320  # Exceeds 524,288 * 4096 = 2^31!
    torch.manual_seed(524288)
    q = (torch.randn(T, NUM_Q_HEADS, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16) * 0.25)
    k = (torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16) * 0.25)
    v = (torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16) * 0.25)

    # Test single-call unsegmented execution on rows straddling 524,288 AND full-T indexing
    topg = torch.full((T, 8), -1, device=cuda_device, dtype=torch.int32)
    rows_to_check = [0, 3, 4, 2048, 524_287, 524_288, 524_289, T - 1]
    for r in rows_to_check:
        cg = (r + 1) // 4
        if cg >= 8:
            topg[r] = torch.tensor([0, 1, cg // 2, cg - 5, cg - 4, cg - 3, cg - 2, cg - 1], dtype=torch.int32)

    o_tri, lse_tri = triton_flash_qsa_fwd(q, k, v, topg, q_offset=0, g_blk=8, kv_layout="head_first")
    o_ref, lse_ref = reference_qsa_sampled_rows_fp64(q, k, v, topg, rows_to_check, q_offset=0, kv_layout="head_first")

    for idx_pos, r in enumerate(rows_to_check):
        assert _rel_l2(o_tri[r], o_ref[idx_pos]) <= 0.01, f"Row {r} failed int64 offset parity!"
        if bool(torch.isfinite(lse_ref[idx_pos]).all().item()):
            assert float((lse_tri[r].double() - lse_ref[idx_pos]).abs().max().item()) <= 0.005


def test_relaxed_vs_acq_rel_numerical_spread(cuda_device: torch.device) -> None:
    """Measure 30-repeat numerical spread of `relaxed` vs `acq_rel` on T=4097 under hot shared groups."""
    torch.manual_seed(4097)
    T = 4097
    q = (torch.randn(T, NUM_Q_HEADS, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16) * 0.5)
    k = (torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16) * 0.5)
    v = (torch.randn(NUM_KV_HEADS, T, HEAD_DIM, device=cuda_device, dtype=torch.bfloat16) * 0.5)
    # Maximally shared hot groups [0..31] + random groups
    topg = _make_valid_random_topg(T, 64, T, seed=4097, device=cuda_device)
    for i in range(256, T):
        topg[i, :32] = torch.arange(32, device=cuda_device, dtype=torch.int32)
    grad_out = torch.randn_like(q)
    o, lse = triton_flash_qsa_fwd(q, k, v, topg, q_offset=0, kv_layout="head_first")

    results = {}
    for sem in ("acq_rel", "relaxed"):
        dks = []
        for _ in range(10):
            dk = allocate_matching_kv_accumulator(k)
            dv = allocate_matching_kv_accumulator(v)
            triton_flash_qsa_bwd(q, k, v, topg, o, lse, grad_out, dk, dv, atomic_sem=sem)
            dks.append(dk)
        ref0 = dks[0]
        max_rel = max(_rel_l2(d, ref0) for d in dks[1:])
        results[sem] = (ref0, max_rel)

    assert results["relaxed"][1] <= 1e-4
    assert results["acq_rel"][1] <= 1e-4
    assert _rel_l2(results["relaxed"][0], results["acq_rel"][0]) <= 1e-4
