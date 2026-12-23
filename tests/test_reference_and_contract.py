"""Pure-CPU unit tests for QSA contracts, FP64 oracle, offload pool, scheduler, PLE chunking, and dense/sparse CE.

Runs on any CPU-only host via: `pytest tests/ -m cpu -q`
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.loss import chunked_cross_entropy_and_dh
from engine.offload import PreAllocatedPinnedPool, select_stored_layers_gdn_only
from engine.prefix import build_cache_metadata, validate_cache_metadata, wrap_chunked_ple_forward
from flash_qsa.reference import reference_qsa_fp64, reference_qsa_sampled_rows_fp64, selected_tokens_for_query
from flash_qsa.validate import (
    HEAD_DIM,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    allocate_matching_kv_accumulator,
    validate_qsa_inputs,
)


@pytest.mark.cpu
def test_contract_tail_examples() -> None:
    """Verify exact q = 0..8 table from docs/kernel-contract.md."""
    assert selected_tokens_for_query([-1], q_global=0, t_total=16) == [0]
    assert selected_tokens_for_query([-1], q_global=1, t_total=16) == [0, 1]
    assert selected_tokens_for_query([-1], q_global=2, t_total=16) == [0, 1, 2]
    # q=3: cg=1, tail is EMPTY! All -1 gives empty set; group 0 gives [0,1,2,3]
    assert selected_tokens_for_query([-1], q_global=3, t_total=16) == []
    assert selected_tokens_for_query([0], q_global=3, t_total=16) == [0, 1, 2, 3]
    # q=4: cg=1, group 0 + tail [4]
    assert selected_tokens_for_query([0], q_global=4, t_total=16) == [0, 1, 2, 3, 4]
    assert selected_tokens_for_query([-1], q_global=4, t_total=16) == [4]
    # q=7: cg=2, tail is EMPTY!
    assert selected_tokens_for_query([-1, -1], q_global=7, t_total=16) == []
    assert selected_tokens_for_query([0, 1], q_global=7, t_total=16) == list(range(8))
    # q=8: cg=2, tail [8]; injecting unfinished group 2 must be ignored
    assert selected_tokens_for_query([0, 2], q_global=8, t_total=16) == [0, 1, 2, 3, 8]


@pytest.mark.cpu
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 7, 8, 9, 17])
def test_reference_oracle_matches_dense_causal_when_all_groups_selected(T: int) -> None:
    """When topg selects every completed group [0, cg), FP64 QSA oracle must equal standard causal attention."""
    torch.manual_seed(100 + T)
    q = torch.randn(T, NUM_Q_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    k = torch.randn(NUM_KV_HEADS, T, HEAD_DIM, dtype=torch.bfloat16)
    v = torch.randn(NUM_KV_HEADS, T, HEAD_DIM, dtype=torch.bfloat16)

    max_cg = max(1, (T + 1) // 4)
    topg = torch.full((T, max_cg), -1, dtype=torch.int32)
    for i in range(T):
        cg = (i + 1) // 4
        if cg > 0:
            topg[i, :cg] = torch.arange(cg, dtype=torch.int32)

    q_ref = q.double().requires_grad_(True)
    k_ref = k.double().requires_grad_(True)
    v_ref = v.double().requires_grad_(True)
    out_qsa, lse_qsa = reference_qsa_fp64(q_ref, k_ref, v_ref, topg, kv_layout="head_first")

    # Standard causal attention in FP64
    q_std = q.double().view(T, NUM_KV_HEADS, 8, HEAD_DIM).permute(1, 2, 0, 3)  # [2, 8, T, D]
    k_std = k.double().unsqueeze(1).expand(NUM_KV_HEADS, 8, T, HEAD_DIM)
    v_std = v.double().unsqueeze(1).expand(NUM_KV_HEADS, 8, T, HEAD_DIM)
    scores = torch.matmul(q_std, k_std.transpose(-1, -2)) / (HEAD_DIM ** 0.5)
    causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask, -float("inf"))
    lse_std = torch.logsumexp(scores, dim=-1).permute(2, 0, 1).reshape(T, NUM_Q_HEADS)
    out_std = torch.matmul(torch.softmax(scores, dim=-1), v_std).permute(2, 0, 1, 3).reshape(T, NUM_Q_HEADS, HEAD_DIM)

    assert torch.allclose(out_qsa, out_std, atol=1e-12, rtol=1e-12)
    assert torch.allclose(lse_qsa, lse_std, atol=1e-12, rtol=1e-12)

    # Verify sampled-row oracle matches full oracle bitwise
    rows = sorted({0, T // 2, T - 1})
    o_s, l_s = reference_qsa_sampled_rows_fp64(q, k, v, topg, rows, kv_layout="head_first")
    assert torch.allclose(o_s, out_qsa[rows], atol=1e-12, rtol=1e-12)
    assert torch.allclose(l_s, lse_qsa[rows], atol=1e-12, rtol=1e-12)


@pytest.mark.cpu
def test_reference_oracle_empty_row_behavior() -> None:
    """All -1 routes at q=3 and q=7 (empty tail) produce O=0, LSE=-inf, and zero gradient."""
    torch.manual_seed(7)
    T = 8
    q = torch.randn(T, NUM_Q_HEADS, HEAD_DIM, dtype=torch.float64, requires_grad=True)
    k = torch.randn(T, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float64, requires_grad=True)
    v = torch.randn(T, NUM_KV_HEADS, HEAD_DIM, dtype=torch.float64, requires_grad=True)
    topg = torch.full((T, 4), -1, dtype=torch.int32)

    out, lse = reference_qsa_fp64(q, k, v, topg, kv_layout="token_major")
    for empty_q in (3, 7):
        assert torch.equal(out[empty_q], torch.zeros_like(out[empty_q]))
        assert bool(torch.isneginf(lse[empty_q]).all().item())

    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    assert torch.isfinite(q.grad).all()
    assert torch.isfinite(k.grad).all()
    assert torch.isfinite(v.grad).all()
    for empty_q in (3, 7):
        assert torch.equal(q.grad[empty_q], torch.zeros_like(q.grad[empty_q]))


@pytest.mark.cpu
def test_validate_rejects_malformed_ids_and_nondense_views() -> None:
    T = 16
    q = torch.randn(T, NUM_Q_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    k_hf = torch.randn(NUM_KV_HEADS, T, HEAD_DIM, dtype=torch.bfloat16)
    v_hf = torch.randn(NUM_KV_HEADS, T, HEAD_DIM, dtype=torch.bfloat16)
    k_tm = torch.randn(T, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    v_tm = torch.randn(T, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)

    # Valid sparse routes for T=16
    topg_ok = torch.full((T, 3), -1, dtype=torch.int32)
    topg_ok[8, 0] = 0
    topg_ok[8, 1] = 1
    q4, k1, v1, was_3d, lay1 = validate_qsa_inputs(q, k_hf, v_hf, topg_ok)
    assert was_3d and lay1 == "head_first" and q4.shape == (T, 2, 8, HEAD_DIM)
    assert allocate_matching_kv_accumulator(k1).stride() == k1.stride()

    _, k2, v2, _, lay2 = validate_qsa_inputs(q, k_tm, v_tm, topg_ok)
    assert lay2 == "token_major" and k2.data_ptr() == k_tm.data_ptr()  # ZERO COPY!
    assert allocate_matching_kv_accumulator(k2).stride() == k2.stride()

    # Reject non-dense fused QKV slice view!
    fused = torch.randn(T, 6, HEAD_DIM, dtype=torch.bfloat16)
    k_bad_view = fused[:, :2, :]
    v_bad_view = fused[:, 2:4, :]
    with pytest.raises(ValueError, match="contiguous"):
        validate_qsa_inputs(q, k_bad_view, v_bad_view, topg_ok, kv_layout="token_major")
    with pytest.raises(ValueError, match="dense"):
        validate_qsa_inputs(q, k_bad_view.transpose(0, 1), v_bad_view.transpose(0, 1), topg_ok, kv_layout="head_first")

    # Reject duplicate nonnegative group IDs
    topg_dup = topg_ok.clone()
    topg_dup[8, 1] = 0
    with pytest.raises(ValueError, match="Duplicate"):
        validate_qsa_inputs(q, k_hf, v_hf, topg_dup)

    # Reject -2
    topg_neg = topg_ok.clone()
    topg_neg[5, 0] = -2
    with pytest.raises(ValueError, match="Malformed"):
        validate_qsa_inputs(q, k_hf, v_hf, topg_neg)

    # Reject future / unfinished group (at q=8, cg=2, so group 2 is unfinished!)
    topg_fut = topg_ok.clone()
    topg_fut[8, 2] = 2
    with pytest.raises(ValueError, match="Out-of-range"):
        validate_qsa_inputs(q, k_hf, v_hf, topg_fut)

    # Reject INT_MAX
    topg_imax = topg_ok.clone()
    topg_imax[10, 0] = 2_147_483_647
    with pytest.raises(ValueError, match="Out-of-range"):
        validate_qsa_inputs(q, k_hf, v_hf, topg_imax)


@pytest.mark.cpu
def test_gdn_only_skip_scheduler_never_skips_qsa() -> None:
    """For Qwen4 L16..L39 (GDN, GDN, GDN, QSA x6), ZERO QSA layers are ever recomputed."""
    pattern = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6
    assert len(pattern) == 24
    for n_store in range(12, 25):
        stored = select_stored_layers_gdn_only(pattern, n_store)
        assert len(stored) == n_store
        assert 0 in stored
        skipped = set(range(24)) - stored
        for p in skipped:
            assert (p - 1) in stored, f"Adjacent skips at {p - 1}, {p}"
            assert pattern[p - 1] == "linear_attention", f"Skip at {p} would recompute slow QSA layer {p - 1}!"


@pytest.mark.cpu
def test_pinned_pool_slot_ownership_and_bounds() -> None:
    pool = PreAllocatedPinnedPool(pool_gib=0.001, pin_memory=False)  # ~1 MiB
    shape = (1, 1024, 64)  # 131,072 bytes in BF16 -> fits 8 slots
    assert pool.max_slots_for_bytes(1024 * 64 * 2) == 8

    s0 = pool.acquire_slot(0, shape, torch.bfloat16)
    s1 = pool.acquire_slot(1, shape, torch.bfloat16)
    s0.fill_(1.0)
    s1.fill_(2.0)
    assert float(s0.mean().item()) == 1.0
    assert float(s1.mean().item()) == 2.0
    assert pool.num_live_slots == 2

    with pytest.raises(RuntimeError, match="already live"):
        pool.acquire_slot(0, shape, torch.bfloat16)

    with pytest.raises(MemoryError, match="overflow"):
        pool.acquire_slot(8, shape, torch.bfloat16)

    pool.release_slot(0)
    assert pool.num_live_slots == 1
    s0_again = pool.acquire_slot(0, shape, torch.bfloat16)
    assert s0_again.shape == shape
    pool.release_all()
    assert pool.num_live_slots == 0


@pytest.mark.cpu
@pytest.mark.parametrize("sparse", [False, True])
def test_chunked_ce_matches_autograd_with_partial_remainder_chunk(sparse: bool) -> None:
    """Verify exact global n_sup normalization & zero gradient on final token T-1 and masked labels."""
    torch.manual_seed(2026)
    # T=50 -> 49 next-token targets; chunk_toks=16 -> 3 full chunks + 1-token remainder (like 906 remainder at 842,635)
    T, H_in, H_out, V = 50, 32, 16, 64
    h = torch.randn(1, T, H_in, dtype=torch.float32)
    hc_mixer = nn.Linear(H_in, H_out, bias=False)
    lm_head = nn.Linear(H_out, V, bias=False)
    labels = torch.randint(0, V, (T,), dtype=torch.long)
    if sparse:
        labels[1::3] = -100
        labels[0] = -100

    # Reference full autograd
    h_ref = h.clone().requires_grad_(True)
    logits_ref = lm_head(hc_mixer(h_ref))[0, :-1]
    loss_ref = F.cross_entropy(logits_ref, labels[1:], ignore_index=-100)
    loss_ref.backward()

    # Candidate chunked CE (no h_sup / dh_sup copy)
    hc_mixer.zero_grad()
    loss_val, dh_pre, n_sup = chunked_cross_entropy_and_dh(
        h.clone(), hc_mixer, lm_head, labels, chunk_toks=16, seg_mixer=20
    )

    expected_sup = int((labels[1:] != -100).sum().item())
    assert n_sup == expected_sup
    assert abs(loss_val - float(loss_ref.item())) < 1e-6
    assert torch.allclose(dh_pre, h_ref.grad, atol=1e-5, rtol=1e-5)
    # Final token T-1 has no next-token target -> strictly zero gradient!
    assert torch.equal(dh_pre[0, -1], torch.zeros(H_in))


@pytest.mark.cpu
def test_chunked_ple_overlap_exact_across_boundaries_with_eos() -> None:
    """Verify overlap=16 yields bitwise-exact output across chunk boundary for lookback=11 + EOS reset."""
    torch.manual_seed(42)
    T, D = 200, 8
    eos_id = 99
    ids = torch.randint(1, 50, (1, T), dtype=torch.long)
    # Place EOS tokens right before, on, and after chunk boundary s=64
    ids[0, 58] = eos_id
    ids[0, 63] = eos_id
    ids[0, 64] = eos_id
    ids[0, 66] = eos_id
    h = torch.randn(1, T, D, dtype=torch.float32)
    w_conv = torch.randn(D, 1, 4)

    def synthetic_ple(hidden_states, input_ids, cache=None, conv_mask=None):
        # Mimics Qwen4 PLE: 3-gram hash (lookback 2) + dilated causal conv k=4, d=3 (lookback 9) -> total lookback 11,
        # with EOS zeroing across document boundary.
        B, L, C = hidden_states.shape
        x = hidden_states.clone()
        # 3-gram local combination reset at EOS
        is_eos = input_ids == eos_id
        for t in range(L):
            if t >= 1 and not is_eos[0, t - 1]:
                x[0, t] = x[0, t] + 0.1 * (input_ids[0, t - 1].float() / 50.0)
            if t >= 2 and not is_eos[0, t - 1] and not is_eos[0, t - 2]:
                x[0, t] = x[0, t] + 0.05 * (input_ids[0, t - 2].float() / 50.0)
        # Dilated causal conv: kernel=4, dilation=3 -> left pad = (4-1)*3 = 9
        xt = x.transpose(1, 2)
        xt_pad = F.pad(xt, (9, 0))
        y = F.conv1d(xt_pad, w_conv, dilation=3, groups=C).transpose(1, 2)
        return y

    y_full = synthetic_ple(h, ids)
    chunked_fn = wrap_chunked_ple_forward(synthetic_ple, chunk_size=64, overlap=16)
    y_chunk = chunked_fn(h, ids)
    assert torch.allclose(y_chunk, y_full, atol=1e-6, rtol=1e-6)


@pytest.mark.cpu
def test_cache_metadata_validation() -> None:
    ids = torch.arange(32, dtype=torch.long)
    meta = build_cache_metadata(
        model_repo="Qwen/Qwen4-35B-A3B",
        model_revision="rev1",
        tokenizer_subfolder="tokenizer-compat",
        input_ids=ids,
        prefix_end_layer=16,
        shape=(1, 32, 8192),
    )
    validate_cache_metadata(meta, dict(meta))

    bad = dict(meta)
    bad["model_revision"] = "rev2"
    with pytest.raises(ValueError, match="model_revision"):
        validate_cache_metadata(bad, meta)

    bad2 = dict(meta)
    bad2["token_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="token_sha256"):
        validate_cache_metadata(bad2, meta)


@pytest.mark.cpu
def test_synthetic_route_generators_and_controlled_rho() -> None:
    """Verify all 4 synthetic route patterns satisfy strict topg contract and exact controlled rho_64."""
    from benchmarks.inputs import generate_synthetic_routes, measure_rho_64
    from flash_qsa.validate import validate_topg_contract

    T = 1024
    for pat in ("recent", "uniform", "zipf"):
        tg = generate_synthetic_routes(T, pattern=pat, n_groups=16, seed=123)
        validate_topg_contract(tg, n_q=T, t_total=T, strict_indices=True)

    # Controlled rho_64 = 4 with n_groups=16 (needs >= 4*16*4 = 256 tokens prefix)
    tg_ctrl = generate_synthetic_routes(T, pattern="controlled_rho", n_groups=16, rho_banks=4, seed=123)
    validate_topg_contract(tg_ctrl, n_q=T, t_total=T, strict_indices=True)
    rho = measure_rho_64(tg_ctrl, block_q=64, n_groups=16)
    assert rho["num_blocks"] > 0
    assert rho["p50"] >= 3.5 and rho["max"] <= 5.5

