"""Pure-CPU tests for frozen-boundary (`h15`) provenance, compact route replay, and 4-axis configs."""
from __future__ import annotations

import pytest
import torch

from forensics.replay import (
    QSA_SPARSE_THRESHOLD_TOKENS,
    QSA_UINT16_PAD,
    BoundaryProvenance,
    BoundaryState,
    ReplayConfig,
    decode_moe_routes_uint8,
    decode_qsa_topg_uint16,
    encode_moe_routes_uint8,
    encode_qsa_topg_uint16,
    qsa_layer_uses_sparse_routing,
    validate_boundary_h15,
)


def _build_synthetic_causal_topg(t_total: int, k: int = 512, q_offset: int = 0, n_q: int | None = None) -> torch.Tensor:
    """Fast vectorized valid causal topg covering early incomplete groups and full-budget rows."""
    m = t_total - q_offset if n_q is None else n_q
    q_glob = torch.arange(q_offset, q_offset + m, dtype=torch.int32)
    cg = torch.clamp((q_glob + 1) // 4, max=t_total // 4)  # [m]
    # For each row i, take the last min(k, cg[i]) valid groups: cg[i] - 1 - c for c in [0, k)
    col = torch.arange(k, dtype=torch.int32).unsqueeze(0)  # [1, k]
    cand = cg.unsqueeze(1) - 1 - col  # strictly unique descending IDs, < 0 when col >= cg
    topg = torch.where(cand >= 0, cand, torch.full_like(cand, -1))
    return topg.contiguous()


@pytest.mark.cpu
@pytest.mark.parametrize("seq_len", [2048, 2051, 2052, 4097, 32768])
def test_qsa_uint16_roundtrip_critical_lengths(seq_len: int) -> None:
    # Validate critical sparse threshold boundary (2051 dense vs 2052 sparse)
    assert qsa_layer_uses_sparse_routing(seq_len) == (seq_len > QSA_SPARSE_THRESHOLD_TOKENS)

    # Test full prefix + tail slices around boundaries (and full 32768 with K=16 to keep CPU test <1s)
    k = 512 if seq_len <= 4097 else 16
    topg = _build_synthetic_causal_topg(seq_len, k=k)
    # Row 0, 1, 2 have cg == 0 -> all -1 padding (incomplete first group)
    assert bool((topg[:3] == -1).all().item())
    # Row 3 has cg == 1 -> group 0 only, rest -1
    assert int(topg[3, 0].item()) == 0
    assert bool((topg[3, 1:] == -1).all().item())

    packed = encode_qsa_topg_uint16(topg, t_total=seq_len)
    assert packed.dtype == torch.uint16
    assert int(packed[0, 0].to(torch.int32).item()) == QSA_UINT16_PAD

    restored = decode_qsa_topg_uint16(packed, t_total=seq_len, validate=True)
    assert restored.dtype == torch.int32
    assert torch.equal(restored, topg)


@pytest.mark.cpu
def test_qsa_route_rejects_duplicates_future_ids_and_overflow() -> None:
    t_total = 4097
    topg = _build_synthetic_causal_topg(t_total, k=8, q_offset=100, n_q=16)
    packed = encode_qsa_topg_uint16(topg, t_total=t_total, q_offset=100)
    assert torch.equal(decode_qsa_topg_uint16(packed, t_total=t_total, q_offset=100), topg)

    # Duplicate nonnegative group ID in a row
    dup = topg.clone()
    dup[5, 1] = dup[5, 0]
    with pytest.raises(ValueError, match="Duplicate nonnegative group ID"):
        encode_qsa_topg_uint16(dup, t_total=t_total, q_offset=100)

    # Future non-causal group ID (equal to cg for q_global=100 -> cg=25)
    fut = topg.clone()
    fut[0, 0] = 25
    with pytest.raises(ValueError, match="Out-of-range or non-causal"):
        encode_qsa_topg_uint16(fut, t_total=t_total, q_offset=100)

    # Overflow past uint16 sentinel (t_total // 4 >= 65535 -> t_total >= 262140)
    small_tail = torch.full((4, 4), -1, dtype=torch.int32)
    with pytest.raises(OverflowError, match="uint16 padding sentinel"):
        encode_qsa_topg_uint16(small_tail, t_total=262140, q_offset=0)


@pytest.mark.cpu
def test_moe_uint8_roundtrip_and_rejections() -> None:
    gen = torch.Generator().manual_seed(7)
    routes = torch.stack([torch.randperm(256, generator=gen)[:8] for _ in range(64)], dim=0)
    packed = encode_moe_routes_uint8(routes)
    assert packed.dtype == torch.uint8
    restored = decode_moe_routes_uint8(packed)
    assert restored.dtype == torch.int64
    assert torch.equal(restored, routes)

    # Reject duplicate expert in same token
    dup = routes.clone()
    dup[3, 2] = dup[3, 0]
    with pytest.raises(ValueError, match="Duplicate MoE expert ID"):
        encode_moe_routes_uint8(dup)

    # Reject out-of-range expert ID 256
    oob = routes.clone()
    oob[1, 0] = 256
    with pytest.raises(ValueError, match="out of range"):
        encode_moe_routes_uint8(oob)


@pytest.mark.cpu
def test_boundary_h15_provenance_and_layout_conversions() -> None:
    prov = BoundaryProvenance(
        model_revision="c93e56b8",
        adapter_hash="base",
        source_engine="vllm",
    )
    h_four = torch.randn((17, 4, 2048), dtype=torch.bfloat16)
    b = BoundaryState(tensor=h_four, provenance=prov)
    assert b.seq_len == 17
    h_eng = b.as_engine_layout()
    assert h_eng.shape == (1, 17, 8192)
    assert torch.equal(BoundaryState(tensor=h_eng, provenance=prov).as_four_stream(), h_four)
    validate_boundary_h15(b, expected_seq_lens=(17, 18))

    # Reject naive L15 output capture (vLLM delays pending residual addition into L16 combine_and_mix)
    with pytest.raises(ValueError, match="Unsafe boundary capture_point"):
        BoundaryProvenance(
            model_revision="c93e56b8",
            adapter_hash="base",
            source_engine="vllm",
            capture_point="l15_raw_output",
        ).validate()

    with pytest.raises(ValueError, match="materialized_post_pending_residual=True"):
        BoundaryProvenance(
            model_revision="c93e56b8",
            adapter_hash="base",
            source_engine="vllm",
            materialized_post_pending_residual=False,
        ).validate()

    # Reject NaN in h15
    bad_h = h_four.clone()
    bad_h[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        BoundaryState(tensor=bad_h, provenance=prov)


@pytest.mark.cpu
def test_replay_config_factorial_grid_has_16_unique_conditions() -> None:
    grid = ReplayConfig.factorial_grid()
    assert len(grid) == 16
    labels = [cfg.label() for cfg in grid]
    assert len(set(labels)) == 16
    assert labels[0] == "G0_Q0_M0_H0"
    assert labels[-1] == "G1_Q1_M1_H1"
