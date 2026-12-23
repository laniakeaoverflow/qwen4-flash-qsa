"""Pure-CPU tests for QSA/MoE routing metrics, logprob discrepancies, and E_update fidelity."""
from __future__ import annotations

import math

import pytest
import torch

from forensics.metrics import (
    compute_logprob_discrepancy,
    compute_moe_routing_metrics,
    compute_policy_update_fidelity,
    compute_qsa_routing_metrics,
    compute_vector_discrepancy,
)


@pytest.mark.cpu
def test_qsa_routing_metrics_identical_permuted_and_substituted() -> None:
    ref = torch.tensor(
        [
            [0, 1, 2, 3],
            [4, 5, -1, -1],
            [-1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    # Row 0 & 1 permuted in order, identical valid sets; row 2 all padding
    perm = torch.tensor(
        [
            [3, 2, 1, 0],
            [5, 4, -1, -1],
            [-1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    mass = torch.tensor(
        [
            [0.50, 0.30, 0.15, 0.05],
            [0.70, 0.30, 0.00, 0.00],
            [0.00, 0.00, 0.00, 0.00],
        ],
        dtype=torch.float32,
    )

    m_same = compute_qsa_routing_metrics(ref, ref, attn_group_mass_ref=mass)
    assert m_same.set_jaccard_mean == pytest.approx(1.0)
    assert m_same.exact_set_match_rate == pytest.approx(1.0)
    assert m_same.exact_ordered_match_rate == pytest.approx(1.0)
    assert m_same.symmetric_diff_max == 0
    assert m_same.changed_attention_mass_max == pytest.approx(0.0)

    m_perm = compute_qsa_routing_metrics(ref, perm, attn_group_mass_ref=mass)
    assert m_perm.set_jaccard_mean == pytest.approx(1.0)
    assert m_perm.exact_set_match_rate == pytest.approx(1.0)
    # Only row 2 (empty valid list) matches in exact order
    assert m_perm.exact_ordered_match_rate == pytest.approx(1.0 / 3.0)
    assert m_perm.changed_attention_mass_mean == pytest.approx(0.0)

    # Controlled substitution: drop group 3 (mass 0.05) on row 0, drop group 4 (mass 0.70) on row 1
    sub = torch.tensor(
        [
            [0, 1, 2, 9],
            [8, 5, -1, -1],
            [-1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    scores = torch.tensor(
        [
            [5.0, 4.0, 3.0, 1.0, 0.2, 0.0],  # K=4: 4th=1.0, 5th=0.2 -> margin 0.8
            [2.0, 1.0, 0.0, 0.0, 0.0, float("-inf")],  # K=4: 4th=0.0, 5th=0.0 -> zero-score tie!
            [float("-inf")] * 6,
        ],
        dtype=torch.float32,
    )
    m_sub = compute_qsa_routing_metrics(ref, sub, attn_group_mass_ref=mass, indexer_scores_ref=scores, k_budget=4)
    # Row 0 Jaccard = 3/5 = 0.6; Row 1 Jaccard = 1/3; Row 2 = 1.0
    assert m_sub.set_jaccard_mean == pytest.approx((0.6 + 1.0 / 3.0 + 1.0) / 3.0)
    assert m_sub.symmetric_diff_max == 2
    assert m_sub.changed_attention_mass_mean == pytest.approx((0.05 + 0.70 + 0.0) / 3.0)
    assert m_sub.changed_attention_mass_max == pytest.approx(0.70)
    assert m_sub.margin_top_k_vs_next_min == pytest.approx(0.0)
    assert m_sub.zero_score_tie_rate == pytest.approx(0.5)


@pytest.mark.cpu
def test_moe_routing_metrics_permuted_and_changed_gate_mass() -> None:
    ref = torch.tensor([[1, 2, 3, 4], [10, 20, 30, 40]], dtype=torch.int64)
    perm = torch.tensor([[4, 3, 2, 1], [40, 30, 20, 10]], dtype=torch.int64)
    sub = torch.tensor([[1, 2, 3, 99], [10, 20, 77, 88]], dtype=torch.int64)
    gate_w = torch.tensor([[0.50, 0.25, 0.20, 0.05], [0.40, 0.30, 0.20, 0.10]], dtype=torch.float32)

    m_perm = compute_moe_routing_metrics(ref, perm, gate_weights_ref=gate_w)
    assert m_perm.topk_overlap_rate == pytest.approx(1.0)
    assert m_perm.exact_set_match_rate == pytest.approx(1.0)
    assert m_perm.exact_ordered_match_rate == pytest.approx(0.0)
    assert m_perm.changed_gate_mass_max == pytest.approx(0.0)

    m_sub = compute_moe_routing_metrics(ref, sub, gate_weights_ref=gate_w)
    # Row 0: 3/4 overlap (dropped 0.05); Row 1: 2/4 overlap (dropped 0.30)
    assert m_sub.topk_overlap_rate == pytest.approx((0.75 + 0.50) / 2.0)
    assert m_sub.changed_expert_count_mean == pytest.approx(1.5)
    assert m_sub.changed_gate_mass_mean == pytest.approx((0.05 + 0.30) / 2.0)
    assert m_sub.changed_gate_mass_max == pytest.approx(0.30)


@pytest.mark.cpu
def test_logprob_discrepancy_and_kl_ess() -> None:
    lp_serve = torch.tensor([-1.0, -2.0, -3.0, -4.0], dtype=torch.float32)
    m_exact = compute_logprob_discrepancy(lp_serve, lp_serve)
    assert m_exact.fp32_bit_mismatch_rate == pytest.approx(0.0)
    assert m_exact.max_abs_delta == pytest.approx(0.0)
    assert m_exact.ess_fraction == pytest.approx(1.0)
    assert m_exact.sampled_kl_k3 == pytest.approx(0.0)

    # Shift one token above tis_cap=2.0 (ln(2) ~ 0.6931 -> delta=1.0 gives ratio e^1 ~ 2.718)
    lp_train = lp_serve + torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    m_shift = compute_logprob_discrepancy(lp_train, lp_serve, tis_cap=2.0)
    assert m_shift.fp32_bit_mismatch_rate == pytest.approx(0.25)
    assert m_shift.tis_clipped_fraction == pytest.approx(0.25)
    assert m_shift.sampled_kl_k3 == pytest.approx((math.exp(1.0) - 2.0) / 4.0, rel=1e-6)
    assert 0.0 < m_shift.ess_fraction < 1.0


@pytest.mark.cpu
def test_policy_update_fidelity_constant_offset_cancels_and_near_zero_suppressed() -> None:
    tb = torch.tensor([-2.0, -1.5, -3.0, -0.5], dtype=torch.float32)
    ta = torch.tensor([-1.8, -1.7, -2.6, -0.6], dtype=torch.float32)  # u_train = [+0.2, -0.2, +0.4, -0.1]

    # Constant engine offset of +0.75 across both theta and theta+ produces large static |Delta_t|
    # yet ZERO policy-update distortion (E_update == 0.0)!
    offset = torch.tensor([0.75, -0.40, 0.25, -0.90], dtype=torch.float32)
    sb = tb + offset
    sa = ta + offset
    fid_const = compute_policy_update_fidelity(tb, ta, sb, sa)
    assert fid_const.static_delta_before_mean_abs > 0.5
    assert fid_const.static_delta_after_mean_abs > 0.5
    assert fid_const.e_update == pytest.approx(0.0, abs=1e-6)
    assert fid_const.cosine_similarity == pytest.approx(1.0, abs=1e-6)
    assert fid_const.sign_agreement_rate == pytest.approx(1.0)
    assert fid_const.ratio_reliable is True

    # Half-erased update (e.g. BF16 rounding swallows 50% of u_train): E_update == 0.5
    sa_half = sb + 0.5 * (ta - tb)
    fid_half = compute_policy_update_fidelity(tb, ta, sb, sa_half)
    assert fid_half.e_update == pytest.approx(0.5, rel=1e-5)
    assert fid_half.cosine_similarity == pytest.approx(1.0, abs=1e-6)

    # Near-zero intended update must flag ratio_reliable=False
    ta_tiny = tb + 1e-8
    sa_tiny = sb + 2e-8
    fid_tiny = compute_policy_update_fidelity(tb, ta_tiny, sb, sa_tiny, min_update_norm_for_ratio=1e-5)
    assert fid_tiny.ratio_reliable is False

    # Vector discrepancy sanity check
    v = compute_vector_discrepancy(torch.tensor([3.0, 4.0]), torch.tensor([3.0, -4.0]))
    assert v.ref_norm == pytest.approx(5.0)
    assert v.sign_agreement_rate == pytest.approx(0.5)
    assert v.cosine_similarity == pytest.approx((9.0 - 16.0) / 25.0)
