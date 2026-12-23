"""Numerical, routing-agreement, and policy-update fidelity (`E_update`) metrics for Qwen4 RL forensics.

Core metrics:
  1. `compute_qsa_routing_metrics`: order-independent set agreement, ordered match, symmetric diff,
     Top-K vs Top-(K+1) indexer margins, zero-score tie rates, and attention probability mass on
     disagreeing sparse groups.
  2. `compute_moe_routing_metrics`: Top-K expert overlap, ordered/set exact match, changed gate mass,
     and Top-K vs Top-(K+1) router logit margins.
  3. `compute_logprob_discrepancy`: signed/abs delta quantiles, FP32 bit-mismatch rate, importance
     ratios, truncated-IS clipping fraction, Kish ESS fraction, and K1/K3 sampled KL estimators.
  4. `compute_vector_discrepancy`: gradient / hidden-state cosine similarity, relative L2, sign match.
  5. `compute_policy_update_fidelity`: `E_update = ||u_serve - u_train||_2 / (||u_train||_2 + eps)`,
     quantifying whether the trainer's intended logprob update survives deployment into the serving
     engine (suppressing ratio claims when `||u_train||_2` is near zero, while showing invariance
     to constant logprob offsets).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class QSARoutingMetrics:
    n_queries: int
    set_jaccard_mean: float
    set_overlap_rate: float
    exact_set_match_rate: float
    exact_ordered_match_rate: float
    symmetric_diff_mean: float
    symmetric_diff_max: int
    changed_attention_mass_mean: float | None = None
    changed_attention_mass_p95: float | None = None
    changed_attention_mass_max: float | None = None
    margin_top_k_vs_next_median: float | None = None
    margin_top_k_vs_next_p10: float | None = None
    margin_top_k_vs_next_min: float | None = None
    zero_score_tie_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MoERoutingMetrics:
    n_tokens: int
    top_k: int
    topk_overlap_rate: float
    exact_set_match_rate: float
    exact_ordered_match_rate: float
    changed_expert_count_mean: float
    changed_gate_mass_mean: float | None = None
    changed_gate_mass_p95: float | None = None
    changed_gate_mass_max: float | None = None
    margin_top_k_vs_next_median: float | None = None
    margin_top_k_vs_next_p10: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LogprobDiscrepancyMetrics:
    n_tokens: int
    mean_signed_delta: float
    mean_abs_delta: float
    p95_abs_delta: float
    p99_abs_delta: float
    max_abs_delta: float
    fp32_bit_mismatch_rate: float
    ratio_mean: float
    ratio_min: float
    ratio_p05: float
    ratio_p95: float
    ratio_max: float
    tis_cap: float
    tis_clipped_fraction: float
    ess_fraction: float
    sampled_kl_k1: float
    sampled_kl_k3: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VectorDiscrepancyMetrics:
    n_elements: int
    ref_norm: float
    cand_norm: float
    abs_diff_l2: float
    rel_l2: float
    max_abs_diff: float
    cosine_similarity: float
    sign_agreement_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PolicyUpdateFidelityMetrics:
    n_tokens: int
    train_update_norm: float
    serve_update_norm: float
    abs_error_l2: float
    e_update: float
    ratio_reliable: bool
    min_update_norm_for_ratio: float
    cosine_similarity: float
    sign_agreement_rate: float
    static_delta_before_mean_abs: float
    static_delta_after_mean_abs: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _quantile_1d(x: torch.Tensor, q: float) -> float:
    return float(torch.quantile(x.to(torch.float64), q).item())


def compute_qsa_routing_metrics(
    routes_ref: torch.Tensor,
    routes_cand: torch.Tensor,
    *,
    attn_group_mass_ref: torch.Tensor | None = None,
    indexer_scores_ref: torch.Tensor | None = None,
    k_budget: int | None = None,
) -> QSARoutingMetrics:
    """Compare QSA Top-K selected group IDs (`[M, K]`, `-1` padding) between reference and candidate."""
    if routes_ref.ndim != 2 or routes_cand.ndim != 2:
        raise ValueError(
            f"Expected 2D route tensors [M, K], got {tuple(routes_ref.shape)} and {tuple(routes_cand.shape)}"
        )
    if routes_ref.shape != routes_cand.shape:
        raise ValueError(
            f"Route tensor shapes must match, got {tuple(routes_ref.shape)} vs {tuple(routes_cand.shape)}"
        )
    M, K = routes_ref.shape
    if M == 0:
        raise ValueError("Cannot compute QSA routing metrics on empty query tensor (M == 0)")

    ref_cpu = routes_ref.detach().cpu().to(torch.int64)
    cand_cpu = routes_cand.detach().cpu().to(torch.int64)

    if attn_group_mass_ref is not None:
        if attn_group_mass_ref.shape != (M, K):
            raise ValueError(
                f"Expected attn_group_mass_ref shape {(M, K)}, got {tuple(attn_group_mass_ref.shape)}"
            )
        mass_cpu = attn_group_mass_ref.detach().cpu().to(torch.float64)
    else:
        mass_cpu = None

    jaccards: list[float] = []
    overlaps: list[float] = []
    exact_sets = 0
    exact_ordered = 0
    sym_diffs: list[int] = []
    changed_masses: list[float] = []

    ref_list = ref_cpu.tolist()
    cand_list = cand_cpu.tolist()
    mass_list = mass_cpu.tolist() if mass_cpu is not None else None

    for i in range(M):
        r_valid = [g for g in ref_list[i] if g >= 0]
        c_valid = [g for g in cand_list[i] if g >= 0]
        r_set = set(r_valid)
        c_set = set(c_valid)

        inter = len(r_set & c_set)
        union = len(r_set | c_set)
        sdiff = len(r_set ^ c_set)

        jaccards.append(1.0 if union == 0 else inter / union)
        overlaps.append(1.0 if len(r_set) == 0 and len(c_set) == 0 else (inter / max(len(r_set), 1)))
        if r_set == c_set:
            exact_sets += 1
        if r_valid == c_valid:
            exact_ordered += 1
        sym_diffs.append(sdiff)

        if mass_list is not None:
            dropped_mass = 0.0
            for j, g in enumerate(ref_list[i]):
                if g >= 0 and g not in c_set:
                    dropped_mass += float(mass_list[i][j])
            changed_masses.append(dropped_mass)

    changed_mass_mean = changed_mass_p95 = changed_mass_max = None
    if changed_masses:
        cm = torch.tensor(changed_masses, dtype=torch.float64)
        changed_mass_mean = float(cm.mean().item())
        changed_mass_p95 = _quantile_1d(cm, 0.95)
        changed_mass_max = float(cm.max().item())

    margin_med = margin_p10 = margin_min = zero_tie_rate = None
    if indexer_scores_ref is not None:
        if indexer_scores_ref.ndim != 2 or indexer_scores_ref.shape[0] != M:
            raise ValueError(
                f"Expected indexer_scores_ref [M={M}, G], got {tuple(indexer_scores_ref.shape)}"
            )
        k_eff = K if k_budget is None else int(k_budget)
        G = int(indexer_scores_ref.shape[1])
        if G > k_eff:
            scores = indexer_scores_ref.detach().cpu().to(torch.float64)
            # Only queries with > k_eff finite candidate scores have a meaningful (K vs K+1) boundary.
            finite_counts = torch.isfinite(scores).sum(dim=1)
            active = finite_counts > k_eff
            if bool(active.any().item()):
                top_vals, _ = torch.topk(scores[active], k=k_eff + 1, dim=1)
                kth = top_vals[:, k_eff - 1]
                next_val = top_vals[:, k_eff]
                margins = kth - next_val
                margin_med = _quantile_1d(margins, 0.50)
                margin_p10 = _quantile_1d(margins, 0.10)
                margin_min = float(margins.min().item())
                zero_ties = (kth == 0.0) | (margins == 0.0)
                zero_tie_rate = float(zero_ties.to(torch.float64).mean().item())

    return QSARoutingMetrics(
        n_queries=M,
        set_jaccard_mean=sum(jaccards) / M,
        set_overlap_rate=sum(overlaps) / M,
        exact_set_match_rate=exact_sets / M,
        exact_ordered_match_rate=exact_ordered / M,
        symmetric_diff_mean=sum(sym_diffs) / M,
        symmetric_diff_max=max(sym_diffs),
        changed_attention_mass_mean=changed_mass_mean,
        changed_attention_mass_p95=changed_mass_p95,
        changed_attention_mass_max=changed_mass_max,
        margin_top_k_vs_next_median=margin_med,
        margin_top_k_vs_next_p10=margin_p10,
        margin_top_k_vs_next_min=margin_min,
        zero_score_tie_rate=zero_tie_rate,
    )


def compute_moe_routing_metrics(
    experts_ref: torch.Tensor,
    experts_cand: torch.Tensor,
    *,
    gate_weights_ref: torch.Tensor | None = None,
    router_logits_ref: torch.Tensor | None = None,
) -> MoERoutingMetrics:
    """Compare MoE Top-K expert routing (`[M, K]`) between reference and candidate."""
    if experts_ref.ndim != 2 or experts_cand.ndim != 2:
        raise ValueError(
            f"Expected 2D MoE expert tensors [M, K], got {tuple(experts_ref.shape)} and {tuple(experts_cand.shape)}"
        )
    if experts_ref.shape != experts_cand.shape:
        raise ValueError(
            f"MoE expert tensor shapes must match, got {tuple(experts_ref.shape)} vs {tuple(experts_cand.shape)}"
        )
    M, K = experts_ref.shape
    if M == 0 or K == 0:
        raise ValueError(f"MoE expert tensor must be non-empty, got {(M, K)}")

    ref_cpu = experts_ref.detach().cpu().to(torch.int64)
    cand_cpu = experts_cand.detach().cpu().to(torch.int64)

    # Vectorized membership: matches[m, k] is True iff ref[m, k] appears anywhere in cand[m, :].
    matches = (ref_cpu.unsqueeze(2) == cand_cpu.unsqueeze(1)).any(dim=2)  # [M, K]
    overlap_per_tok = matches.to(torch.float64).sum(dim=1) / float(K)
    exact_set = matches.all(dim=1).to(torch.float64)
    exact_ordered = (ref_cpu == cand_cpu).all(dim=1).to(torch.float64)
    changed_counts = (float(K) - matches.to(torch.float64).sum(dim=1))

    changed_gate_mean = changed_gate_p95 = changed_gate_max = None
    if gate_weights_ref is not None:
        if gate_weights_ref.shape != (M, K):
            raise ValueError(
                f"Expected gate_weights_ref shape {(M, K)}, got {tuple(gate_weights_ref.shape)}"
            )
        gw = gate_weights_ref.detach().cpu().to(torch.float64)
        dropped_mask = ~matches
        changed_gate = (gw * dropped_mask.to(torch.float64)).sum(dim=1)
        changed_gate_mean = float(changed_gate.mean().item())
        changed_gate_p95 = _quantile_1d(changed_gate, 0.95)
        changed_gate_max = float(changed_gate.max().item())

    margin_med = margin_p10 = None
    if router_logits_ref is not None:
        if router_logits_ref.ndim != 2 or router_logits_ref.shape[0] != M:
            raise ValueError(
                f"Expected router_logits_ref [M={M}, E], got {tuple(router_logits_ref.shape)}"
            )
        if router_logits_ref.shape[1] > K:
            top_vals, _ = torch.topk(router_logits_ref.detach().cpu().to(torch.float64), k=K + 1, dim=1)
            margins = top_vals[:, K - 1] - top_vals[:, K]
            margin_med = _quantile_1d(margins, 0.50)
            margin_p10 = _quantile_1d(margins, 0.10)

    return MoERoutingMetrics(
        n_tokens=M,
        top_k=K,
        topk_overlap_rate=float(overlap_per_tok.mean().item()),
        exact_set_match_rate=float(exact_set.mean().item()),
        exact_ordered_match_rate=float(exact_ordered.mean().item()),
        changed_expert_count_mean=float(changed_counts.mean().item()),
        changed_gate_mass_mean=changed_gate_mean,
        changed_gate_mass_p95=changed_gate_p95,
        changed_gate_mass_max=changed_gate_max,
        margin_top_k_vs_next_median=margin_med,
        margin_top_k_vs_next_p10=margin_p10,
    )


def compute_logprob_discrepancy(
    logp_train: torch.Tensor,
    logp_serve: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    tis_cap: float = 2.0,
) -> LogprobDiscrepancyMetrics:
    """Measure token-level logprob mismatch `Delta_t = logp_train - logp_serve` and IS/KL statistics."""
    if logp_train.shape != logp_serve.shape:
        raise ValueError(
            f"logp_train and logp_serve shapes must match, got {tuple(logp_train.shape)} vs {tuple(logp_serve.shape)}"
        )
    if tis_cap <= 1.0:
        raise ValueError(f"tis_cap must be > 1.0, got {tis_cap}")

    lt = logp_train.detach().cpu().reshape(-1)
    ls = logp_serve.detach().cpu().reshape(-1)
    if mask is not None:
        m = mask.detach().cpu().reshape(-1).to(torch.bool)
        if m.shape != lt.shape:
            raise ValueError(f"mask shape {tuple(mask.shape)} incompatible with logprobs {tuple(logp_train.shape)}")
        lt = lt[m]
        ls = ls[m]

    n = int(lt.numel())
    if n == 0:
        raise ValueError("No active tokens selected for logprob discrepancy computation")

    lt_f32 = lt.to(torch.float32).contiguous()
    ls_f32 = ls.to(torch.float32).contiguous()
    if not (bool(torch.isfinite(lt_f32).all().item()) and bool(torch.isfinite(ls_f32).all().item())):
        raise ValueError("logp_train and logp_serve must be finite on all active tokens")

    bit_mismatch = (lt_f32.view(torch.int32) != ls_f32.view(torch.int32)).to(torch.float64).mean().item()

    delta = lt_f32.to(torch.float64) - ls_f32.to(torch.float64)
    abs_delta = delta.abs()
    # Clamp exponent argument defensively only at extreme float64 overflow boundary (> 700).
    ratios = torch.exp(torch.clamp(delta, min=-700.0, max=700.0))
    clipped = (ratios > tis_cap) | (ratios < (1.0 / tis_cap))

    sum_r = ratios.sum()
    sum_r2 = (ratios * ratios).sum()
    ess_frac = float(((sum_r * sum_r) / (float(n) * sum_r2 + 1e-30)).item())

    # K1: E_mu[log(mu / pi)] = -E[Delta]; K3 (Schulman): E_mu[(pi/mu) - 1 - log(pi/mu)] >= 0
    kl_k1 = float((-delta).mean().item())
    kl_k3 = float((ratios - 1.0 - delta).mean().item())

    return LogprobDiscrepancyMetrics(
        n_tokens=n,
        mean_signed_delta=float(delta.mean().item()),
        mean_abs_delta=float(abs_delta.mean().item()),
        p95_abs_delta=_quantile_1d(abs_delta, 0.95),
        p99_abs_delta=_quantile_1d(abs_delta, 0.99),
        max_abs_delta=float(abs_delta.max().item()),
        fp32_bit_mismatch_rate=float(bit_mismatch),
        ratio_mean=float(ratios.mean().item()),
        ratio_min=float(ratios.min().item()),
        ratio_p05=_quantile_1d(ratios, 0.05),
        ratio_p95=_quantile_1d(ratios, 0.95),
        ratio_max=float(ratios.max().item()),
        tis_cap=float(tis_cap),
        tis_clipped_fraction=float(clipped.to(torch.float64).mean().item()),
        ess_fraction=ess_frac,
        sampled_kl_k1=kl_k1,
        sampled_kl_k3=kl_k3,
    )


def compute_vector_discrepancy(
    ref: torch.Tensor,
    cand: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> VectorDiscrepancyMetrics:
    """Compare two flat or matching-shape numeric tensors (e.g., gradients or hidden states)."""
    if ref.shape != cand.shape:
        raise ValueError(f"Tensor shapes must match, got {tuple(ref.shape)} vs {tuple(cand.shape)}")
    a = ref.detach().cpu().reshape(-1).to(torch.float64)
    b = cand.detach().cpu().reshape(-1).to(torch.float64)
    n = int(a.numel())
    if n == 0:
        raise ValueError("Cannot compare empty tensors")
    if not (bool(torch.isfinite(a).all().item()) and bool(torch.isfinite(b).all().item())):
        raise ValueError("Input tensors must be finite")

    diff = b - a
    a_norm = float(torch.linalg.vector_norm(a).item())
    b_norm = float(torch.linalg.vector_norm(b).item())
    diff_norm = float(torch.linalg.vector_norm(diff).item())
    rel_l2 = diff_norm / (a_norm + eps)
    max_abs = float(diff.abs().max().item())

    if a_norm == 0.0 and b_norm == 0.0:
        cos = 1.0
    elif a_norm == 0.0 or b_norm == 0.0:
        cos = 0.0
    else:
        cos = float((torch.dot(a, b) / (a_norm * b_norm)).clamp(-1.0, 1.0).item())

    nz = a.abs() > 1e-12
    if bool(nz.any().item()):
        sign_agree = float((torch.sign(a[nz]) == torch.sign(b[nz])).to(torch.float64).mean().item())
    else:
        sign_agree = 1.0 if b_norm <= 1e-12 else 0.0

    return VectorDiscrepancyMetrics(
        n_elements=n,
        ref_norm=a_norm,
        cand_norm=b_norm,
        abs_diff_l2=diff_norm,
        rel_l2=rel_l2,
        max_abs_diff=max_abs,
        cosine_similarity=cos,
        sign_agreement_rate=sign_agree,
    )


def compute_policy_update_fidelity(
    logp_train_before: torch.Tensor,
    logp_train_after: torch.Tensor,
    logp_serve_before: torch.Tensor,
    logp_serve_after: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    eps: float = 1e-8,
    min_update_norm_for_ratio: float = 1e-5,
) -> PolicyUpdateFidelityMetrics:
    """Measure agreement between intended trainer logprob update and deployed serving logprob update.

    Given identical fixed tokens/prefixes scored before (`theta`) and after (`theta+`) an optimizer
    update (with natural routing recomputed at `theta+` in the serving engine):
      u_train = logp_train_after - logp_train_before
      u_serve = logp_serve_after - logp_serve_before
      E_update = ||u_serve - u_train||_2 / (||u_train||_2 + eps)

    NOTE: `ratio_reliable` is set to `False` when `||u_train||_2 < min_update_norm_for_ratio` so
    callers suppress relative-ratio interpretations near zero intended updates.
    """
    shapes = {
        tuple(logp_train_before.shape),
        tuple(logp_train_after.shape),
        tuple(logp_serve_before.shape),
        tuple(logp_serve_after.shape),
    }
    if len(shapes) != 1:
        raise ValueError(f"All four logprob tensors must have identical shapes, got {shapes}")

    tb = logp_train_before.detach().cpu().reshape(-1).to(torch.float64)
    ta = logp_train_after.detach().cpu().reshape(-1).to(torch.float64)
    sb = logp_serve_before.detach().cpu().reshape(-1).to(torch.float64)
    sa = logp_serve_after.detach().cpu().reshape(-1).to(torch.float64)

    if mask is not None:
        m = mask.detach().cpu().reshape(-1).to(torch.bool)
        if m.shape != tb.shape:
            raise ValueError(f"mask shape {tuple(mask.shape)} incompatible with logprobs")
        tb, ta, sb, sa = tb[m], ta[m], sb[m], sa[m]

    n = int(tb.numel())
    if n == 0:
        raise ValueError("No active tokens selected for policy-update fidelity computation")
    for name, arr in (("train_before", tb), ("train_after", ta), ("serve_before", sb), ("serve_after", sa)):
        if not bool(torch.isfinite(arr).all().item()):
            raise ValueError(f"{name} contains NaN or Inf on active positions")

    u_train = ta - tb
    u_serve = sa - sb
    vec = compute_vector_discrepancy(u_train, u_serve, eps=eps)

    static_before = float((tb - sb).abs().mean().item())
    static_after = float((ta - sa).abs().mean().item())
    ratio_reliable = vec.ref_norm >= float(min_update_norm_for_ratio)

    return PolicyUpdateFidelityMetrics(
        n_tokens=n,
        train_update_norm=vec.ref_norm,
        serve_update_norm=vec.cand_norm,
        abs_error_l2=vec.abs_diff_l2,
        e_update=vec.rel_l2,
        ratio_reliable=ratio_reliable,
        min_update_norm_for_ratio=float(min_update_norm_for_ratio),
        cosine_similarity=vec.cosine_similarity,
        sign_agreement_rate=vec.sign_agreement_rate,
        static_delta_before_mean_abs=static_before,
        static_delta_after_mean_abs=static_after,
    )
