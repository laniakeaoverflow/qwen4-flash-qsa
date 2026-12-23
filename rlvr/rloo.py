"""Exact RLOO mathematical reference and `engine.loss.chunked_cross_entropy_and_dh` adapter.

Verifies the exact bridge between synchronous leave-one-out outcome-reward RL (RLOO) and
`qwen4-flash-qsa`'s memory-efficient chunked cross-entropy backward:
  - Given `K >= 2` independent rollouts per prompt with rewards `r_1..r_K`:
        A_i = r_i - (1 / (K - 1)) * sum_{j != i} r_j.
  - Sequence-level policy-gradient objective over a batch of `B` trajectories:
        L = -(1 / B) * sum_i A_i * sum_{t in resp_i} log pi_theta(a_{i,t} | s_{i,t}).
  - Since `chunked_cross_entropy_and_dh(..., loss_scale=s)` backpropagates
        s * (1 / n_sup_i) * sum_{t in resp_i} (-log pi_theta(a_{i,t} | s_{i,t})),
    setting `loss_scale = A_i * n_sup_i / B` reproduces the exact signed gradient (including
    negative advantages, variable response lengths, prompt masking, and microbatch accumulation).
  - Also provides a detached per-token Truncated Importance Sampling (TIS) reference for Arm B.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RLOOGroupStats:
    n_prompts: int
    group_size: int
    all_pass_groups: int
    all_fail_groups: int
    mixed_groups: int
    mixed_group_fraction: float
    zero_advantage_fraction: float
    mean_reward: float
    advantage_std: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_rloo_advantages(
    rewards: torch.Tensor,
    *,
    group_size: int,
) -> tuple[torch.Tensor, RLOOGroupStats]:
    """Compute exact detached RLOO leave-one-out advantages for grouped rollouts.

    `rewards` may have shape `[P, K]` or flat `[P * K]` (ordered contiguously by prompt group).
    Returns `(advantages_1d_fp32, stats)` with no reward std-dev normalization.
    """
    if group_size < 2:
        raise ValueError(f"RLOO requires group_size >= 2, got {group_size}")
    r = rewards.detach().to(torch.float32)
    if r.ndim == 2:
        if int(r.shape[1]) != group_size:
            raise ValueError(f"Expected rewards shape [P, {group_size}], got {tuple(r.shape)}")
        grouped = r
    elif r.ndim == 1:
        if int(r.shape[0]) == 0 or int(r.shape[0]) % group_size != 0:
            raise ValueError(
                f"1D rewards length {int(r.shape[0])} must be a positive multiple of group_size={group_size}"
            )
        grouped = r.view(-1, group_size)
    else:
        raise ValueError(f"Expected 1D or 2D rewards tensor, got {r.ndim}D")

    if not bool(torch.isfinite(grouped).all().item()):
        raise ValueError("rewards contains NaN or Inf values")

    n_prompts = int(grouped.shape[0])
    group_sums = grouped.sum(dim=1, keepdim=True)
    loo_baselines = (group_sums - grouped) / float(group_size - 1)
    advantages = (grouped - loo_baselines).detach()

    g_min = grouped.min(dim=1).values
    g_max = grouped.max(dim=1).values
    uniform = g_min == g_max
    all_pass = int((uniform & (g_max > 0.0)).sum().item())
    all_fail = int((uniform & (g_max <= 0.0)).sum().item())
    mixed = n_prompts - int(uniform.sum().item())

    flat_adv = advantages.reshape(-1)
    zero_adv_frac = float((flat_adv == 0.0).to(torch.float64).mean().item())
    adv_std = float(flat_adv.to(torch.float64).std(unbiased=False).item())

    stats = RLOOGroupStats(
        n_prompts=n_prompts,
        group_size=group_size,
        all_pass_groups=all_pass,
        all_fail_groups=all_fail,
        mixed_groups=mixed,
        mixed_group_fraction=mixed / float(n_prompts),
        zero_advantage_fraction=zero_adv_frac,
        mean_reward=float(grouped.to(torch.float64).mean().item()),
        advantage_std=adv_std,
    )
    return flat_adv, stats


def rloo_loss_scale_for_chunked_ce(
    advantage: float,
    n_response_tokens: int,
    batch_size: int,
    *,
    length_norm: Literal["sequence_sum", "token_mean"] = "sequence_sum",
) -> float:
    """Convert per-trajectory RLOO advantage into `loss_scale` for `chunked_cross_entropy_and_dh`.

    Modes:
      - `"sequence_sum"` (default): exact sequence-level policy gradient
            `- (1 / B) * A_i * sum_{t in resp_i} log pi_theta(a_{i,t} | s_{i,t})`.
        Since `chunked_cross_entropy_and_dh` divides internally by `n_sup = n_response_tokens`,
        this returns `advantage * n_response_tokens / batch_size`.
      - `"token_mean"`: length-normalized trajectory policy gradient
            `- (1 / B) * (A_i / n_response_tokens) * sum_{t in resp_i} log pi_theta(a_{i,t} | s_{i,t})`.
        Returns `advantage / batch_size` (or `0.0` when `n_response_tokens == 0`).
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if n_response_tokens < 0:
        raise ValueError(f"n_response_tokens must be >= 0, got {n_response_tokens}")
    if not torch.isfinite(torch.tensor(float(advantage))).item():
        raise ValueError(f"advantage must be finite, got {advantage!r}")
    if n_response_tokens == 0 or advantage == 0.0:
        return 0.0
    if length_norm == "sequence_sum":
        return float(advantage) * float(n_response_tokens) / float(batch_size)
    if length_norm == "token_mean":
        return float(advantage) / float(batch_size)
    raise ValueError(f"Unknown length_norm: {length_norm!r}")


def _validate_pg_reference_inputs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
) -> tuple[int, int]:
    if logits.ndim != 3:
        raise ValueError(f"Expected logits [B, T, V], got {tuple(logits.shape)}")
    B, T, _ = logits.shape
    if T < 2:
        raise ValueError(f"Sequence length T must be >= 2, got {T}")
    if token_ids.shape != (B, T) or token_ids.dtype != torch.int64:
        raise ValueError(f"Expected token_ids [{B}, {T}] int64, got {tuple(token_ids.shape)} {token_ids.dtype}")
    if response_mask.shape != (B, T) or response_mask.dtype != torch.bool:
        raise ValueError(
            f"Expected response_mask [{B}, {T}] bool, got {tuple(response_mask.shape)} {response_mask.dtype}"
        )
    if bool(response_mask[:, 0].any().item()):
        raise ValueError("response_mask[:, 0] must be False (token 0 has no causal prefix)")
    if advantages.shape != (B,):
        raise ValueError(f"Expected advantages [{B}], got {tuple(advantages.shape)}")
    return B, T


def rloo_policy_gradient_reference(
    logits: torch.Tensor,          # [B, T, V]
    token_ids: torch.Tensor,       # [B, T] int64
    response_mask: torch.Tensor,   # [B, T] bool (True only on generated response tokens; col 0 False)
    advantages: torch.Tensor,      # [B] float (detached)
    *,
    length_norm: Literal["sequence_sum", "token_mean"] = "sequence_sum",
) -> torch.Tensor:
    """Independent pure-PyTorch autograd reference for masked RLOO policy gradient objective."""
    B, _ = _validate_pg_reference_inputs(logits, token_ids, response_mask, advantages)
    shift_logits = logits[:, :-1, :].float()
    shift_targets = token_ids[:, 1:]
    shift_mask = response_mask[:, 1:]

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)  # [B, T-1]
    masked_lp = token_lp * shift_mask.to(token_lp.dtype)

    adv = advantages.detach().to(token_lp.dtype)
    seq_lp_sum = masked_lp.sum(dim=1)  # [B]

    if length_norm == "sequence_sum":
        per_seq = -adv * seq_lp_sum
    elif length_norm == "token_mean":
        counts = shift_mask.sum(dim=1).to(token_lp.dtype).clamp(min=1.0)
        per_seq = -adv * (seq_lp_sum / counts)
    else:
        raise ValueError(f"Unknown length_norm: {length_norm!r}")

    return per_seq.sum() / float(B)


def tis_policy_gradient_reference(
    logits: torch.Tensor,             # [B, T, V]
    token_ids: torch.Tensor,          # [B, T] int64
    response_mask: torch.Tensor,      # [B, T] bool
    advantages: torch.Tensor,         # [B] float (detached)
    behavior_logprobs: torch.Tensor,  # [B, T] float32 (log mu for token_ids[b, t])
    *,
    tis_cap: float = 2.0,
    length_norm: Literal["sequence_sum", "token_mean"] = "sequence_sum",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Independent autograd reference for token-level Truncated Importance Sampling (TIS) RLOO.

    Uses stop-gradient importance weights `w_t = min(exp(sg(log pi_theta(a_t|s_t)) - log mu(a_t|s_t)), tis_cap)`
    so `grad L = -(1/B) sum_i A_i sum_t w_{i,t} grad log pi_theta(a_{i,t}|s_{i,t})`.
    """
    B, T = _validate_pg_reference_inputs(logits, token_ids, response_mask, advantages)
    if behavior_logprobs.shape != (B, T):
        raise ValueError(f"Expected behavior_logprobs [{B}, {T}], got {tuple(behavior_logprobs.shape)}")
    if tis_cap <= 0.0:
        raise ValueError(f"tis_cap must be > 0, got {tis_cap}")

    shift_logits = logits[:, :-1, :].float()
    shift_targets = token_ids[:, 1:]
    shift_mask = response_mask[:, 1:]
    shift_mu = behavior_logprobs[:, 1:].detach().to(torch.float32)

    if bool(shift_mask.any().item()) and not bool(torch.isfinite(shift_mu[shift_mask]).all().item()):
        raise ValueError("behavior_logprobs must be finite on all active response tokens")

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)

    with torch.no_grad():
        log_ratio = torch.where(shift_mask, token_lp.detach() - shift_mu, torch.zeros_like(token_lp))
        raw_ratio = torch.exp(torch.clamp(log_ratio, min=-80.0, max=80.0))
        weights = torch.clamp(raw_ratio, max=float(tis_cap)) * shift_mask.to(token_lp.dtype)
        active_raw = raw_ratio[shift_mask]
        if active_raw.numel() > 0:
            clipped_frac = float((active_raw > tis_cap).to(torch.float64).mean().item())
            mean_ratio = float(active_raw.to(torch.float64).mean().item())
        else:
            clipped_frac = 0.0
            mean_ratio = 1.0

    weighted_lp = token_lp * weights
    adv = advantages.detach().to(token_lp.dtype)
    seq_sum = weighted_lp.sum(dim=1)

    if length_norm == "sequence_sum":
        per_seq = -adv * seq_sum
    elif length_norm == "token_mean":
        counts = shift_mask.sum(dim=1).to(token_lp.dtype).clamp(min=1.0)
        per_seq = -adv * (seq_sum / counts)
    else:
        raise ValueError(f"Unknown length_norm: {length_norm!r}")

    loss = per_seq.sum() / float(B)
    return loss, {"tis_clipped_fraction": clipped_frac, "mean_raw_ratio": mean_ratio}
