"""Deterministic 8-gate Stage-0 acceptance evaluator and budget affordability calculator.

Implements the exact Stage-0 funding gate criteria (Astra §12 & §13) so the decision to unlock
the $200 / $500 investigation tiers is auditable, quantitative, and immune to wishful thinking.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Stage0Telemetry:
    """Measured H200 Stage-0 pilot telemetry inputs for automated Go/Hold evaluation."""

    vllm_bf16_4k_ok: bool
    vllm_bf16_16k_ok: bool
    dynamic_lora_verified: bool
    merged_bf16_verified: bool
    token_alignment_ok: bool
    qsa_route_contract_ok: bool
    h15_boundary_cosine: float | None
    h15_recompute_fallback_verified: bool
    same_engine_repeat_max_abs_delta: float
    cross_engine_mean_abs_delta: float
    cross_engine_max_abs_delta: float
    qsa_changed_attn_mass_mean: float
    moe_flip_rate: float
    e_update_observed: float | None
    cycle_wall_s: float
    h200_hourly_usd: float = 3.55
    pilot_spent_usd: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    observed: str
    threshold: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Stage0GateReport:
    decision: str  # "GO_STAGE1_200" | "HOLD_OR_STOP"
    passed_count: int
    total_gates: int
    checks: tuple[GateCheck, ...]
    affordable_steps_200_1gpu: int
    affordable_steps_500_1gpu: int
    affordable_steps_500_2gpu: int
    cost_per_100_steps_1gpu_usd: float
    cost_per_100_steps_2gpu_usd: float
    telemetry: Stage0Telemetry

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "passed_count": self.passed_count,
            "total_gates": self.total_gates,
            "checks": [c.to_dict() for c in self.checks],
            "affordable_steps_200_1gpu": self.affordable_steps_200_1gpu,
            "affordable_steps_500_1gpu": self.affordable_steps_500_1gpu,
            "affordable_steps_500_2gpu": self.affordable_steps_500_2gpu,
            "cost_per_100_steps_1gpu_usd": round(self.cost_per_100_steps_1gpu_usd, 2),
            "cost_per_100_steps_2gpu_usd": round(self.cost_per_100_steps_2gpu_usd, 2),
            "telemetry": self.telemetry.to_dict(),
        }


def compute_affordable_steps(
    *,
    rl_budget_usd: float,
    cycle_wall_s: float,
    hourly_rate_usd: float,
    num_gpus: int = 1,
) -> int:
    """Compute exact affordable RL optimizer steps for a given RL compute allocation."""
    if rl_budget_usd <= 0.0 or cycle_wall_s <= 0.0 or hourly_rate_usd <= 0.0 or num_gpus < 1:
        return 0
    total_usd_per_sec = (hourly_rate_usd * float(num_gpus)) / 3600.0
    return int(math.floor(rl_budget_usd / (cycle_wall_s * total_usd_per_sec)))


def evaluate_stage0_gates(
    telemetry: Stage0Telemetry,
    *,
    min_h15_cosine: float = 0.999,
    min_floor_multiplier: float = 2.0,
    min_abs_delta_floor: float = 1e-4,
    min_qsa_mass_or_moe_flip: tuple[float, float] = (1e-3, 1e-3),
    min_e_update: float = 0.02,
    max_feasible_cycle_s: float = 480.0,
) -> Stage0GateReport:
    """Evaluate all 8 hard Stage-0 acceptance criteria and return a Go/Hold verdict."""
    # Budget allocations for RL experiments matching Astra §14 ($55 in $200 tier; $190 in $500 tier)
    steps_200_1gpu = compute_affordable_steps(
        rl_budget_usd=55.0,
        cycle_wall_s=telemetry.cycle_wall_s,
        hourly_rate_usd=telemetry.h200_hourly_usd,
        num_gpus=1,
    )
    steps_500_1gpu = compute_affordable_steps(
        rl_budget_usd=190.0,
        cycle_wall_s=telemetry.cycle_wall_s,
        hourly_rate_usd=telemetry.h200_hourly_usd,
        num_gpus=1,
    )
    steps_500_2gpu = compute_affordable_steps(
        rl_budget_usd=190.0,
        cycle_wall_s=telemetry.cycle_wall_s,
        hourly_rate_usd=telemetry.h200_hourly_usd,
        num_gpus=2,
    )
    cost_100_1gpu = (100.0 * telemetry.cycle_wall_s / 3600.0) * telemetry.h200_hourly_usd
    cost_100_2gpu = cost_100_1gpu * 2.0

    # Gate 1: Real Qwen4 BF16 serving on 1x H200 at 4K and 16K
    g1 = GateCheck(
        name="vllm_bf16_serving_ok",
        passed=bool(telemetry.vllm_bf16_4k_ok and telemetry.vllm_bf16_16k_ok),
        observed=f"4K={telemetry.vllm_bf16_4k_ok}, 16K={telemetry.vllm_bf16_16k_ok}",
        threshold="4K=True and 16K=True",
        rationale="TP1 BF16 vLLM with CPU PLE must generate cleanly at both 4K and 16K.",
    )

    # Gate 2: At least one verified adapter-publication method
    g2 = GateCheck(
        name="adapter_publication_ok",
        passed=bool(telemetry.dynamic_lora_verified or telemetry.merged_bf16_verified),
        observed=(
            f"dynamic={telemetry.dynamic_lora_verified}, "
            f"merged_bf16={telemetry.merged_bf16_verified}"
        ),
        threshold="dynamic=True or merged_bf16=True",
        rationale="At least one module-verified adapter publication path must work in vLLM.",
    )

    # Gate 3: Identical token alignment across engines
    g3 = GateCheck(
        name="token_alignment_ok",
        passed=bool(telemetry.token_alignment_ok),
        observed=str(telemetry.token_alignment_ok),
        threshold="True",
        rationale="Zero tokenization, position, or next-token shift mismatch between vLLM and trainer.",
    )

    # Gate 4: QSA route IDs map causally to logical positions
    g4 = GateCheck(
        name="qsa_route_mapping_ok",
        passed=bool(telemetry.qsa_route_contract_ok),
        observed=str(telemetry.qsa_route_contract_ok),
        threshold="True",
        rationale="Captured QSA block IDs pass strict causal/uniqueness/bounds validation.",
    )

    # Gate 5: Captured h15 semantically valid OR verified recomputation fallback exists
    h15_ok = (
        telemetry.h15_boundary_cosine is not None
        and telemetry.h15_boundary_cosine >= min_h15_cosine
    )
    g5 = GateCheck(
        name="h15_boundary_valid_or_fallback",
        passed=bool(h15_ok or telemetry.h15_recompute_fallback_verified),
        observed=(
            f"h15_cos={telemetry.h15_boundary_cosine}, "
            f"fallback={telemetry.h15_recompute_fallback_verified}"
        ),
        threshold=f"h15_cos >= {min_h15_cosine} or fallback=True",
        rationale="Materialized L16-entry h15 must match independent reference (or fallback verified).",
    )

    # Gate 6: Cross-engine discrepancy exceeds same-engine repeatability floor
    floor_req = max(min_abs_delta_floor, telemetry.same_engine_repeat_max_abs_delta * min_floor_multiplier)
    g6 = GateCheck(
        name="discrepancy_above_floor",
        passed=bool(telemetry.cross_engine_max_abs_delta > floor_req),
        observed=(
            f"cross_max={telemetry.cross_engine_max_abs_delta:.6f}, "
            f"repeat_floor={telemetry.same_engine_repeat_max_abs_delta:.6f}"
        ),
        threshold=f"cross_max > max({min_abs_delta_floor:.1e}, {min_floor_multiplier}x repeat_floor)={floor_req:.6f}",
        rationale="Cross-engine mismatch must significantly exceed same-engine repeatability noise.",
    )

    # Gate 7: Measurable downstream routing or policy-update impact
    qsa_thresh, moe_thresh = min_qsa_mass_or_moe_flip
    e_up_hit = telemetry.e_update_observed is not None and telemetry.e_update_observed >= min_e_update
    impact_ok = (
        telemetry.qsa_changed_attn_mass_mean >= qsa_thresh
        or telemetry.moe_flip_rate >= moe_thresh
        or e_up_hit
    )
    g7 = GateCheck(
        name="downstream_impact_detected",
        passed=bool(impact_ok),
        observed=(
            f"qsa_mass={telemetry.qsa_changed_attn_mass_mean:.5f}, "
            f"moe_flip={telemetry.moe_flip_rate:.5f}, E_update={telemetry.e_update_observed}"
        ),
        threshold=(
            f"qsa_mass >= {qsa_thresh} or moe_flip >= {moe_thresh} or E_update >= {min_e_update}"
        ),
        rationale="Discrepancy must affect real routing mass or deployed policy-update fidelity.",
    )

    # Gate 8: Measured cycle time supports replicated RL within budget
    # Require >= 60 total 1-GPU steps in $200 tier OR cycle_wall_s <= max_feasible_cycle_s (~300+ steps in $500 tier)
    g8 = GateCheck(
        name="cycle_budget_feasible",
        passed=bool(telemetry.cycle_wall_s > 0.0 and telemetry.cycle_wall_s <= max_feasible_cycle_s),
        observed=(
            f"cycle={telemetry.cycle_wall_s:.1f}s "
            f"($500 RL budget => {steps_500_1gpu} 1-GPU steps / {steps_500_2gpu} 2-GPU steps)"
        ),
        threshold=f"cycle_wall_s <= {max_feasible_cycle_s:.1f}s",
        rationale="Rollout-to-gradient cycle must allow replicated paired RL runs inside $200/$500 tiers.",
    )

    checks = (g1, g2, g3, g4, g5, g6, g7, g8)
    passed_count = sum(1 for c in checks if c.passed)
    decision = "GO_STAGE1_200" if passed_count == len(checks) else "HOLD_OR_STOP"

    return Stage0GateReport(
        decision=decision,
        passed_count=passed_count,
        total_gates=len(checks),
        checks=checks,
        affordable_steps_200_1gpu=steps_200_1gpu,
        affordable_steps_500_1gpu=steps_500_1gpu,
        affordable_steps_500_2gpu=steps_500_2gpu,
        cost_per_100_steps_1gpu_usd=cost_100_1gpu,
        cost_per_100_steps_2gpu_usd=cost_100_2gpu,
        telemetry=telemetry,
    )


def format_stage0_report_md(report: Stage0GateReport) -> str:
    """Render a crisp Markdown decision report for Stage-0 review."""
    lines = [
        f"# Stage-0 H200 Pilot Gate Report — **{report.decision}**",
        "",
        f"- **Gates passed**: `{report.passed_count} / {report.total_gates}`",
        f"- **Measured rollout-to-gradient cycle**: `{report.telemetry.cycle_wall_s:.1f} s`",
        f"- **Estimated cost per 100 steps**: `${report.cost_per_100_steps_1gpu_usd:.2f}` (1×H200) / "
        f"`${report.cost_per_100_steps_2gpu_usd:.2f}` (2×H200)",
        f"- **Affordable RL steps**: `{report.affordable_steps_200_1gpu}` ($200 tier, 1×H200) · "
        f"`{report.affordable_steps_500_1gpu}` ($500 tier, 1×H200) · "
        f"`{report.affordable_steps_500_2gpu}` ($500 tier, 2×H200)",
        "",
        "| # | Gate | Status | Observed | Threshold |",
        "|---:|---|:---:|---|---|",
    ]
    for i, c in enumerate(report.checks, start=1):
        badge = "PASS" if c.passed else "FAIL"
        lines.append(f"| {i} | `{c.name}` | **{badge}** | {c.observed} | {c.threshold} |")
    if report.telemetry.notes:
        lines.extend(["", f"**Notes**: {report.telemetry.notes}"])
    return "\n".join(lines) + "\n"
