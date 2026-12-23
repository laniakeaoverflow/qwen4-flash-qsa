"""CLI driver for Stage-0 local fixture preparation, cross-engine trace comparison, and Gate reports.

Subcommands:
  - `prepare-fixtures`: Generate deterministic token boundary fixtures (`257, 2047, 2048, 2051,
    2052, 4097, 16384`), 5-level LoRA probe manifest, and 16-condition replay matrix JSON (`$0`).
  - `compare-traces`: Load two saved `CrossEngineTrajectory` directories (`ref` vs `cand`, plus
    optional `ref_after` and `cand_after` for `E_update`), verify strict alignment, compute
    logprob / QSA / MoE / `h15` / `E_update` metrics, and save a JSON + Markdown report.
  - `evaluate-gate`: Read a Stage-0 telemetry JSON file, evaluate all 8 hard acceptance gates,
    and write the `GO_STAGE1_200` / `HOLD_OR_STOP` report.
  - `pilot-plan`: Emit the exact 5-hour (`$17.75` cap) H200 Stage-0 execution commands & checklist.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .metrics import (
    compute_logprob_discrepancy,
    compute_moe_routing_metrics,
    compute_policy_update_fidelity,
    compute_qsa_routing_metrics,
    compute_vector_discrepancy,
)
from .replay import ReplayConfig, qsa_layer_uses_sparse_routing
from .stage0_gate import Stage0Telemetry, evaluate_stage0_gates, format_stage0_report_md
from .trajectory import CrossEngineTrajectory, assert_trajectories_aligned, load_trajectory
from .vllm_probe import build_vllm_stage0_command, get_five_level_lora_probe_specs

STAGE0_CRITICAL_LENGTHS: tuple[int, ...] = (257, 2047, 2048, 2051, 2052, 4097, 16384)


def prepare_stage0_fixtures(
    out_dir: str | Path,
    *,
    lengths: tuple[int, ...] = STAGE0_CRITICAL_LENGTHS,
    vocab_size: int = 151936,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Create deterministic local Stage-0 boundary token fixtures and experiment matrices (`$0`)."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Single master token stream so shorter fixtures are exact prefixes of longer ones!
    max_len = max(int(L) for L in lengths)
    master_tokens = torch.randint(100, vocab_size - 100, (max_len,), dtype=torch.int64, generator=gen)

    fixtures_meta: dict[str, Any] = {}
    for L in lengths:
        tok_slice = master_tokens[:L].clone()
        fpath = dest / f"fixture_tokens_T{L}.pt"
        torch.save({"token_ids": tok_slice, "length": int(L), "seed": seed}, fpath)
        fixtures_meta[str(L)] = {
            "path": fpath.name,
            "length": int(L),
            "uses_sparse_qsa": qsa_layer_uses_sparse_routing(L),
            "complete_qsa_groups": L // 4,
            "causal_tail_tokens": L % 4,
        }

    plan = {
        "seed": seed,
        "fixtures": fixtures_meta,
        "lora_probe_matrix": [s.to_dict() for s in get_five_level_lora_probe_specs()],
        "factorial_replay_grid": [
            {"label": cfg.label(), **cfg.to_dict()} for cfg in ReplayConfig.factorial_grid()
        ],
        "vllm_stage0_command": build_vllm_stage0_command(),
    }
    plan_path = dest / "stage0_fixtures_manifest.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def compare_saved_trajectories(
    serve_before: CrossEngineTrajectory,
    train_before: CrossEngineTrajectory,
    *,
    serve_after: CrossEngineTrajectory | None = None,
    train_after: CrossEngineTrajectory | None = None,
    tis_cap: float = 2.0,
) -> dict[str, Any]:
    """Run complete cross-engine comparison on aligned serving and trainer trajectories."""
    assert_trajectories_aligned(serve_before, train_before, require_same_weights=True)

    lp_before = compute_logprob_discrepancy(
        train_before.behavior_logprobs,
        serve_before.behavior_logprobs,
        mask=serve_before.response_mask,
        tis_cap=tis_cap,
    )

    qsa_by_layer: dict[str, Any] = {}
    if serve_before.qsa_routes and train_before.qsa_routes:
        shared_qsa = sorted(set(serve_before.qsa_routes) & set(train_before.qsa_routes))
        for li in shared_qsa:
            r_s = serve_before.qsa_routes[li]
            r_t = train_before.qsa_routes[li]
            m_len = min(int(r_s.shape[0]), int(r_t.shape[0]))
            qsa_by_layer[f"L{li}"] = compute_qsa_routing_metrics(r_s[:m_len], r_t[:m_len]).to_dict()

    moe_by_layer: dict[str, Any] = {}
    if serve_before.moe_routes and train_before.moe_routes:
        shared_moe = sorted(set(serve_before.moe_routes) & set(train_before.moe_routes))
        for li in shared_moe:
            e_s = serve_before.moe_routes[li]
            e_t = train_before.moe_routes[li]
            m_len = min(int(e_s.shape[0]), int(e_t.shape[0]))
            moe_by_layer[f"L{li}"] = compute_moe_routing_metrics(e_s[:m_len], e_t[:m_len]).to_dict()

    h15_metrics: dict[str, Any] | None = None
    if serve_before.boundary_h15 is not None and train_before.boundary_h15 is not None:
        a = train_before.boundary_h15.as_four_stream()
        b = serve_before.boundary_h15.as_four_stream()
        t_cmp = min(int(a.shape[0]), int(b.shape[0]))
        h15_metrics = compute_vector_discrepancy(a[:t_cmp], b[:t_cmp]).to_dict()

    update_fidelity: dict[str, Any] | None = None
    lp_after_dict: dict[str, Any] | None = None
    if serve_after is not None and train_after is not None:
        assert_trajectories_aligned(serve_after, train_after, require_same_weights=True)
        assert_trajectories_aligned(serve_before, serve_after, require_same_weights=False)
        lp_after_dict = compute_logprob_discrepancy(
            train_after.behavior_logprobs,
            serve_after.behavior_logprobs,
            mask=serve_after.response_mask,
            tis_cap=tis_cap,
        ).to_dict()
        update_fidelity = compute_policy_update_fidelity(
            train_before.behavior_logprobs,
            train_after.behavior_logprobs,
            serve_before.behavior_logprobs,
            serve_after.behavior_logprobs,
            mask=serve_before.response_mask,
        ).to_dict()

    return {
        "prompt_id": serve_before.prompt_id,
        "seq_len": serve_before.seq_len,
        "n_response_tokens": serve_before.n_response_tokens,
        "serve_policy": serve_before.policy.to_dict(),
        "train_policy": train_before.policy.to_dict(),
        "logprob_discrepancy_before": lp_before.to_dict(),
        "logprob_discrepancy_after": lp_after_dict,
        "policy_update_fidelity": update_fidelity,
        "qsa_routing_by_layer": qsa_by_layer,
        "moe_routing_by_layer": moe_by_layer,
        "boundary_h15_discrepancy": h15_metrics,
    }


def _cmd_prepare_fixtures(args: argparse.Namespace) -> None:
    plan = prepare_stage0_fixtures(args.out_dir)
    print(f"Prepared {len(plan['fixtures'])} Stage-0 fixtures in {args.out_dir}")


def _cmd_compare_traces(args: argparse.Namespace) -> None:
    s_b = load_trajectory(args.serve_before)
    t_b = load_trajectory(args.train_before)
    s_a = load_trajectory(args.serve_after) if args.serve_after else None
    t_a = load_trajectory(args.train_after) if args.train_after else None
    res = compare_saved_trajectories(s_b, t_b, serve_after=s_a, train_after=t_a, tis_cap=args.tis_cap)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote cross-engine comparison to {out}")


def _cmd_evaluate_gate(args: argparse.Namespace) -> None:
    raw = json.loads(Path(args.telemetry_json).read_text(encoding="utf-8"))
    telem = Stage0Telemetry(**raw)
    report = evaluate_stage0_gates(telem)
    md = format_stage0_report_md(report)
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(md)


def _cmd_pilot_plan(_args: argparse.Namespace) -> None:
    cmd = " \\\n  ".join(build_vllm_stage0_command())
    print("=== Stage-0 5-Hour Single-H200 Pilot ($17.75 max cap) ===")
    print("0–60m  : Launch TP1 BF16 vLLM + CPU PLE, generate at 4K & 16K")
    print("60–120m: Run 5-level QSA-only LoRA probe (base / lora-flag / zero / nonzero / merged)")
    print("120–180m: Capture tokens, FP32 log mu, QSA topg, MoE top-8, and L16-entry h15")
    print("180–240m: Replay traces in qwen4-flash-qsa suffix trainer & compute Delta^(1..3) + E_update")
    print("240–300m: Measure full rollout-to-gradient cycle & run `evaluate-gate`")
    print("\nDiagnostic vLLM launch command:\n" + cmd)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m forensics.stage0_runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fix = sub.add_parser("prepare-fixtures")
    p_fix.add_argument("--out-dir", required=True)
    p_fix.set_defaults(func=_cmd_prepare_fixtures)

    p_cmp = sub.add_parser("compare-traces")
    p_cmp.add_argument("--serve-before", required=True)
    p_cmp.add_argument("--train-before", required=True)
    p_cmp.add_argument("--serve-after", default=None)
    p_cmp.add_argument("--train-after", default=None)
    p_cmp.add_argument("--tis-cap", type=float, default=2.0)
    p_cmp.add_argument("--out-json", required=True)
    p_cmp.set_defaults(func=_cmd_compare_traces)

    p_gate = sub.add_parser("evaluate-gate")
    p_gate.add_argument("--telemetry-json", required=True)
    p_gate.add_argument("--out-md", default=None)
    p_gate.add_argument("--out-json", default=None)
    p_gate.set_defaults(func=_cmd_evaluate_gate)

    p_plan = sub.add_parser("pilot-plan")
    p_plan.set_defaults(func=_cmd_pilot_plan)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
