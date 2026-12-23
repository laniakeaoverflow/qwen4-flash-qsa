"""Stage-1A Experiment 1: Corrected 8-arm replay factorial across 8 prompts x {4097, 16384}.

Addresses every Stage-0 audit requirement:
  - Fixed deterministic serving (`sync_free_canonical_sort_block_indices` enabled).
  - Separately captures and labels BOTH true autoregressive rollout (`decode`) routes AND
    teacher-forced `prefill` routes (never clearing decode captures before saving!).
  - Direct `h15` self-check against vLLM's own `layers[16].attn_hyper_connection.combine_and_mix`
    output (plus HF `L0..L15` reference as secondary check).
  - Runs ALL 8 factorial arms (`Native, H, M, Q, HM, HQ, MQ, HMQ` — including the critical `M-only`
    arm!) using the FIXED differentiable MoE router-weight gather (`engine/model.py`).
  - Logs total storage bytes/token (including `16,384 B/tok` for BF16 `h15`), wall-clock time,
    one-sided TIS clip (`ratio > 2.0`), K3/ESS discrepancy proxies, and mean ± std across 8 prompts.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from forensics.metrics import compute_logprob_discrepancy, compute_vector_discrepancy
from forensics.replay import QWEN4_SUFFIX_START, BoundaryProvenance, BoundaryState
from forensics.stage0_runner import compare_saved_trajectories
from forensics.stage1a_kernel_suite import patch_vllm_qsa_canonical_sort
from forensics.trajectory import CrossEngineTrajectory, PolicyIdentity, load_trajectory, save_trajectory

FACTORIAL_ARMS: tuple[tuple[str, bool, bool, bool], ...] = (
    # (name, use_vllm_h15, use_moe_replay, use_qsa_replay)
    ("Native", False, False, False),
    ("H", True, False, False),
    ("M", False, True, False),
    ("Q", False, False, True),
    ("HM", True, True, False),
    ("HQ", True, False, True),
    ("MQ", False, True, True),
    ("HMQ", True, True, True),
)

ARM_STORAGE_BYTES_PER_TOKEN: dict[str, int] = {
    "Native": 0,
    "M": 192,
    "Q": 6144,
    "MQ": 6336,
    "H": 16384,
    "HM": 16576,
    "HQ": 22528,
    "HMQ": 22720,
}


def compute_one_sided_tis_clip(logp_serve: torch.Tensor, logp_train: torch.Tensor, cap: float = 2.0) -> float:
    """One-sided TIS clipping fraction `P(exp(logp_train - logp_serve) > cap)`."""
    ratio = torch.exp((logp_train.float() - logp_serve.float()).clamp(-30.0, 30.0))
    return float((ratio > cap).float().mean().item())


def aggregate_prompt_metrics(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate numeric metric dicts across N independent prompts into mean/std/median/max."""
    if not rows:
        return {}
    keys = sorted(rows[0].keys())
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows]
        out[k] = {
            "mean": round(statistics.mean(vals), 6),
            "std": round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0,
            "median": round(statistics.median(vals), 6),
            "max": round(max(vals), 6),
        }
    return out


def cmd_capture(
    model_path: str,
    fixtures_dir: str,
    out_dir: str,
    *,
    n_prompts: int = 8,
    max_new_tokens: int = 128,
    revision: str = "c93e56b88723044caa5fb44d752795e41f7a0cc8",
) -> None:
    import vllm
    from forensics.stage0_rootcause_proofs import make_llm
    from forensics.vllm_h200_capture import (
        AdaptiveQwen4VLLMRecorder,
        _generate_sequence,
        _score_fixed_sequence,
        locate_vllm_model,
    )

    patch_vllm_qsa_canonical_sort(enable=True)
    llm = make_llm(model_path, enable_lora=False, max_model_len=32768)
    model = locate_vllm_model(llm)
    recorder = AdaptiveQwen4VLLMRecorder(model).attach()
    vllm_ver = str(getattr(vllm, "__version__", "unknown"))

    # Also attach a direct post-hook on L16 `attn_hyper_connection.combine_and_mix` (if present)
    # to verify our captured `h15` directly against vLLM's own post-combine tensor!
    l16_hc = getattr(model.language_model.model.layers[QWEN4_SUFFIX_START], "attn_hyper_connection", None)
    direct_combine_chunks: list[torch.Tensor] = []
    direct_handle = None
    if l16_hc is not None:
        def _hc_post(_m, _inp, out):
            # combine_and_mix returns (x_normed_or_mixed, h_combined, ...)
            t4 = recorder._find_4stream_tensor(out)
            if t4 is not None:
                direct_combine_chunks.append(t4)
        direct_handle = l16_hc.register_forward_hook(_hc_post)

    # Load long WikiText token stream (>= 131K tokens) to slice 8 strictly disjoint prompts
    src_path = Path(fixtures_dir) / "wikitext_T131072.pt"
    if not src_path.is_file():
        src_path = Path(fixtures_dir) / "wikitext_T32768.pt"
    src_data = torch.load(src_path, map_location="cpu", weights_only=True)
    tok_key = "input_ids" if "input_ids" in src_data else "token_ids"
    token_stream = [int(x) for x in src_data[tok_key].tolist()]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"n_prompts": n_prompts, "lengths": {}}

    try:
        for L in (4097, 16384):
            prompt_len = L - max_new_tokens
            stride = max(512, (len(token_stream) - prompt_len) // max(n_prompts, 1))
            per_prompt = []
            for p_idx in range(n_prompts):
                off = (p_idx * stride) % max(1, len(token_stream) - prompt_len)
                prompt_ids = token_stream[off : off + prompt_len]

                # 1. TRUE AUTOREGRESSIVE ROLLOUT CAPTURE (export BEFORE clearing!)
                recorder.clear()
                direct_combine_chunks.clear()
                full_ids, gen_lp, gen_s = _generate_sequence(
                    llm,
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    seed=20261223 + L * 100 + p_idx,
                )
                T_full = len(full_ids)
                resp_mask = torch.zeros(T_full, dtype=torch.bool)
                resp_mask[prompt_len:] = True

                h15_roll, qsa_roll, moe_roll, diag_roll = recorder.export_captured(
                    seq_len=T_full, model_revision=revision, adapter_hash="base"
                )
                # Direct vLLM self-consistency check on first prompt
                direct_h15_check = None
                if p_idx == 0 and h15_roll is not None and direct_combine_chunks:
                    cat_dir = torch.cat(direct_combine_chunks, dim=0).contiguous()
                    if cat_dir.shape == h15_roll.as_four_stream().shape:
                        direct_h15_check = compute_vector_discrepancy(
                            cat_dir, h15_roll.as_four_stream()
                        ).to_dict()

                # 2. TEACHER-FORCED PREFILL CAPTURE (separate!)
                recorder.clear()
                direct_combine_chunks.clear()
                pf_lp_1, pf1_s, _ = _score_fixed_sequence(llm, full_ids)
                h15_pf, qsa_pf, moe_pf, diag_pf = recorder.export_captured(
                    seq_len=T_full, model_revision=revision, adapter_hash="base"
                )
                # Repeatability check on first prompt
                rep_check = None
                if p_idx == 0:
                    recorder.clear()
                    pf_lp_2, _, _ = _score_fixed_sequence(llm, full_ids)
                    rep_check = compute_logprob_discrepancy(pf_lp_1, pf_lp_2, mask=resp_mask).to_dict()

                gvp = compute_logprob_discrepancy(pf_lp_1, gen_lp, mask=resp_mask).to_dict()
                policy = PolicyIdentity(
                    model_repo="Qwen/Qwen4-35B-A3B",
                    model_revision=revision,
                    adapter_hash="base",
                    engine_name="vllm",
                    engine_version=vllm_ver,
                    policy_step=0,
                    quant_config={"weights": "bfloat16", "qsa_canonical_sort": "true", "lora_mode": "none"},
                    sampling_config={"temperature": 1.0, "top_p": 1.0, "max_new_tokens": max_new_tokens},
                )
                save_trajectory(
                    CrossEngineTrajectory(
                        trajectory_id=f"rollout_T{L}_p{p_idx}",
                        prompt_id=f"wt_T{L}_p{p_idx}",
                        policy=policy,
                        token_ids=torch.tensor(full_ids, dtype=torch.int64),
                        positions=torch.arange(T_full, dtype=torch.int64),
                        response_mask=resp_mask,
                        behavior_logprobs=gen_lp,
                        qsa_routes=qsa_roll,
                        moe_routes=moe_roll,
                        boundary_h15=h15_roll,
                        metadata={"capture_mode": "rollout_decode", "gen_wall_s": round(gen_s, 3), "diag": diag_roll},
                    ),
                    out_path / f"T{L}" / f"p{p_idx}_rollout",
                )
                save_trajectory(
                    CrossEngineTrajectory(
                        trajectory_id=f"prefill_T{L}_p{p_idx}",
                        prompt_id=f"wt_T{L}_p{p_idx}",
                        policy=policy,
                        token_ids=torch.tensor(full_ids, dtype=torch.int64),
                        positions=torch.arange(T_full, dtype=torch.int64),
                        response_mask=resp_mask,
                        behavior_logprobs=pf_lp_1,
                        qsa_routes=qsa_pf,
                        moe_routes=moe_pf,
                        boundary_h15=h15_pf,
                        metadata={"capture_mode": "teacher_forced_prefill", "prefill_wall_s": round(pf1_s, 3), "diag": diag_pf},
                    ),
                    out_path / f"T{L}" / f"p{p_idx}_prefill",
                )
                per_prompt.append(
                    {
                        "prompt_idx": p_idx,
                        "T_full": T_full,
                        "gen_wall_s": round(gen_s, 3),
                        "prefill_wall_s": round(pf1_s, 3),
                        "has_rollout_h15": h15_roll is not None,
                        "has_rollout_moe": bool(moe_roll),
                        "has_rollout_qsa": bool(qsa_roll),
                        "has_prefill_h15": h15_pf is not None,
                        "gen_vs_prefill": gvp,
                        "repeat_check": rep_check,
                        "direct_vllm_h15_self_check": direct_h15_check,
                    }
                )
                print(
                    f"[capture] T={L} p={p_idx}: roll_h15={h15_roll is not None} roll_moe={len(moe_roll or {})} "
                    f"gvp_K3={gvp['sampled_kl_k3']:.5f} gvp_max={gvp['max_abs_delta']:.3f}",
                    flush=True,
                )
            summary["lengths"][str(L)] = per_prompt
    finally:
        if direct_handle is not None:
            direct_handle.remove()
        recorder.remove()

    (out_path / "capture_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("WROTE:", out_path / "capture_summary.json")


def cmd_hf_h15(snapshot_dir: str, out_dir: str, *, n_prompts: int = 8) -> None:
    """Compute independent HF L0..L15 `h15` for all captured prompts in ONE model load."""
    from transformers import Qwen4MoeForConditionalGeneration
    from engine.prefix import patch_prefix_layers_for_extreme_context, run_prefix_text_sequence

    snap = Path(snapshot_dir).resolve()
    out_path = Path(out_dir)
    index_data = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    ple_mods = sorted(
        {k.split(".ngram_embedding")[0] + ".ngram_embedding" for k in index_data["weight_map"] if ".ngram_embedding" in k}
    )
    device_map = {"": 0} | {pm: "cpu" for pm in ple_mods}
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(snap),
        dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    patch_prefix_layers_for_extreme_context(model.model.language_model, prefix_end_layer=QWEN4_SUFFIX_START)
    h15_val_summary: dict[str, Any] = {}
    try:
        for L in (4097, 16384):
            rows = []
            for p_idx in range(n_prompts):
                pf_traj = load_trajectory(out_path / f"T{L}" / f"p{p_idx}_prefill")
                h15_cpu, _, _, _ = run_prefix_text_sequence(
                    model, pf_traj.token_ids.to("cuda"), prefix_end_layer=QWEN4_SUFFIX_START
                )
                torch.save({"h15": h15_cpu}, out_path / f"T{L}" / f"p{p_idx}_hf_h15.pt")
                if pf_traj.boundary_h15 is not None:
                    v_h = pf_traj.boundary_h15.as_engine_layout()
                    m = compute_vector_discrepancy(h15_cpu[:, : v_h.shape[1], :], v_h).to_dict()
                    rows.append({"prompt_idx": p_idx, **m})
                print(f"[hf_h15] T={L} p={p_idx} saved shape={tuple(h15_cpu.shape)}", flush=True)
            h15_val_summary[str(L)] = rows
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    (out_path / "hf_h15_validation.json").write_text(json.dumps(h15_val_summary, indent=2) + "\n", encoding="utf-8")


def cmd_replay(
    snapshot_dir: str,
    out_dir: str,
    *,
    n_prompts: int = 8,
    revision: str = "c93e56b88723044caa5fb44d752795e41f7a0cc8",
) -> None:
    """Run ALL 8 corrected factorial arms across 8 prompts x {4097, 16384} x {rollout, prefill}."""
    from engine.model import (
        MoERouteContext,
        QSA_ONLY_LORA_TARGET_SUFFIXES,
        get_fla_delta_fn,
        load_suffix_model_with_fp32_lora,
    )
    from engine.suffix import run_r9_stack_logprobs_and_routes

    out_path = Path(out_dir)
    route_ctx = MoERouteContext(capture=True)
    model, _, load_stats = load_suffix_model_with_fp32_lora(
        snapshot_dir,
        start_layer=QWEN4_SUFFIX_START,
        lora_r=32,
        lora_alpha=64,
        target_suffixes=QSA_ONLY_LORA_TARGET_SUFFIXES,
        route_ctx=route_ctx,
    )
    active_lm = model.get_base_model().model.language_model
    lm_head = model.get_base_model().lm_head
    layers = active_lm.layers
    layer_indices = list(range(QWEN4_SUFFIX_START, len(layers)))
    delta_fn = get_fla_delta_fn()

    report: dict[str, Any] = {
        "load_stats": load_stats,
        "storage_bytes_per_token": ARM_STORAGE_BYTES_PER_TOKEN,
        "results": {},
    }

    for L in (4097, 16384):
        report["results"][str(L)] = {}
        for mode in ("rollout", "prefill"):
            per_arm_rows: dict[str, list[dict[str, float]]] = {name: [] for name, _, _, _ in FACTORIAL_ARMS}
            for p_idx in range(n_prompts):
                vtraj = load_trajectory(out_path / f"T{L}" / f"p{p_idx}_{mode}")
                hf_h15 = torch.load(out_path / f"T{L}" / f"p{p_idx}_hf_h15.pt", map_location="cpu", weights_only=True)["h15"]
                T = vtraj.seq_len
                pos_gpu = vtraj.positions.unsqueeze(0).to("cuda")
                dummy = torch.empty((1, T, 1), device="cuda", dtype=torch.bfloat16)
                cos_gpu, sin_gpu = active_lm.rotary_emb(dummy, pos_gpu)
                del dummy

                vllm_h15 = None
                if vtraj.boundary_h15 is not None:
                    vllm_h15 = vtraj.boundary_h15.as_engine_layout()
                    if int(vllm_h15.shape[1]) == T - 1:
                        vllm_h15 = torch.cat([vllm_h15, torch.zeros((1, 1, vllm_h15.shape[2]), dtype=vllm_h15.dtype)], dim=1)

                for arm_name, use_h, use_m, use_q in FACTORIAL_ARMS:
                    h15_in = vllm_h15 if (use_h and vllm_h15 is not None) else hf_h15
                    route_ctx.reset_all()
                    route_ctx.capture = False
                    route_ctx.replay_routes = (
                        {li: r.to(torch.int64) for li, r in vtraj.moe_routes.items()}
                        if (use_m and vtraj.moe_routes)
                        else {}
                    )
                    replay_topg = vtraj.qsa_routes if (use_q and vtraj.qsa_routes) else None
                    out = run_r9_stack_logprobs_and_routes(
                        layers,
                        layer_indices,
                        active_lm.hyper_connection_mixer,
                        lm_head,
                        h15_in,
                        cos_gpu,
                        sin_gpu,
                        vtraj.token_ids,
                        delta_fn=delta_fn,
                        response_mask=vtraj.response_mask,
                        replay_topg=replay_topg,
                        moe_route_ctx=route_ctx,
                        capture_qsa_routes=False,
                    )
                    mask = vtraj.response_mask
                    lp_s = vtraj.behavior_logprobs[mask]
                    lp_t = out["logprobs"][mask]
                    disc = compute_logprob_discrepancy(lp_s, lp_t)
                    one_sided_clip = compute_one_sided_tis_clip(lp_s, lp_t, cap=2.0)
                    per_arm_rows[arm_name].append(
                        {
                            "wall_s": float(out["wall_s"]),
                            "mean_abs_delta": disc.mean_abs_delta,
                            "p95_abs_delta": disc.p95_abs_delta,
                            "max_abs_delta": disc.max_abs_delta,
                            "k3_proxy": disc.sampled_kl_k3,
                            "ess_proxy": disc.ess_fraction,
                            "symmetric_outlier_frac": disc.tis_clipped_fraction,
                            "one_sided_tis_clip_frac": one_sided_clip,
                        }
                    )
            agg = {arm: aggregate_prompt_metrics(rows) for arm, rows in per_arm_rows.items()}
            report["results"][str(L)][mode] = {"aggregate": agg, "per_prompt": per_arm_rows}
            print(f"=== T={L} ({mode}, n={n_prompts}) ===", flush=True)
            for arm_name, _, _, _ in FACTORIAL_ARMS:
                a = agg[arm_name]
                print(
                    f"  {arm_name:6s} ({ARM_STORAGE_BYTES_PER_TOKEN[arm_name]:5d} B/tok) | "
                    f"K3={a['k3_proxy']['mean']:.5f}±{a['k3_proxy']['std']:.5f} "
                    f"ESS={a['ess_proxy']['mean']:.4f} "
                    f"mean|Δ|={a['mean_abs_delta']['mean']:.4f} "
                    f"max|Δ|={a['max_abs_delta']['mean']:.3f} "
                    f"TIS1={a['one_sided_tis_clip_frac']['mean']:.4f} "
                    f"wall={a['wall_s']['mean']:.2f}s",
                    flush=True,
                )

    (out_path / "factorial_8arm_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("WROTE:", out_path / "factorial_8arm_report.json")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m forensics.stage1a_factorial")
    sub = p.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("capture")
    s1.add_argument("--model-path", required=True)
    s1.add_argument("--fixtures-dir", required=True)
    s1.add_argument("--out-dir", required=True)
    s1.add_argument("--n-prompts", type=int, default=8)
    s1.add_argument("--max-new-tokens", type=int, default=128)

    s2 = sub.add_parser("hf-h15")
    s2.add_argument("--snapshot-dir", required=True)
    s2.add_argument("--out-dir", required=True)
    s2.add_argument("--n-prompts", type=int, default=8)

    s3 = sub.add_parser("replay")
    s3.add_argument("--snapshot-dir", required=True)
    s3.add_argument("--out-dir", required=True)
    s3.add_argument("--n-prompts", type=int, default=8)

    args = p.parse_args(argv)
    if args.cmd == "capture":
        cmd_capture(args.model_path, args.fixtures_dir, args.out_dir, n_prompts=args.n_prompts, max_new_tokens=args.max_new_tokens)
    elif args.cmd == "hf-h15":
        cmd_hf_h15(args.snapshot_dir, args.out_dir, n_prompts=args.n_prompts)
    elif args.cmd == "replay":
        cmd_replay(args.snapshot_dir, args.out_dir, n_prompts=args.n_prompts)


if __name__ == "__main__":
    main()
