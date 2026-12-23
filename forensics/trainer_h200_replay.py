"""Single-H200 `qwen4-flash-qsa` trainer replay, h15 validation, and 1-step RLOO E_update runner.

Runs in a fresh process after vLLM exits so 100% of H200 VRAM is clean:
  1. Computes independent `L0..L15` HF prefix reference `h15_ref` on a target trace (in a separate
     subprocess if requested, or directly via `engine.prefix`) and verifies vLLM's captured `h15`.
  2. Loads `L16..L39` with QSA-only FP32 LoRA (`r=32, alpha=64`, 24 modules / 4.13M params) and
     scores the saved vLLM trajectories under key 4-axis interventions (`G0_Q0_M0_H0`,
     `G0_Q0_M0_H1`, `G0_Q1_M0_H1`, `G0_Q0_M1_H1`, `G0_Q1_M1_H1`).
  3. Executes 1 real masked RLOO + FP32 AdamW step (`theta -> theta+`), scores `logp_train_after`,
     and exports the updated QSA-only PEFT adapter + BF16 merge fidelity stats so vLLM can
     re-score `theta+` under natural routing to yield exact deployed `E_update`!
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from engine.model import (
    MoERouteContext,
    QSA_ONLY_LORA_TARGET_SUFFIXES,
    get_fla_delta_fn,
    load_suffix_model_with_fp32_lora,
)
from engine.suffix import run_r9_stack_backward, run_r9_stack_logprobs_and_routes
from forensics.adapter import (
    PublicationManifest,
    compute_adapter_fingerprint,
    inspect_adapter_targets,
    merge_lora_into_bf16_base,
)
from forensics.h200_stage0_pilot import parse_replay_label
from forensics.replay import (
    QWEN4_SUFFIX_QSA_LAYERS,
    QWEN4_SUFFIX_START,
    REQUIRED_BOUNDARY_CAPTURE_POINT,
    BoundaryProvenance,
    BoundaryState,
)
from forensics.stage0_runner import compare_saved_trajectories
from forensics.trajectory import CrossEngineTrajectory, PolicyIdentity, load_trajectory, save_trajectory
from forensics.vllm_probe import validate_h15_against_reference
from rlvr.rloo import rloo_loss_scale_for_chunked_ce


def build_independent_hf_h15(
    snapshot_dir: str | Path,
    token_ids: torch.Tensor,
    *,
    model_revision: str,
) -> BoundaryState:
    """Compute exact independent `L0..L15` `h15` via patched `engine.prefix` and release GPU memory."""
    from transformers import Qwen4MoeForConditionalGeneration
    from engine.prefix import patch_prefix_layers_for_extreme_context, run_prefix_text_sequence

    snap = Path(snapshot_dir).resolve()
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
    try:
        model.eval()
        lm = model.model.language_model
        patch_prefix_layers_for_extreme_context(lm, prefix_end_layer=QWEN4_SUFFIX_START)
        h15_cpu, cos_cpu, sin_cpu, _ = run_prefix_text_sequence(
            model,
            token_ids.to("cuda"),
            prefix_end_layer=QWEN4_SUFFIX_START,
        )
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    prov = BoundaryProvenance(
        model_revision=model_revision,
        adapter_hash="base",
        source_engine="hf_reference",
        prefix_end_layer=QWEN4_SUFFIX_START,
        capture_point=REQUIRED_BOUNDARY_CAPTURE_POINT,
        materialized_post_pending_residual=True,
    )
    return BoundaryState(tensor=h15_cpu, provenance=prov)


def export_peft_from_live_suffix_model(
    model: torch.nn.Module,
    out_dir: str | Path,
    *,
    base_model_repo: str,
    base_model_revision: str,
    r: int,
    alpha: float,
    policy_step: int,
) -> tuple[str, dict[str, Any]]:
    """Export current FP32 LoRA weights from live PEFT model + immutable-base BF16 merge stats."""
    from peft.tuners.lora.layer import Linear as LoraLinear

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    peft_sd: dict[str, torch.Tensor] = {}
    merge_stats = []
    mod_names: list[str] = []

    for full_name, mod in model.named_modules():
        if isinstance(mod, LoraLinear):
            ak = mod.active_adapters[0]
            la = mod.lora_A[ak].weight.detach().cpu().to(torch.float32).contiguous()
            lb = mod.lora_B[ak].weight.detach().cpu().to(torch.float32).contiguous()
            w0 = mod.get_base_layer().weight.detach().cpu().to(torch.bfloat16).contiguous()
            clean_name = full_name.removeprefix("base_model.model.")
            mod_names.append(clean_name)
            peft_sd[f"base_model.model.{clean_name}.lora_A.weight"] = la
            peft_sd[f"base_model.model.{clean_name}.lora_B.weight"] = lb
            _, m_stat = merge_lora_into_bf16_base(
                w0, la, lb, r=r, alpha=alpha, module_name=clean_name
            )
            merge_stats.append(m_stat)

    fp = compute_adapter_fingerprint(
        peft_sd, r=r, alpha=alpha, base_model_revision=base_model_revision
    )
    from safetensors.torch import save_file as st_save_file

    st_save_file(peft_sd, str(dest / "adapter_model.safetensors"))
    peft_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_repo,
        "r": int(r),
        "lora_alpha": float(alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(mod_names),
        "layers_to_transform": list(QWEN4_SUFFIX_QSA_LAYERS),
    }
    (dest / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2) + "\n", encoding="utf-8")

    inv = inspect_adapter_targets(mod_names, prefix_end_layer=QWEN4_SUFFIX_START)
    manifest = PublicationManifest(
        base_model_repo=base_model_repo,
        base_model_revision=base_model_revision,
        adapter_fingerprint=fp,
        publication_mode="unmerged_dynamic",
        lora_r=r,
        lora_alpha=alpha,
        policy_step=policy_step,
        inventory=inv,
        merge_stats=tuple(merge_stats),
    )
    manifest.save(dest / "publication_manifest.json")
    return fp, {
        "fingerprint": fp,
        "n_modules": len(mod_names),
        "mean_retained_energy_ratio": sum(s.retained_energy_ratio for s in merge_stats) / max(len(merge_stats), 1),
        "mean_zeroed_element_fraction": sum(s.zeroed_element_fraction for s in merge_stats) / max(len(merge_stats), 1),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m forensics.trainer_h200_replay")
    parser.add_argument("--snapshot-dir", required=True)
    parser.add_argument("--revision", default="c93e56b88723044caa5fb44d752795e41f7a0cc8")
    parser.add_argument("--vllm-trace-dir", required=True)
    parser.add_argument("--hf-h15-pt", default=None, help="Optional precomputed HF h15 tensor .pt")
    parser.add_argument("--build-hf-h15-only", action="store_true")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--replay-labels", nargs="+", default=["G0_Q0_M0_H0", "G0_Q0_M0_H1", "G0_Q1_M0_H1", "G0_Q0_M1_H1", "G0_Q1_M1_H1"])
    parser.add_argument("--run-rloo-step", action="store_true")
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vllm_traj = load_trajectory(args.vllm_trace_dir)

    if args.build_hf_h15_only:
        h15_ref = build_independent_hf_h15(args.snapshot_dir, vllm_traj.token_ids, model_revision=args.revision)
        torch.save({"h15": h15_ref.as_engine_layout().cpu()}, out_dir / "hf_h15_ref.pt")
        h15_check: dict[str, Any] = {"hf_h15_shape": list(h15_ref.as_engine_layout().shape)}
        if vllm_traj.boundary_h15 is not None:
            vec_m, ok = validate_h15_against_reference(vllm_traj.boundary_h15, h15_ref)
            h15_check["vllm_vs_hf"] = vec_m.to_dict()
            h15_check["passed"] = ok
        (out_dir / "h15_validation.json").write_text(json.dumps(h15_check, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(h15_check, indent=2))
        return

    h15_hf_tensor = None
    if args.hf_h15_pt and Path(args.hf_h15_pt).is_file():
        h15_hf_tensor = torch.load(args.hf_h15_pt, map_location="cpu", weights_only=True)["h15"]

    route_ctx = MoERouteContext(capture=True)
    model, named_trainable, load_stats = load_suffix_model_with_fp32_lora(
        args.snapshot_dir,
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

    T = vllm_traj.seq_len
    pos_gpu = vllm_traj.positions.unsqueeze(0).to("cuda")
    dummy_h = torch.empty((1, T, 1), device="cuda", dtype=torch.bfloat16)
    cos_gpu, sin_gpu = active_lm.rotary_emb(dummy_h, pos_gpu)
    del dummy_h

    results: dict[str, Any] = {"load_stats": load_stats, "conditions": {}}
    for label in args.replay_labels:
        cfg = parse_replay_label(label)
        if cfg.use_rollout_h15:
            if vllm_traj.boundary_h15 is None:
                continue
            h15_in = vllm_traj.boundary_h15.as_engine_layout()
            # Pad final token T-1 if vLLM captured T-1 rows (strictly causal: never affects 0..T-2)
            if int(h15_in.shape[1]) == T - 1:
                pad_row = torch.zeros((1, 1, h15_in.shape[2]), dtype=h15_in.dtype)
                h15_in = torch.cat([h15_in, pad_row], dim=1)
        else:
            if h15_hf_tensor is None:
                continue
            h15_in = h15_hf_tensor

        route_ctx.reset_all()
        route_ctx.capture = True
        route_ctx.replay_routes = (
            {li: r.to(torch.int64) for li, r in vllm_traj.moe_routes.items()}
            if (cfg.moe_route_replay and vllm_traj.moe_routes)
            else {}
        )
        replay_topg = vllm_traj.qsa_routes if (cfg.qsa_route_replay and vllm_traj.qsa_routes) else None

        out = run_r9_stack_logprobs_and_routes(
            layers,
            layer_indices,
            active_lm.hyper_connection_mixer,
            lm_head,
            h15_in,
            cos_gpu,
            sin_gpu,
            vllm_traj.token_ids,
            delta_fn=delta_fn,
            response_mask=vllm_traj.response_mask,
            replay_topg=replay_topg,
            moe_route_ctx=route_ctx,
            capture_qsa_routes=True,
        )
        t_policy = PolicyIdentity(
            model_repo="Qwen/Qwen4-35B-A3B",
            model_revision=args.revision,
            adapter_hash=vllm_traj.policy.adapter_hash,
            engine_name="trainer_r9",
            engine_version="0.2.0-dev",
            policy_step=vllm_traj.policy.policy_step,
            quant_config={"weights": "bfloat16", "replay": label},
        )
        t_traj = CrossEngineTrajectory(
            trajectory_id=f"trainer_{label}",
            prompt_id=vllm_traj.prompt_id,
            policy=t_policy,
            token_ids=vllm_traj.token_ids.clone(),
            positions=vllm_traj.positions.clone(),
            response_mask=vllm_traj.response_mask.clone(),
            behavior_logprobs=out["logprobs"],
            qsa_routes=out["qsa_routes"] or None,
            moe_routes=out.get("moe_routes") or None,
            metadata={"wall_s": out["wall_s"], "replay_config": cfg.to_dict()},
        )
        save_trajectory(t_traj, out_dir / f"trainer_{label}")
        cmp = compare_saved_trajectories(vllm_traj, t_traj)
        results["conditions"][label] = {"wall_s": out["wall_s"], "comparison": cmp}

    if args.run_rloo_step:
        h15_train = h15_hf_tensor if h15_hf_tensor is not None else vllm_traj.boundary_h15.as_engine_layout()  # type: ignore[union-attr]
        if int(h15_train.shape[1]) == T - 1:
            h15_train = torch.cat([h15_train, torch.zeros((1, 1, h15_train.shape[2]), dtype=h15_train.dtype)], dim=1)
        labels_gpu = vllm_traj.build_shifted_labels().to("cuda")
        loss_scale = rloo_loss_scale_for_chunked_ce(
            advantage=1.0,
            n_response_tokens=vllm_traj.n_response_tokens,
            batch_size=1,
            length_norm="sequence_sum",
        )
        opt = torch.optim.AdamW([p for _, p in named_trainable], lr=args.lr, weight_decay=0.0)
        opt.zero_grad(set_to_none=True)
        route_ctx.reset_all()
        route_ctx.capture = False
        route_ctx.replay_routes = {}

        t_step = time.perf_counter()
        bwd_stats = run_r9_stack_backward(
            layers,
            layer_indices,
            active_lm.hyper_connection_mixer,
            lm_head,
            h15_train,
            cos_gpu,
            sin_gpu,
            labels_gpu,
            pinned_pool=None,
            delta_fn=delta_fn,
            loss_scale=loss_scale,
            force_all_gpu=True,
            moe_route_ctx=route_ctx,
        )
        grad_norm = float(
            torch.sqrt(sum((p.grad.float().pow(2).sum() for _, p in named_trainable if p.grad is not None)))
        )
        opt.step()
        torch.cuda.synchronize()
        step_wall_s = time.perf_counter() - t_step

        fp_after, exp_stats = export_peft_from_live_suffix_model(
            model,
            out_dir / "adapter_step1",
            base_model_repo="Qwen/Qwen4-35B-A3B",
            base_model_revision=args.revision,
            r=32,
            alpha=64.0,
            policy_step=1,
        )
        # Re-score natural routing after update on trainer (theta+)
        out_after = run_r9_stack_logprobs_and_routes(
            layers,
            layer_indices,
            active_lm.hyper_connection_mixer,
            lm_head,
            h15_train,
            cos_gpu,
            sin_gpu,
            vllm_traj.token_ids,
            delta_fn=delta_fn,
            response_mask=vllm_traj.response_mask,
            capture_qsa_routes=True,
        )
        t_after = CrossEngineTrajectory(
            trajectory_id="trainer_after_step1",
            prompt_id=vllm_traj.prompt_id,
            policy=PolicyIdentity(
                model_repo="Qwen/Qwen4-35B-A3B",
                model_revision=args.revision,
                adapter_hash=fp_after,
                engine_name="trainer_r9",
                engine_version="0.2.0-dev",
                policy_step=1,
                quant_config={"weights": "bfloat16", "lora_mode": "unmerged_fp32_master"},
            ),
            token_ids=vllm_traj.token_ids.clone(),
            positions=vllm_traj.positions.clone(),
            response_mask=vllm_traj.response_mask.clone(),
            behavior_logprobs=out_after["logprobs"],
            qsa_routes=out_after["qsa_routes"] or None,
        )
        save_trajectory(t_after, out_dir / "trainer_step1")
        results["rloo_step1"] = {
            "step_wall_s": round(step_wall_s, 3),
            "grad_norm": grad_norm,
            "bwd_stats": bwd_stats,
            "adapter_export": exp_stats,
        }

    (out_dir / "trainer_replay_summary.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved trainer replay summary to {out_dir / 'trainer_replay_summary.json'}")


if __name__ == "__main__":
    main()
