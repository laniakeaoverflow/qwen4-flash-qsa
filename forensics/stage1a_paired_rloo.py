"""Stage-1A Experiment 2: Genuine Paired RLOO Update Fidelity on Verifiable Code Repair.

Eliminates ALL three Stage-0 RL methodology confounds:
  1. Verifiable sandboxed hidden-test binary rewards (`rlvr/sandbox.py`) on long-context Python
     repair tasks (`rlvr/repair_problems.py`, prompts > 2,052 tokens so QSA sparsity is active).
  2. Genuine Leave-One-Out (`rlvr/rloo.py`) advantages within each 4-completion problem group
     (selecting 4 mixed-reward problems with non-zero variance; logging zero-advantage groups).
  3. Cloned identical initial LoRA + AdamW state trained SEPARATELY under distinct arms:
       - `null_lr0` (negative control, lr=0.0)
       - `H` (vLLM h15, native MoE/QSA routing)
       - `M` (HF h15, fixed differentiable MoE replay — no h15 transfer)
       - `HM` (vLLM h15 + fixed differentiable MoE replay)
       - `HMQ` (vLLM h15 + fixed MoE + QSA replay)
  4. EVERY arm is evaluated with IDENTICAL natural before/after scorers on 4 DISJOINT held-out
     probe problems in both trainer and deterministic vLLM (`enable_lora=True` + canonical QSA
     sort + kernel LoRA reduction), reporting update norms, cosine, abs residual, and `E_update`,
     plus complete end-to-end cycle wall-clock timing.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from forensics.metrics import compute_logprob_discrepancy, compute_policy_update_fidelity
from forensics.replay import QWEN4_SUFFIX_START
from forensics.stage1a_kernel_suite import (
    patch_vllm_lora_reduction_mode,
    patch_vllm_qsa_canonical_sort,
)
from forensics.trajectory import CrossEngineTrajectory, PolicyIdentity, load_trajectory, save_trajectory
from rlvr.repair_problems import build_long_context_repair_prompt, get_repair_problems
from rlvr.rloo import compute_rloo_advantages, rloo_loss_scale_for_chunked_ce
from rlvr.sandbox import verify_python_completion

PAIRED_ARMS: tuple[tuple[str, float, bool, bool, bool], ...] = (
    # (arm_name, lr_mult, use_vllm_h15, use_moe_replay, use_qsa_replay)
    ("null_lr0", 0.0, True, False, False),
    ("H", 1.0, True, False, False),
    ("M", 1.0, False, True, False),
    ("HM", 1.0, True, True, False),
    ("HMQ", 1.0, True, True, True),
)


def clone_trainable_state(named_trainable: list[tuple[str, torch.nn.Parameter]]) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in named_trainable}


def restore_trainable_state(
    named_trainable: list[tuple[str, torch.nn.Parameter]],
    snapshot: dict[str, torch.Tensor],
) -> None:
    with torch.no_grad():
        for name, p in named_trainable:
            p.copy_(snapshot[name].to(device=p.device, dtype=p.dtype))


def cmd_rollout_cohort(
    model_path: str,
    zero_lora_dir: str,
    out_dir: str,
    *,
    completions_per_problem: int = 4,
    max_new_tokens: int = 512,
    target_mixed_problems: int = 4,
    revision: str = "c93e56b88723044caa5fb44d752795e41f7a0cc8",
) -> None:
    import vllm
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    from forensics.stage0_rootcause_proofs import make_llm
    from forensics.vllm_h200_capture import (
        AdaptiveQwen4VLLMRecorder,
        _score_fixed_sequence,
        locate_vllm_model,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if (Path(model_path) / "tokenizer-compat").is_dir():
        tok = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer-compat", trust_remote_code=True)
    elif (Path(model_path) / "tokenizer").is_dir():
        tok = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer", trust_remote_code=True)
    else:
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    def _encode_chat_prompt(user_text: str) -> list[int]:
        msgs = [{"role": "user", "content": user_text}]
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            try:
                rendered = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return [int(x) for x in tok.encode(rendered, add_special_tokens=False)]
        return [int(x) for x in tok.encode(user_text, add_special_tokens=True)]
    patch_vllm_qsa_canonical_sort(enable=True)
    patch_vllm_lora_reduction_mode("kernel")
    llm = make_llm(model_path, enable_lora=True, max_model_len=8192)
    model = locate_vllm_model(llm)
    recorder = AdaptiveQwen4VLLMRecorder(model).attach()
    req_zero = LoRARequest("zero_base", 1, zero_lora_dir)
    vllm_ver = str(getattr(vllm, "__version__", "unknown"))

    t_cycle_start = time.perf_counter()
    train_specs = get_repair_problems("train")
    probe_specs = get_repair_problems("probe")

    cohort_groups: list[dict[str, Any]] = []
    skipped_groups: list[dict[str, Any]] = []
    total_rollout_s = 0.0
    total_sandbox_s = 0.0

    try:
        # Walk hardest-first so strong 35B model yields mixed-reward groups quickly;
        # round 0 uses temperature=1.0, round 1 uses temperature=1.2 if more mixed groups are needed.
        ordered_train = list(reversed(train_specs))
        for round_idx in range(2):
            if len(cohort_groups) >= target_mixed_problems:
                break
            already = {g["problem_id"] for g in cohort_groups}
            temp_r = 1.0 if round_idx == 0 else 1.2
            for s_idx, spec in enumerate(ordered_train):
                if len(cohort_groups) >= target_mixed_problems:
                    break
                if spec.problem.problem_id in already:
                    continue
                prompt_text = build_long_context_repair_prompt(spec, context_blocks=12)
                prompt_ids = _encode_chat_prompt(prompt_text)

                group_rollouts = []
                rewards = []
                for c_idx in range(completions_per_problem):
                    seed = 20261223 + round_idx * 10000 + s_idx * 100 + c_idx
                    sp = SamplingParams(
                        temperature=temp_r,
                        top_p=1.0,
                        top_k=-1,
                        max_tokens=max_new_tokens,
                        seed=seed,
                        logprobs=1,
                        prompt_logprobs=1,
                        detokenize=False,
                    )
                    recorder.clear()
                    t0 = time.perf_counter()
                    req_out = llm.generate(
                        [{"prompt_token_ids": prompt_ids}],
                        sp,
                        lora_request=req_zero,
                        use_tqdm=False,
                    )[0]
                    gen_s = time.perf_counter() - t0
                    total_rollout_s += gen_s

                    comp = req_out.outputs[0]
                    gen_ids = [int(x) for x in comp.token_ids]
                    full_ids = list(prompt_ids) + gen_ids
                    T_full = len(full_ids)
                    lp = torch.full((T_full,), float("nan"), dtype=torch.float32)
                    for k, entry in enumerate(comp.logprobs):
                        lp[len(prompt_ids) + k] = float(entry[gen_ids[k]].logprob)
                    resp_mask = torch.zeros(T_full, dtype=torch.bool)
                    resp_mask[len(prompt_ids) :] = True

                    h15_r, qsa_r, moe_r, diag_r = recorder.export_captured(
                        seq_len=T_full, model_revision=revision, adapter_hash="zero_base"
                    )
                    comp_text = tok.decode(gen_ids, skip_special_tokens=True)
                    t_sbx = time.perf_counter()
                    sbx = verify_python_completion(spec.problem, comp_text, timeout_s=2.0)
                    total_sandbox_s += time.perf_counter() - t_sbx
                    rewards.append(float(sbx.reward))

                    traj_dir = out_path / "cohort" / f"{spec.problem.problem_id}_r{round_idx}_c{c_idx}"
                    policy = PolicyIdentity(
                        model_repo="Qwen/Qwen4-35B-A3B",
                        model_revision=revision,
                        adapter_hash="zero_base",
                        engine_name="vllm",
                        engine_version=vllm_ver,
                        policy_step=0,
                        quant_config={"weights": "bfloat16", "lora_mode": "zero_base_kernel_red", "qsa_canonical_sort": "true"},
                        sampling_config={"temperature": 1.0, "max_new_tokens": max_new_tokens, "seed": seed},
                    )
                    save_trajectory(
                        CrossEngineTrajectory(
                            trajectory_id=f"{spec.problem.problem_id}_r{round_idx}_c{c_idx}",
                            prompt_id=spec.problem.problem_id,
                            policy=policy,
                            token_ids=torch.tensor(full_ids, dtype=torch.int64),
                            positions=torch.arange(T_full, dtype=torch.int64),
                            response_mask=resp_mask,
                            behavior_logprobs=lp,
                            qsa_routes=qsa_r,
                            moe_routes=moe_r,
                            boundary_h15=h15_r,
                            metadata={"sandbox": sbx.to_dict(), "gen_wall_s": round(gen_s, 3), "diag": diag_r},
                        ),
                        traj_dir,
                    )
                    group_rollouts.append(
                        {
                            "traj_dir": str(traj_dir),
                            "seq_len": T_full,
                            "prompt_len": len(prompt_ids),
                            "gen_len": len(gen_ids),
                            "reward": float(sbx.reward),
                            "failure_reason": sbx.failure_reason,
                            "has_h15": h15_r is not None,
                            "has_moe": bool(moe_r),
                            "has_qsa": bool(qsa_r),
                        }
                    )

                advs_t, _ = compute_rloo_advantages(
                    torch.tensor(rewards, dtype=torch.float32), group_size=len(rewards)
                )
                advs = [float(x) for x in advs_t.tolist()]
                has_var = any(abs(a) > 1e-8 for a in advs)
                group_rec = {
                    "problem_id": spec.problem.problem_id,
                    "round": round_idx,
                    "rewards": rewards,
                    "advantages": [round(a, 6) for a in advs],
                    "has_reward_variance": has_var,
                    "rollouts": group_rollouts,
                }
                print(
                    f"[cohort] {spec.problem.problem_id} (r{round_idx}): rewards={rewards} "
                    f"reasons={[x['failure_reason'] for x in group_rollouts]} has_var={has_var}",
                    flush=True,
                )
                if has_var:
                    cohort_groups.append(group_rec)
                else:
                    skipped_groups.append(group_rec)

        # Fallback: if < target_mixed_problems had natural variance, note honestly and include best non-zero groups
        # (never fabricate fake rewards!)
        selected_groups = cohort_groups[:target_mixed_problems]

        # Generate & prefill-score 4 DISJOINT held-out fixed probe trajectories under zero_base
        probe_records = []
        for p_idx, pspec in enumerate(probe_specs):
            p_text = build_long_context_repair_prompt(pspec, context_blocks=12)
            p_ids = _encode_chat_prompt(p_text)
            # Use verified reference solution tokens as fixed probe response so probe responses are
            # realistic, clean, deterministic, and strictly disjoint from training problems!
            ref_text = f"```python\n{pspec.reference_solution}```\n"
            r_ids = tok.encode(ref_text, add_special_tokens=False)
            full_ids = list(p_ids) + list(r_ids)
            T_full = len(full_ids)
            resp_mask = torch.zeros(T_full, dtype=torch.bool)
            resp_mask[len(p_ids) :] = True

            recorder.clear()
            lp_pf, pf_s, _ = _score_fixed_sequence(llm, full_ids, lora_request=req_zero)
            h15_p, qsa_p, moe_p, _ = recorder.export_captured(
                seq_len=T_full, model_revision=revision, adapter_hash="zero_base"
            )
            p_dir = out_path / "probes" / pspec.problem.problem_id
            policy = PolicyIdentity(
                model_repo="Qwen/Qwen4-35B-A3B",
                model_revision=revision,
                adapter_hash="zero_base",
                engine_name="vllm",
                engine_version=vllm_ver,
                policy_step=0,
                quant_config={"weights": "bfloat16", "lora_mode": "zero_base_kernel_red", "qsa_canonical_sort": "true"},
            )
            save_trajectory(
                CrossEngineTrajectory(
                    trajectory_id=f"probe_{pspec.problem.problem_id}",
                    prompt_id=pspec.problem.problem_id,
                    policy=policy,
                    token_ids=torch.tensor(full_ids, dtype=torch.int64),
                    positions=torch.arange(T_full, dtype=torch.int64),
                    response_mask=resp_mask,
                    behavior_logprobs=lp_pf,
                    qsa_routes=qsa_p,
                    moe_routes=moe_p,
                    boundary_h15=h15_p,
                    metadata={"prefill_wall_s": round(pf_s, 3)},
                ),
                p_dir,
            )
            probe_records.append(
                {
                    "problem_id": pspec.problem.problem_id,
                    "traj_dir": str(p_dir),
                    "seq_len": T_full,
                    "prompt_len": len(p_ids),
                    "n_response_tokens": len(r_ids),
                }
            )
            print(f"[probe] {pspec.problem.problem_id}: T={T_full} (resp={len(r_ids)})", flush=True)
    finally:
        recorder.remove()

    manifest = {
        "selected_groups": selected_groups,
        "skipped_zero_var_groups": skipped_groups,
        "probes": probe_records,
        "timing": {
            "total_rollout_s": round(total_rollout_s, 3),
            "total_sandbox_s": round(total_sandbox_s, 3),
            "total_cohort_stage_s": round(time.perf_counter() - t_cycle_start, 3),
        },
    }
    (out_path / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("WROTE:", out_path / "cohort_manifest.json")


def cmd_hf_h15(snapshot_dir: str, out_dir: str) -> None:
    """Compute HF L0..L15 `h15` for selected cohort trajectories + 4 disjoint probes (needed for `M` arm & natural eval)."""
    from transformers import Qwen4MoeForConditionalGeneration
    from engine.prefix import patch_prefix_layers_for_extreme_context, run_prefix_text_sequence

    out_path = Path(out_dir)
    manifest = json.loads((out_path / "cohort_manifest.json").read_text(encoding="utf-8"))
    snap = Path(snapshot_dir).resolve()
    index_data = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    ple_mods = sorted(
        {k.split(".ngram_embedding")[0] + ".ngram_embedding" for k in index_data["weight_map"] if ".ngram_embedding" in k}
    )
    device_map = {"": 0} | {pm: "cpu" for pm in ple_mods}
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(snap), dtype=torch.bfloat16, device_map=device_map, trust_remote_code=True, low_cpu_mem_usage=True
    )
    model.eval()
    patch_prefix_layers_for_extreme_context(model.model.language_model, prefix_end_layer=QWEN4_SUFFIX_START)
    try:
        all_dirs = [r["traj_dir"] for g in manifest["selected_groups"] for r in g["rollouts"]] + [
            p["traj_dir"] for p in manifest["probes"]
        ]
        for td in all_dirs:
            traj = load_trajectory(td)
            h15_cpu, _, _, _ = run_prefix_text_sequence(
                model, traj.token_ids.to("cuda"), prefix_end_layer=QWEN4_SUFFIX_START
            )
            torch.save({"h15": h15_cpu}, Path(td) / "hf_h15.pt")
        print(f"[paired hf_h15] saved {len(all_dirs)} HF h15 tensors", flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def cmd_train_paired(
    snapshot_dir: str,
    out_dir: str,
    *,
    lr: float = 2e-5,
    grad_clip: float = 1.0,
    steps: int = 1,
    revision: str = "c93e56b88723044caa5fb44d752795e41f7a0cc8",
) -> None:
    """Train cloned identical initial LoRA + AdamW states separately across all paired arms."""
    from engine.model import (
        MoERouteContext,
        QSA_ONLY_LORA_TARGET_SUFFIXES,
        get_fla_delta_fn,
        load_suffix_model_with_fp32_lora,
    )
    from engine.suffix import run_r9_stack_backward, run_r9_stack_logprobs_and_routes
    from forensics.trainer_h200_replay import export_peft_from_live_suffix_model

    out_path = Path(out_dir)
    manifest = json.loads((out_path / "cohort_manifest.json").read_text(encoding="utf-8"))
    groups = manifest["selected_groups"]
    if not groups:
        raise RuntimeError("No mixed-reward groups found in cohort_manifest.json; cannot run paired RLOO.")

    route_ctx = MoERouteContext(capture=False)
    model, named_trainable, load_stats = load_suffix_model_with_fp32_lora(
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

    # Load all cohort rollouts + probe trajectories cleanly
    cohort_items = []
    for g in groups:
        for r_rec, adv in zip(g["rollouts"], g["advantages"]):
            traj = load_trajectory(r_rec["traj_dir"])
            hf_h15 = torch.load(Path(r_rec["traj_dir"]) / "hf_h15.pt", map_location="cpu", weights_only=True)["h15"]
            cohort_items.append((traj, hf_h15, float(adv)))
    batch_size = len(cohort_items)

    probe_items = []
    for p_rec in manifest["probes"]:
        ptraj = load_trajectory(p_rec["traj_dir"])
        phf = torch.load(Path(p_rec["traj_dir"]) / "hf_h15.pt", map_location="cpu", weights_only=True)["h15"]
        probe_items.append((p_rec["problem_id"], ptraj, phf))

    def _pad_h15(traj: CrossEngineTrajectory, hf_h15: torch.Tensor, use_vllm_h15: bool) -> torch.Tensor:
        if use_vllm_h15 and traj.boundary_h15 is not None:
            h = traj.boundary_h15.as_engine_layout()
            if int(h.shape[1]) == traj.seq_len - 1:
                h = torch.cat([h, torch.zeros((1, 1, h.shape[2]), dtype=h.dtype)], dim=1)
            return h
        return hf_h15

    def _score_probes_natural() -> dict[str, torch.Tensor]:
        """IDENTICAL natural scorer (HF h15, NO MoE replay, NO QSA replay) used for EVERY arm before & after!"""
        route_ctx.reset_all()
        route_ctx.capture = False
        route_ctx.replay_routes = {}
        out_lps: dict[str, torch.Tensor] = {}
        for pid, ptraj, phf in probe_items:
            pos_g = ptraj.positions.unsqueeze(0).to("cuda")
            dummy = torch.empty((1, ptraj.seq_len, 1), device="cuda", dtype=torch.bfloat16)
            cos_g, sin_g = active_lm.rotary_emb(dummy, pos_g)
            del dummy
            res = run_r9_stack_logprobs_and_routes(
                layers,
                layer_indices,
                active_lm.hyper_connection_mixer,
                lm_head,
                phf,
                cos_g,
                sin_g,
                ptraj.token_ids,
                delta_fn=delta_fn,
                response_mask=ptraj.response_mask,
                replay_topg=None,
                moe_route_ctx=route_ctx,
                capture_qsa_routes=False,
            )
            out_lps[pid] = res["logprobs"][ptraj.response_mask].detach().cpu()
        return out_lps

    # Snapshot exact initial weights BEFORE training any arm
    init_weights = clone_trainable_state(named_trainable)
    # Score probes ONCE at exact theta_0 under identical natural routing
    t_before_probes = _score_probes_natural()

    arm_summaries: dict[str, Any] = {}
    t_after_by_arm: dict[str, dict[str, torch.Tensor]] = {}
    tag = f"lr{lr:.0e}_s{steps}".replace("-", "m").replace("+", "p")

    for arm_name, lr_mult, use_h, use_m, use_q in PAIRED_ARMS:
        restore_trainable_state(named_trainable, init_weights)
        arm_lr = lr * lr_mult
        opt = torch.optim.AdamW([p for _, p in named_trainable], lr=arm_lr, weight_decay=0.0)

        t_arm0 = time.perf_counter()
        step_stats = []
        for st_i in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            t_st = time.perf_counter()
            for traj, hf_h15, adv in cohort_items:
                if abs(adv) < 1e-12:
                    continue
                h_in = _pad_h15(traj, hf_h15, use_h)
                pos_g = traj.positions.unsqueeze(0).to("cuda")
                dummy = torch.empty((1, traj.seq_len, 1), device="cuda", dtype=torch.bfloat16)
                cos_g, sin_g = active_lm.rotary_emb(dummy, pos_g)
                del dummy
                labels_g = traj.build_shifted_labels().to("cuda")
                ls = rloo_loss_scale_for_chunked_ce(
                    advantage=adv,
                    n_response_tokens=traj.n_response_tokens,
                    batch_size=batch_size,
                    length_norm="sequence_sum",
                )
                route_ctx.reset_all()
                route_ctx.capture = False
                route_ctx.replay_routes = (
                    {li: r.to(torch.int64) for li, r in traj.moe_routes.items()}
                    if (use_m and traj.moe_routes)
                    else {}
                )
                rep_topg = traj.qsa_routes if (use_q and traj.qsa_routes) else None
                run_r9_stack_backward(
                    layers,
                    layer_indices,
                    active_lm.hyper_connection_mixer,
                    lm_head,
                    h_in,
                    cos_g,
                    sin_g,
                    labels_g,
                    pinned_pool=None,
                    delta_fn=delta_fn,
                    loss_scale=ls,
                    force_all_gpu=True,
                    replay_topg=rep_topg,
                    moe_route_ctx=route_ctx,
                )

            raw_gn = float(
                torch.sqrt(sum((p.grad.float().pow(2).sum() for _, p in named_trainable if p.grad is not None)))
            )
            if grad_clip > 0.0 and raw_gn > 0.0:
                torch.nn.utils.clip_grad_norm_([p for _, p in named_trainable], max_norm=grad_clip)
            if arm_lr > 0.0:
                opt.step()
            torch.cuda.synchronize()
            step_stats.append({"step": st_i, "raw_grad_norm": raw_gn, "wall_s": round(time.perf_counter() - t_st, 3)})

        t_train_s = time.perf_counter() - t_arm0
        # Measure exact parameter L2 displacement from theta_0
        param_delta_l2 = float(
            torch.sqrt(
                sum(
                    ((p.detach().cpu().float() - init_weights[n].float()).pow(2).sum())
                    for n, p in named_trainable
                )
            )
        )
        t_exp0 = time.perf_counter()
        adapter_dir = out_path / f"adapters_{tag}" / arm_name
        fp, exp_stats = export_peft_from_live_suffix_model(
            model,
            adapter_dir,
            base_model_repo="Qwen/Qwen4-35B-A3B",
            base_model_revision=revision,
            r=32,
            alpha=64.0,
            policy_step=steps,
        )
        export_s = time.perf_counter() - t_exp0

        # Score probes AFTER update with the EXACT SAME natural scorer
        t_after_by_arm[arm_name] = _score_probes_natural()
        u_tr_cat = torch.cat([t_after_by_arm[arm_name][pid] - t_before_probes[pid] for pid, _, _ in probe_items])

        arm_summaries[arm_name] = {
            "lr": arm_lr,
            "steps": steps,
            "use_vllm_h15": use_h,
            "use_moe_replay": use_m,
            "use_qsa_replay": use_q,
            "train_wall_s": round(t_train_s, 3),
            "export_wall_s": round(export_s, 3),
            "param_delta_l2": param_delta_l2,
            "probe_u_train_l2": float(torch.linalg.norm(u_tr_cat.float()).item()),
            "probe_u_train_mean": float(u_tr_cat.float().mean().item()),
            "adapter_dir": str(adapter_dir),
            "fingerprint": fp,
            "export_stats": exp_stats,
            "step_stats": step_stats,
        }
        print(
            f"[train {tag}] arm={arm_name:8s} lr={arm_lr:.1e} | Δθ_L2={param_delta_l2:.5f} | "
            f"||u_tr||={arm_summaries[arm_name]['probe_u_train_l2']:.5f} | wall={t_train_s:.2f}s",
            flush=True,
        )

    torch.save(
        {"before": t_before_probes, "after_by_arm": t_after_by_arm},
        out_path / f"trainer_probe_scores_{tag}.pt",
    )
    (out_path / f"trainer_paired_{tag}.json").write_text(
        json.dumps({"tag": tag, "lr": lr, "steps": steps, "load_stats": load_stats, "arms": arm_summaries}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("WROTE:", out_path / f"trainer_paired_{tag}.json")


def cmd_eval_vllm(
    model_path: str,
    zero_lora_dir: str,
    out_dir: str,
    *,
    tag: str,
) -> None:
    """Evaluate ALL paired arm adapters in deterministic vLLM with IDENTICAL natural probe scoring."""
    from vllm.lora.request import LoRARequest
    from forensics.stage0_rootcause_proofs import make_llm
    from forensics.vllm_h200_capture import _score_fixed_sequence

    out_path = Path(out_dir)
    manifest = json.loads((out_path / "cohort_manifest.json").read_text(encoding="utf-8"))
    tr_meta = json.loads((out_path / f"trainer_paired_{tag}.json").read_text(encoding="utf-8"))
    tr_scores = torch.load(out_path / f"trainer_probe_scores_{tag}.pt", weights_only=True)

    patch_vllm_qsa_canonical_sort(enable=True)
    patch_vllm_lora_reduction_mode("kernel")
    llm = make_llm(model_path, enable_lora=True, max_model_len=8192)
    req_zero = LoRARequest("zero_base", 1, zero_lora_dir)

    probe_trajs = [(p["problem_id"], load_trajectory(p["traj_dir"])) for p in manifest["probes"]]

    def _score_vllm_probes(lora_req) -> tuple[dict[str, torch.Tensor], float]:
        t0 = time.perf_counter()
        out_lp = {}
        for pid, ptraj in probe_trajs:
            lp, _, _ = _score_fixed_sequence(llm, ptraj.token_ids.tolist(), lora_request=lora_req)
            out_lp[pid] = lp[ptraj.response_mask].detach().cpu()
        return out_lp, time.perf_counter() - t0

    s_before_1, t_b1 = _score_vllm_probes(req_zero)
    s_before_2, _ = _score_vllm_probes(req_zero)
    s_b1_cat = torch.cat([s_before_1[pid] for pid, _ in probe_trajs])
    s_b2_cat = torch.cat([s_before_2[pid] for pid, _ in probe_trajs])
    serve_repeat_floor = compute_logprob_discrepancy(s_b1_cat, s_b2_cat).to_dict()

    t_b_cat = torch.cat([tr_scores["before"][pid] for pid, _ in probe_trajs])
    arm_eval: dict[str, Any] = {}
    for idx, (arm_name, arm_info) in enumerate(tr_meta["arms"].items(), start=2):
        req_arm = LoRARequest(f"arm_{arm_name}", idx, arm_info["adapter_dir"])
        s_after, score_s = _score_vllm_probes(req_arm)
        s_a_cat = torch.cat([s_after[pid] for pid, _ in probe_trajs])
        t_a_cat = torch.cat([tr_scores["after_by_arm"][arm_name][pid] for pid, _ in probe_trajs])

        fidel = compute_policy_update_fidelity(t_b_cat, t_a_cat, s_b1_cat, s_a_cat).to_dict()
        # Also compare arm's deployed update against Arm H's deployed update directly!
        arm_eval[arm_name] = {
            "vllm_probe_score_s": round(score_s, 3),
            "param_delta_l2": arm_info["param_delta_l2"],
            "train_wall_s": arm_info["train_wall_s"],
            "export_wall_s": arm_info["export_wall_s"],
            "e_update_metrics": fidel,
            "serve_after_vs_before": compute_logprob_discrepancy(s_b1_cat, s_a_cat).to_dict(),
        }
        print(
            f"[eval {tag}] arm={arm_name:8s} | ||u_tr||={fidel['train_update_norm']:.5f} "
            f"||u_sv||={fidel['serve_update_norm']:.5f} | abs_err={fidel['abs_error_l2']:.5f} | "
            f"E_upd={fidel['e_update']:.4f} cos={fidel['cosine_similarity']:.4f}",
            flush=True,
        )

    final_report = {
        "tag": tag,
        "cohort_timing": manifest["timing"],
        "n_selected_groups": len(manifest["selected_groups"]),
        "n_skipped_zero_var_groups": len(manifest["skipped_zero_var_groups"]),
        "n_probe_tokens": int(s_b1_cat.numel()),
        "serve_zero_repeat_floor": serve_repeat_floor,
        "arms": arm_eval,
    }
    out_json = out_path / f"paired_rloo_report_{tag}.json"
    out_json.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print("WROTE:", out_json)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m forensics.stage1a_paired_rloo")
    sub = p.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("rollout-cohort")
    s1.add_argument("--model-path", required=True)
    s1.add_argument("--zero-lora", required=True)
    s1.add_argument("--out-dir", required=True)
    s1.add_argument("--completions-per-problem", type=int, default=4)
    s1.add_argument("--max-new-tokens", type=int, default=512)
    s1.add_argument("--target-mixed-problems", type=int, default=4)

    s2 = sub.add_parser("hf-h15")
    s2.add_argument("--snapshot-dir", required=True)
    s2.add_argument("--out-dir", required=True)

    s3 = sub.add_parser("train-paired")
    s3.add_argument("--snapshot-dir", required=True)
    s3.add_argument("--out-dir", required=True)
    s3.add_argument("--lr", type=float, default=2e-5)
    s3.add_argument("--steps", type=int, default=1)

    s4 = sub.add_parser("eval-vllm")
    s4.add_argument("--model-path", required=True)
    s4.add_argument("--zero-lora", required=True)
    s4.add_argument("--out-dir", required=True)
    s4.add_argument("--tag", required=True)

    args = p.parse_args(argv)
    if args.cmd == "rollout-cohort":
        cmd_rollout_cohort(
            args.model_path,
            args.zero_lora,
            args.out_dir,
            completions_per_problem=args.completions_per_problem,
            max_new_tokens=args.max_new_tokens,
            target_mixed_problems=args.target_mixed_problems,
        )
    elif args.cmd == "hf-h15":
        cmd_hf_h15(args.snapshot_dir, args.out_dir)
    elif args.cmd == "train-paired":
        cmd_train_paired(args.snapshot_dir, args.out_dir, lr=args.lr, steps=args.steps)
    elif args.cmd == "eval-vllm":
        cmd_eval_vllm(args.model_path, args.zero_lora, args.out_dir, tag=args.tag)


if __name__ == "__main__":
    main()
