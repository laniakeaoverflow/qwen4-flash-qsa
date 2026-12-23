from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from forensics.stage0_rootcause_proofs import (
    make_llm,
    patch_lora_kernel_reduction,
    patch_persistent_topk_sort,
    score_prefill,
)


def build_merged_bf16_overlay(
    snapshot_dir: Path,
    adapter_dir: Path,
    merged_dir: Path,
    *,
    r: int = 32,
    alpha: float = 64.0,
) -> dict:
    """Create immutable-base symlink overlay patching ONLY shards touched by the LoRA adapter."""
    from forensics.adapter import merge_lora_into_bf16_base

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    index_path = snapshot_dir / "model.safetensors.index.json"
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]

    peft_sd = st_load_file(str(adapter_dir / "adapter_model.safetensors"))
    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k in sorted(peft_sd.keys()):
        if k.endswith(".lora_A.weight"):
            prefix = k.removesuffix(".lora_A.weight")
            kb = prefix + ".lora_B.weight"
            clean = prefix.removeprefix("base_model.model.")
            base_key = f"{clean}.weight"
            if base_key not in weight_map:
                alt = f"model.language_model.{clean}.weight" if not clean.startswith("model.") else base_key
                if alt in weight_map:
                    base_key = alt
                else:
                    raise KeyError(f"Cannot map LoRA key {k} -> {base_key} in index.json")
            lora_pairs[base_key] = (peft_sd[k], peft_sd[kb])

    shards_to_patch: dict[str, list[str]] = {}
    for bk in lora_pairs:
        shards_to_patch.setdefault(weight_map[bk], []).append(bk)

    for item in snapshot_dir.iterdir():
        if item.name in shards_to_patch:
            continue
        os.symlink(item.resolve(), merged_dir / item.name)

    merge_stats = []
    t0 = time.perf_counter()
    for shard_name, keys in sorted(shards_to_patch.items()):
        src_shard = snapshot_dir / shard_name
        tensors = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as f:
            metadata = f.metadata()
            for tk in f.keys():
                tensors[tk] = f.get_tensor(tk)
        for bk in keys:
            la, lb = lora_pairs[bk]
            merged_w, st = merge_lora_into_bf16_base(
                tensors[bk], la, lb, r=r, alpha=alpha, module_name=bk
            )
            tensors[bk] = merged_w
            merge_stats.append(st.to_dict())
        st_save_file(tensors, str(merged_dir / shard_name), metadata=metadata)
        del tensors
        gc.collect()

    return {
        "n_patched_weights": len(lora_pairs),
        "n_patched_shards": len(shards_to_patch),
        "patched_shards": sorted(shards_to_patch.keys()),
        "wall_s": round(time.perf_counter() - t0, 3),
        "mean_retained_energy_ratio": sum(s["retained_energy_ratio"] for s in merge_stats) / len(merge_stats),
        "mean_zeroed_element_fraction": sum(s["zeroed_element_fraction"] for s in merge_stats) / len(merge_stats),
        "min_retained_energy_ratio": min(s["retained_energy_ratio"] for s in merge_stats),
        "max_zeroed_element_fraction": max(s["zeroed_element_fraction"] for s in merge_stats),
    }


def cmd_trainer_step5(
    snapshot_dir: str,
    vllm_base_dir: str,
    out_dir: str,
    merged_dir: str,
    steps: int = 5,
    lr: float = 1e-4,
) -> None:
    from engine.model import (
        MoERouteContext,
        QSA_ONLY_LORA_TARGET_SUFFIXES,
        get_fla_delta_fn,
        load_suffix_model_with_fp32_lora,
    )
    from engine.suffix import run_r9_stack_backward, run_r9_stack_logprobs_and_routes
    from forensics.replay import QWEN4_SUFFIX_START
    from forensics.trainer_h200_replay import export_peft_from_live_suffix_model
    from forensics.trajectory import load_trajectory
    from rlvr.rloo import rloo_loss_scale_for_chunked_ce

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    snap = Path(snapshot_dir)

    traj_2051 = load_trajectory(Path(vllm_base_dir) / "vllm_prefill_T2051")
    traj_4097 = load_trajectory(Path(vllm_base_dir) / "vllm_prefill_T4097")

    route_ctx = MoERouteContext(capture=False)
    model, named_trainable, _ = load_suffix_model_with_fp32_lora(
        str(snap),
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

    def _prep(traj):
        T = traj.seq_len
        h15 = traj.boundary_h15.as_engine_layout()
        if int(h15.shape[1]) == T - 1:
            h15 = torch.cat([h15, torch.zeros((1, 1, h15.shape[2]), dtype=h15.dtype)], dim=1)
        pos_gpu = traj.positions.unsqueeze(0).to("cuda")
        dummy = torch.empty((1, T, 1), device="cuda", dtype=torch.bfloat16)
        cos_g, sin_g = active_lm.rotary_emb(dummy, pos_gpu)
        del dummy
        return h15, cos_g, sin_g

    h15_2051, cos_2051, sin_2051 = _prep(traj_2051)
    h15_4097, cos_4097, sin_4097 = _prep(traj_4097)

    def _score_pair(traj, h15, cos_g, sin_g, use_moe_replay: bool):
        route_ctx.reset_all()
        route_ctx.capture = False
        route_ctx.replay_routes = (
            {li: r.to(torch.int64) for li, r in traj.moe_routes.items()}
            if (use_moe_replay and traj.moe_routes)
            else {}
        )
        out = run_r9_stack_logprobs_and_routes(
            layers,
            layer_indices,
            active_lm.hyper_connection_mixer,
            lm_head,
            h15,
            cos_g,
            sin_g,
            traj.token_ids,
            delta_fn=delta_fn,
            response_mask=traj.response_mask,
            moe_route_ctx=route_ctx,
            capture_qsa_routes=False,
        )
        return out["logprobs"]

    lp_before = {
        "2051_H1": _score_pair(traj_2051, h15_2051, cos_2051, sin_2051, False),
        "2051_M1H1": _score_pair(traj_2051, h15_2051, cos_2051, sin_2051, True),
        "4097_H1": _score_pair(traj_4097, h15_4097, cos_4097, sin_4097, False),
        "4097_M1H1": _score_pair(traj_4097, h15_4097, cos_4097, sin_4097, True),
    }

    opt = torch.optim.AdamW([p for _, p in named_trainable], lr=lr, weight_decay=0.0)
    labels_2051 = traj_2051.build_shifted_labels().to("cuda")
    labels_4097 = traj_4097.build_shifted_labels().to("cuda")
    ls_2051 = rloo_loss_scale_for_chunked_ce(
        advantage=1.0,
        n_response_tokens=traj_2051.n_response_tokens,
        batch_size=2,
        length_norm="sequence_sum",
    )
    ls_4097 = rloo_loss_scale_for_chunked_ce(
        advantage=1.0,
        n_response_tokens=traj_4097.n_response_tokens,
        batch_size=2,
        length_norm="sequence_sum",
    )

    step_logs = []
    for st_i in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        route_ctx.reset_all()
        route_ctx.capture = False
        route_ctx.replay_routes = {}
        t0 = time.perf_counter()
        s1 = run_r9_stack_backward(
            layers,
            layer_indices,
            active_lm.hyper_connection_mixer,
            lm_head,
            h15_2051,
            cos_2051,
            sin_2051,
            labels_2051,
            pinned_pool=None,
            delta_fn=delta_fn,
            loss_scale=ls_2051,
            force_all_gpu=True,
            moe_route_ctx=route_ctx,
        )
        s2 = run_r9_stack_backward(
            layers,
            layer_indices,
            active_lm.hyper_connection_mixer,
            lm_head,
            h15_4097,
            cos_4097,
            sin_4097,
            labels_4097,
            pinned_pool=None,
            delta_fn=delta_fn,
            loss_scale=ls_4097,
            force_all_gpu=True,
            moe_route_ctx=route_ctx,
        )
        gn = float(
            torch.sqrt(sum((p.grad.float().pow(2).sum() for _, p in named_trainable if p.grad is not None)))
        )
        opt.step()
        torch.cuda.synchronize()
        wall_s = round(time.perf_counter() - t0, 3)
        loss_2051 = float(s1["loss"])
        loss_4097 = float(s2["loss"])
        step_logs.append(
            {
                "step": st_i,
                "grad_norm": gn,
                "loss_2051": loss_2051,
                "loss_4097": loss_4097,
                "wall_s": wall_s,
            }
        )
        print(
            f"Step {st_i}/{steps}: loss_2051={loss_2051:.4f}, loss_4097={loss_4097:.4f}, grad_norm={gn:.4f}, wall={wall_s}s",
            flush=True,
        )

    lp_after = {
        "2051_nat": _score_pair(traj_2051, h15_2051, cos_2051, sin_2051, False),
        "4097_nat": _score_pair(traj_4097, h15_4097, cos_4097, sin_4097, False),
    }

    adapter_dir = out_path / "adapter_step5"
    _, exp_stats = export_peft_from_live_suffix_model(
        model,
        adapter_dir,
        base_model_repo="Qwen/Qwen4-35B-A3B",
        base_model_revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
        r=32,
        alpha=64.0,
        policy_step=steps,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    overlay_stats = build_merged_bf16_overlay(snap, adapter_dir, Path(merged_dir), r=32, alpha=64.0)
    torch.save({"before": lp_before, "after": lp_after}, out_path / "trainer_step5_logprobs.pt")
    meta = {
        "steps": steps,
        "lr": lr,
        "step_logs": step_logs,
        "export_stats": exp_stats,
        "overlay_stats": overlay_stats,
    }
    (out_path / "trainer_step5_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("TRAINER STEP5 DONE:", json.dumps(overlay_stats, indent=2), flush=True)


def cmd_score_vllm_lora(
    snapshot_dir: str,
    vllm_base_dir: str,
    zero_lora: str,
    step5_lora: str,
    out_pt: str,
) -> None:
    from vllm.lora.request import LoRARequest
    from forensics.trajectory import load_trajectory

    patch_persistent_topk_sort()
    patch_lora_kernel_reduction()
    llm = make_llm(snapshot_dir, enable_lora=True)
    req_zero = LoRARequest("zero", 1, zero_lora)
    req_s5 = LoRARequest("step5", 2, step5_lora)

    out = {}
    for L in (2051, 4097):
        traj = load_trajectory(Path(vllm_base_dir) / f"vllm_prefill_T{L}")
        seq = traj.token_ids.tolist()
        mask = traj.response_mask[1:]
        lp_inact, _ = score_prefill(llm, seq, lora_req=None)
        lp_zero, _ = score_prefill(llm, seq, lora_req=req_zero)
        lp_s5_1, _ = score_prefill(llm, seq, lora_req=req_s5)
        lp_s5_2, _ = score_prefill(llm, seq, lora_req=req_s5)
        out[str(L)] = {
            "inactive": lp_inact[mask],
            "zero": lp_zero[mask],
            "step5_run1": lp_s5_1[mask],
            "step5_run2": lp_s5_2[mask],
        }
    torch.save(out, out_pt)
    print("SAVED vLLM dynamic LoRA step5 scores ->", out_pt, flush=True)


def cmd_score_vllm_nolora(model_path: str, vllm_base_dir: str, out_pt: str) -> None:
    from forensics.trajectory import load_trajectory

    patch_persistent_topk_sort()
    llm = make_llm(model_path, enable_lora=False)
    out = {}
    for L in (2051, 4097):
        traj = load_trajectory(Path(vllm_base_dir) / f"vllm_prefill_T{L}")
        seq = traj.token_ids.tolist()
        mask = traj.response_mask[1:]
        lp1, _ = score_prefill(llm, seq, lora_req=None)
        lp2, _ = score_prefill(llm, seq, lora_req=None)
        out[str(L)] = {"run1": lp1[mask], "run2": lp2[mask]}
    torch.save(out, out_pt)
    print("SAVED vLLM no-LoRA scores ->", out_pt, flush=True)


def cmd_compile_eupdate(out_dir: str, merged_dir: str) -> None:
    from forensics.metrics import compute_logprob_discrepancy, compute_policy_update_fidelity

    out_path = Path(out_dir)
    tr = torch.load(out_path / "trainer_step5_logprobs.pt", weights_only=True)
    vl_lora = torch.load(out_path / "vllm_step5_lora.pt", weights_only=True)
    vl_base = torch.load(out_path / "vllm_step5_base.pt", weights_only=True)
    vl_merged = torch.load(out_path / "vllm_step5_merged.pt", weights_only=True)
    meta = json.loads((out_path / "trainer_step5_meta.json").read_text(encoding="utf-8"))

    if Path(merged_dir).exists():
        shutil.rmtree(merged_dir)

    report = {"trainer_meta": meta, "lengths": {}}
    for L in ("2051", "4097"):
        t_b_h1 = tr["before"][f"{L}_H1"]
        t_b_m1h1 = tr["before"][f"{L}_M1H1"]
        t_a = tr["after"][f"{L}_nat"]

        s_l_0 = vl_lora[L]["zero"]
        s_l_1 = vl_lora[L]["step5_run1"]
        s_l_2 = vl_lora[L]["step5_run2"]

        s_m_0 = vl_base[L]["run1"]
        s_m_1 = vl_merged[L]["run1"]
        s_m_2 = vl_merged[L]["run2"]

        u_tr_h1 = t_a - t_b_h1
        u_tr_m1h1 = t_a - t_b_m1h1
        u_sv_lora = s_l_1 - s_l_0
        u_sv_merged = s_m_1 - s_m_0

        report["lengths"][L] = {
            "vllm_step5_lora_repeat": compute_logprob_discrepancy(s_l_1, s_l_2).to_dict(),
            "vllm_step5_merged_repeat": compute_logprob_discrepancy(s_m_1, s_m_2).to_dict(),
            "vllm_merged_vs_lora_at_step5": compute_logprob_discrepancy(s_l_1, s_m_1).to_dict(),
            "mean_u_train_H1": float(u_tr_h1.mean()),
            "mean_u_train_M1H1": float(u_tr_m1h1.mean()),
            "mean_u_serve_lora": float(u_sv_lora.mean()),
            "mean_u_serve_merged": float(u_sv_merged.mean()),
            "e_update_dynamic_lora_vs_H1": compute_policy_update_fidelity(t_b_h1, t_a, s_l_0, s_l_1).to_dict(),
            "e_update_dynamic_lora_vs_M1H1": compute_policy_update_fidelity(t_b_m1h1, t_a, s_l_0, s_l_1).to_dict(),
            "e_update_merged_bf16_vs_H1": compute_policy_update_fidelity(t_b_h1, t_a, s_m_0, s_m_1).to_dict(),
            "e_update_merged_bf16_vs_M1H1": compute_policy_update_fidelity(t_b_m1h1, t_a, s_m_0, s_m_1).to_dict(),
            "e_update_merged_vs_dynamic_serve": compute_policy_update_fidelity(s_l_0, s_l_1, s_m_0, s_m_1).to_dict(),
        }

    out_json = out_path / "e_update_step5_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("WROTE:", out_json)
    for L in ("2051", "4097"):
        r = report["lengths"][L]
        e_l = r["e_update_dynamic_lora_vs_H1"]
        e_m = r["e_update_merged_bf16_vs_H1"]
        e_m2 = r["e_update_merged_bf16_vs_M1H1"]
        print(
            f"L={L}: u_tr={r['mean_u_train_H1']:+.4f} u_lora={r['mean_u_serve_lora']:+.4f} u_mrg={r['mean_u_serve_merged']:+.4f} | "
            f"lora_rep_max={r['vllm_step5_lora_repeat']['max_abs_delta']:.6f} mrg_rep_max={r['vllm_step5_merged_repeat']['max_abs_delta']:.6f} | "
            f"E_upd(lora_vs_H1)={e_l['e_update']:.4f} cos={e_l['update_cosine']:.4f} | "
            f"E_upd(mrg_vs_H1)={e_m['e_update']:.4f} cos={e_m['update_cosine']:.4f} | "
            f"E_upd(mrg_vs_M1H1)={e_m2['e_update']:.4f} cos={e_m2['update_cosine']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "trainer":
        cmd_trainer_step5(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif cmd == "vllm_lora":
        cmd_score_vllm_lora(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
    elif cmd == "vllm_nolora":
        cmd_score_vllm_nolora(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "compile":
        cmd_compile_eupdate(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(f"Unknown cmd: {cmd}")
