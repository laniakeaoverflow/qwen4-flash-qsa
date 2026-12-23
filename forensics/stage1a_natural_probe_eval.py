"""Evaluate trained Stage-1A paired RLOO arms on natural-entropy disjoint T=4097 rollout probes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from forensics.metrics import compute_logprob_discrepancy, compute_policy_update_fidelity
from forensics.replay import QWEN4_SUFFIX_START
from forensics.stage0_rootcause_proofs import make_llm
from forensics.stage1a_kernel_suite import (
    patch_vllm_lora_reduction_mode,
    patch_vllm_qsa_canonical_sort,
)
from forensics.trajectory import load_trajectory
from forensics.vllm_h200_capture import _score_fixed_sequence


def cmd_vllm_score(model_path: str, zero_lora: str, exp1_dir: str, exp2_dir: str, out_pt: str) -> None:
    from vllm.lora.request import LoRARequest

    patch_vllm_qsa_canonical_sort(enable=True)
    patch_vllm_lora_reduction_mode("kernel")
    llm = make_llm(model_path, enable_lora=True, max_model_len=8192)
    req_zero = LoRARequest("zero_base", 1, zero_lora)

    probes = []
    for p_idx in (4, 5, 6, 7):
        tr = load_trajectory(Path(exp1_dir) / "T4097" / f"p{p_idx}_rollout")
        probes.append((f"wt4k_p{p_idx}", tr))

    def _score_all(req):
        out = {}
        for pid, tr in probes:
            lp, _, _ = _score_fixed_sequence(llm, tr.token_ids.tolist(), lora_request=req)
            out[pid] = lp[tr.response_mask].detach().cpu()
        return out

    scores = {"zero_run1": _score_all(req_zero), "zero_run2": _score_all(req_zero), "tags": {}}
    rid = 2
    for tag in ("lr2em05_s1", "lr5em05_s3"):
        scores["tags"][tag] = {}
        for arm in ("null_lr0", "H", "M", "HM", "HMQ"):
            adir = str(Path(exp2_dir) / f"adapters_{tag}" / arm)
            req = LoRARequest(f"{tag}_{arm}", rid, adir)
            rid += 1
            scores["tags"][tag][arm] = _score_all(req)
            print(f"[vllm_nat_probe] scored {tag}/{arm}", flush=True)
    torch.save(scores, out_pt)
    print("SAVED:", out_pt)


def cmd_trainer_and_compile(
    snapshot_dir: str, exp1_dir: str, exp2_dir: str, vllm_pt: str, out_json: str
) -> None:
    from engine.model import (
        MoERouteContext,
        QSA_ONLY_LORA_TARGET_SUFFIXES,
        get_fla_delta_fn,
        load_suffix_model_with_fp32_lora,
    )
    from engine.suffix import run_r9_stack_logprobs_and_routes
    from peft.tuners.lora.layer import Linear as LoraLinear

    vllm_sc = torch.load(vllm_pt, weights_only=True)
    probes = []
    for p_idx in (4, 5, 6, 7):
        tr = load_trajectory(Path(exp1_dir) / "T4097" / f"p{p_idx}_rollout")
        hf = torch.load(Path(exp1_dir) / "T4097" / f"p{p_idx}_hf_h15.pt", map_location="cpu", weights_only=True)["h15"]
        probes.append((f"wt4k_p{p_idx}", tr, hf))

    route_ctx = MoERouteContext(capture=False)
    model, _, _ = load_suffix_model_with_fp32_lora(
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

    def _load_adapter_weights(adapter_path: Path) -> None:
        sd = load_file(str(adapter_path / "adapter_model.safetensors"))
        with torch.no_grad():
            for full_name, mod in model.named_modules():
                if isinstance(mod, LoraLinear):
                    ak = mod.active_adapters[0]
                    clean = full_name.removeprefix("base_model.model.")
                    ka = f"base_model.model.{clean}.lora_A.weight"
                    kb = f"base_model.model.{clean}.lora_B.weight"
                    mod.lora_A[ak].weight.copy_(
                        sd[ka].to(device=mod.lora_A[ak].weight.device, dtype=mod.lora_A[ak].weight.dtype)
                    )
                    mod.lora_B[ak].weight.copy_(
                        sd[kb].to(device=mod.lora_B[ak].weight.device, dtype=mod.lora_B[ak].weight.dtype)
                    )

    def _score_trainer_natural() -> dict[str, torch.Tensor]:
        route_ctx.reset_all()
        route_ctx.capture = False
        route_ctx.replay_routes = {}
        out = {}
        for pid, tr, hf in probes:
            pos_g = tr.positions.unsqueeze(0).to("cuda")
            dummy = torch.empty((1, tr.seq_len, 1), device="cuda", dtype=torch.bfloat16)
            cos_g, sin_g = active_lm.rotary_emb(dummy, pos_g)
            del dummy
            res = run_r9_stack_logprobs_and_routes(
                layers,
                layer_indices,
                active_lm.hyper_connection_mixer,
                lm_head,
                hf,
                cos_g,
                sin_g,
                tr.token_ids,
                delta_fn=delta_fn,
                response_mask=tr.response_mask,
                replay_topg=None,
                moe_route_ctx=route_ctx,
                capture_qsa_routes=False,
            )
            out[pid] = res["logprobs"][tr.response_mask].detach().cpu()
        return out

    _load_adapter_weights(Path(exp2_dir) / "adapters_lr2em05_s1" / "null_lr0")
    t_zero = _score_trainer_natural()
    pids = [pid for pid, _, _ in probes]
    tb_cat = torch.cat([t_zero[p] for p in pids])
    sb1_cat = torch.cat([vllm_sc["zero_run1"][p] for p in pids])
    sb2_cat = torch.cat([vllm_sc["zero_run2"][p] for p in pids])

    report = {
        "n_probe_tokens": int(tb_cat.numel()),
        "probe_source": "4 disjoint natural-entropy on-policy T=4097 rollout trajectories (512 tokens)",
        "serve_zero_repeat_floor": compute_logprob_discrepancy(sb1_cat, sb2_cat).to_dict(),
        "tags": {},
    }
    for tag in ("lr2em05_s1", "lr5em05_s3"):
        zero_sd = load_file(str(Path(exp2_dir) / f"adapters_{tag}/null_lr0/adapter_model.safetensors"))
        deltas = {}
        tag_arms = {}
        for arm in ("null_lr0", "H", "M", "HM", "HMQ"):
            adir = Path(exp2_dir) / f"adapters_{tag}" / arm
            _load_adapter_weights(adir)
            t_after = _score_trainer_natural()
            ta_cat = torch.cat([t_after[p] for p in pids])
            sa_cat = torch.cat([vllm_sc["tags"][tag][arm][p] for p in pids])
            sd = load_file(str(adir / "adapter_model.safetensors"))
            vec = torch.cat([(sd[k].float() - zero_sd[k].float()).reshape(-1) for k in sorted(sd.keys())])
            deltas[arm] = vec
            fidel = compute_policy_update_fidelity(tb_cat, ta_cat, sb1_cat, sa_cat).to_dict()
            ut = ta_cat - tb_cat
            us = sa_cat - sb1_cat
            tag_arms[arm] = {
                "param_delta_l2": float(vec.norm().item()),
                "u_train_median_abs": float(ut.abs().median().item()),
                "u_serve_median_abs": float(us.abs().median().item()),
                "e_update_metrics": fidel,
            }
            print(
                f"[nat {tag}] {arm:8s} | dth={vec.norm().item():.5f} | "
                f"||u_tr||={fidel['train_update_norm']:.4f} ||u_sv||={fidel['serve_update_norm']:.4f} | "
                f"abs_err={fidel['abs_error_l2']:.4f} | E_upd={fidel['e_update']:.4f} "
                f"cos={fidel['cosine_similarity']:+.4f} sign={fidel['sign_agreement_rate']:.3f}",
                flush=True,
            )
        pw = {}
        for a1 in ("H", "M", "HM", "HMQ"):
            pw[a1] = {}
            for a2 in ("H", "M", "HM", "HMQ"):
                v1, v2 = deltas[a1], deltas[a2]
                pw[a1][a2] = {
                    "cosine": round(float(torch.dot(v1, v2) / (v1.norm() * v2.norm() + 1e-12)), 6),
                    "rel_l2": round(float((v1 - v2).norm() / (v1.norm() + 1e-12)), 6),
                }
        report["tags"][tag] = {"arms": tag_arms, "param_delta_pairwise": pw}

    Path(out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("WROTE:", out_json)


if __name__ == "__main__":
    if sys.argv[1] == "vllm":
        cmd_vllm_score(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
    else:
        cmd_trainer_and_compile(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
