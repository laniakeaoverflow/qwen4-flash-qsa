from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


def patch_persistent_topk_sort() -> None:
    """Canonicalize warp-race index ordering returned by persistent_topk on sparse rows."""
    import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as qi

    orig_topk = qi._topk

    def _deterministic_topk(
        logits,
        visible_blocks,
        token_topk,
        compress_ratio,
        block_indices,
        topk_workspace,
        topk_backend,
        prefill,
    ):
        orig_topk(
            logits,
            visible_blocks,
            token_topk,
            compress_ratio,
            block_indices,
            topk_workspace,
            topk_backend,
            prefill,
        )
        block_topk = token_topk // compress_ratio
        sparse_mask = visible_blocks > block_topk
        if sparse_mask.any():
            # Sparse rows have zero -1 padding entries; sorting ascending gives canonical order
            # and preserves KV cache locality.
            block_indices[sparse_mask] = block_indices[sparse_mask].sort(dim=-1).values

    qi._topk = _deterministic_topk


def patch_lora_kernel_reduction() -> None:
    """Force deterministic kernel reduction instead of relaxed atomic_add in lora_shrink_op."""
    import vllm.lora.ops.triton_ops.utils as ltu
    import vllm.lora.ops.triton_ops.lora_shrink_op as lso

    ltu.use_lora_kernel_reduction = lambda split_k_reduction="atomic": True
    lso.use_lora_kernel_reduction = lambda split_k_reduction="atomic": True


def make_llm(model_path: str, *, enable_lora: bool = False, max_model_len: int = 32768):
    from vllm import LLM

    kwargs = dict(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=max_model_len,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.85,
        max_num_seqs=8,
        disable_log_stats=True,
        enforce_eager=True,
        language_model_only=True,
        renderer_num_workers=1,
    )
    if enable_lora:
        kwargs.update(enable_lora=True, max_loras=2, max_lora_rank=32)
    return LLM(**kwargs)


def score_prefill(llm, token_ids: list[int], lora_req=None):
    from vllm import SamplingParams

    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)
    kwargs = {"lora_request": lora_req} if lora_req is not None else {}
    t0 = time.perf_counter()
    outs = llm.generate([{"prompt_token_ids": token_ids}], sp, **kwargs)
    dt = time.perf_counter() - t0
    plp = outs[0].prompt_logprobs
    lp = []
    for pos in range(1, len(token_ids)):
        entry = plp[pos]
        tok = token_ids[pos]
        lp.append(float(entry[tok].logprob))
    return torch.tensor(lp, dtype=torch.float32), dt


def gen_and_rescore(llm, prompt_ids: list[int], gen_len: int = 128, lora_req=None):
    from vllm import SamplingParams

    sp_gen = SamplingParams(max_tokens=gen_len, temperature=0.0, logprobs=1)
    kwargs = {"lora_request": lora_req} if lora_req is not None else {}
    t0 = time.perf_counter()
    outs = llm.generate([{"prompt_token_ids": prompt_ids}], sp_gen, **kwargs)
    gen_dt = time.perf_counter() - t0
    seq = outs[0].outputs[0]
    gen_ids = list(seq.token_ids)
    gen_lp = torch.tensor(
        [float(seq.logprobs[i][gen_ids[i]].logprob) for i in range(len(gen_ids))],
        dtype=torch.float32,
    )
    full_ids = prompt_ids + gen_ids
    prefill_lp_full, prefill_dt = score_prefill(llm, full_ids, lora_req=lora_req)
    prefill_lp_comp = prefill_lp_full[len(prompt_ids) - 1 :]
    return gen_ids, gen_lp, prefill_lp_comp, gen_dt, prefill_dt


def cmd_proof1_qsa_sort(model_path: str, cache_dir: str, out_json: str) -> None:
    from forensics.metrics import compute_logprob_discrepancy

    patch_persistent_topk_sort()
    llm = make_llm(model_path, enable_lora=False)
    report: dict = {"fix": "canonical_sort_persistent_topk_sparse_rows", "lengths": {}}

    for L in (2051, 2052, 4097, 16384):
        from forensics.trajectory import load_trajectory; seq = load_trajectory(Path(cache_dir) / f"vllm_prefill_T{L}").token_ids.tolist()
        lp1, dt1 = score_prefill(llm, seq)
        lp2, dt2 = score_prefill(llm, seq)
        rep = compute_logprob_discrepancy(lp1, lp2).to_dict()
        # Also test gen_vs_prefill with 128 greedy tokens at 4097 and 16384
        gvp = None
        if L in (4097, 16384):
            prompt = seq[:-128]
            gen_ids, gen_lp, pf_lp, gen_dt, pf_dt = gen_and_rescore(llm, prompt, gen_len=128)
            gvp = {
                "metrics": compute_logprob_discrepancy(gen_lp, pf_lp).to_dict(),
                "gen_wall_s": gen_dt,
                "prefill_wall_s": pf_dt,
                "n_gen": len(gen_ids),
            }
        # Measure warm 4-rollout batch timing at 4097 (512 tokens each) for Gate 8
        rollout_timing = None
        if L == 4097:
            from vllm import SamplingParams

            prompt_3585 = seq[:3585]
            sp_batch = SamplingParams(n=4, max_tokens=512, temperature=0.8, top_p=0.95, logprobs=1, seed=42)
            t0 = time.perf_counter()
            bout = llm.generate([{"prompt_token_ids": prompt_3585}], sp_batch)
            bdt = time.perf_counter() - t0
            gen_lens = [len(o.token_ids) for o in bout[0].outputs]
            rollout_timing = {
                "prompt_len": len(prompt_3585),
                "n_rollouts": 4,
                "gen_lens": gen_lens,
                "total_gen_tokens": sum(gen_lens),
                "wall_s": bdt,
                "tok_per_s": sum(gen_lens) / max(bdt, 1e-6),
            }
        report["lengths"][str(L)] = {
            "prefill_wall_s": [dt1, dt2],
            "repeat_after_sort_fix": rep,
            "gen_vs_prefill_after_sort_fix": gvp,
            "rollout_4x512_timing": rollout_timing,
        }
        print(f"L={L}: repeat mean={rep['mean_abs_delta']:.6f} max={rep['max_abs_delta']:.6f} K3={rep['sampled_kl_k3']:.6f} bit_mismatch={rep['fp32_bit_mismatch_rate']:.4f}", flush=True)
        if gvp:
            gm = gvp["metrics"]
            print(f"  gen_vs_prefill: mean={gm['mean_abs_delta']:.6f} max={gm['max_abs_delta']:.6f} K3={gm['sampled_kl_k3']:.6f}", flush=True)
        if rollout_timing:
            print(f"  4x512 rollout timing: {rollout_timing}", flush=True)

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2))
    print("WROTE:", out_json)


def cmd_proof2_lora_kernel_red(model_path: str, cache_dir: str, lora_dir: str, out_json: str) -> None:
    from vllm.lora.request import LoRARequest
    from forensics.metrics import compute_logprob_discrepancy

    patch_persistent_topk_sort()
    patch_lora_kernel_reduction()
    llm = make_llm(model_path, enable_lora=True)
    report: dict = {"fix": "lora_shrink_kernel_reduction + persistent_topk_sort", "lengths": {}}
    req_nz = LoRARequest("diag_nz", 1, lora_dir)

    for L in (2051, 4097):
        from forensics.trajectory import load_trajectory; seq = load_trajectory(Path(cache_dir) / f"vllm_prefill_T{L}").token_ids.tolist()
        lp_inact1, _ = score_prefill(llm, seq, lora_req=None)
        lp_inact2, _ = score_prefill(llm, seq, lora_req=None)
        lp_nz1, _ = score_prefill(llm, seq, lora_req=req_nz)
        lp_nz2, _ = score_prefill(llm, seq, lora_req=req_nz)
        rep_inact = compute_logprob_discrepancy(lp_inact1, lp_inact2).to_dict()
        rep_nz = compute_logprob_discrepancy(lp_nz1, lp_nz2).to_dict()
        diff_nz_inact = compute_logprob_discrepancy(lp_inact1, lp_nz1).to_dict()
        report["lengths"][str(L)] = {
            "inactive_repeat": rep_inact,
            "nonzero_lora_repeat": rep_nz,
            "nonzero_vs_inactive": diff_nz_inact,
        }
        print(f"L={L} inactive_repeat max={rep_inact['max_abs_delta']:.6f} | nonzero_repeat max={rep_nz['max_abs_delta']:.6f} K3={rep_nz['sampled_kl_k3']:.6f} | nz_vs_inact mean={diff_nz_inact['mean_abs_delta']:.6f} max={diff_nz_inact['max_abs_delta']:.6f}", flush=True)

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2))
    print("WROTE:", out_json)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "proof1":
        cmd_proof1_qsa_sort(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "proof2":
        cmd_proof2_lora_kernel_red(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        raise SystemExit(f"Unknown cmd: {cmd}")
