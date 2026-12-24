# Stage-0 H200 Pilot Findings & Audit: Train–Inference Fidelity on `Qwen4-35B-A3B`

- **Stage-0 Status**: **8 / 8 Stage-0 Engineering Gates PASSED** ([`stage0_gate_report.md`](../results/stage0_h200/stage0_gate_report.md))
- **Follow-Up Status**: All five Stage-0 caveats documented below were resolved in Stage-1A; see [`stage1a-causal-report.md`](stage1a-causal-report.md) for the final `v0.2.0` measurements.
- **Hardware & Cost**: 1× NVIDIA H200 NVL (140 GiB HBM3e, SM90), `$3.662/hr`, **total Stage-0 spend `$6.43`** (64% under `$17.75` cap; instance destroyed immediately after artifact download, `$0.00/hr` verified, `$19.43` credit remaining).
- **Pinned Artifacts**:
  - Model: `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`), BF16 weights, CPU-pinned PLE
  - Serving Engine: `vLLM 0.1.dev26393+gf247de72b` (`vllm/vllm-openai:qwen4`, `torch 2.14.0+cu132`, `triton 3.8.0`, `flashinfer 0.7.6`, `enforce_eager=True`)
  - Training Engine: `qwen4-flash-qsa` suffix R9 trainer (`L16..L39`, 24 QSA-only FP32 LoRA modules, `r=32, alpha=64`, `4.13M` params, `38.96 GiB` VRAM)

---

## Executive Summary

Stage-0 established real single-H200 BF16 serving + suffix training parity diagnostics across `T ∈ {2051, 2052, 4097, 16384}` and uncovered two kernel-level non-determinism mechanisms plus one critical LoRA configuration confound, while also identifying specific methodological limitations that must be corrected before making RL update-fidelity claims:

### Verified Systems & Numerical Findings

1. **Canonical Sparse-Index Ordering Restores Qwen4 QSA Prefill Repeatability on SM90**:
   - Unpatched vLLM exhibits a sharp repeatability phase transition at the exact QSA sparse threshold (`visible_blocks = 512 → 513`, i.e., `T = 2051 → 2052`):
     - `T = 2,051` (dense): `0.000000` bitwise identical across back-to-back prefills.
     - `T = 2,052` (first sparse token): `L19` QSA exact ordered match drops to `0.999513` (1/2,052), `L39` MoE exact set drops to `0.999513`, and `h15` `rel_l2 = 0.013%`.
     - `T = 4,097`: back-to-back prefill repeat diverges to `h15 rel_l2 = 2.75%`, `L19` QSA exact-set `52.9%` (`sym_diff_max = 80`), `L39` MoE exact-set `82.7%`, `max|Δ_t| = 1.81–2.17`, K3 proxy `0.0632`, ESS proxy `0.777`.
     - `T = 16,384`: back-to-back prefill repeat diverges to `h15 rel_l2 = 3.89%`, `L19` QSA exact-set `13.3%` (`sym_diff_max = 398/512`), `L39` MoE exact-set `66.3%`, `max|Δ_t| = 2.56`, K3 proxy `0.0896`, ESS proxy `0.527`.
   - Direct microtest of `torch.ops._C.persistent_topk` (dispatched on SM90 H200 prefill because `flashinfer_gvr2` requires SM100 and `cooperative_topk` requires `rows ≤ 64`): `100.0%` exact set agreement with `torch.topk`, but only `1.32%` ordered agreement across 2,046 sparse rows (`visible_blocks > 512`). Because `QWEN4_EXP_QSA_TRITON` accumulates online softmax in index order, non-canonical index ordering propagates through 40 hybrid MoE/QSA layers (related upstream mechanism documented in `vllm-project/vllm#54521`).
   - Sorting sparse rows ascending (`visible_blocks > block_topk`) restores **`0.000000` bitwise identical repeatability** across `T ∈ {2051, 2052, 4097, 16384}` (4,096/4,096 and 16,383/16,383 tokens exact) on these tie-free prompts. Stage-1A followed up with 100-repeat identical-logit, frozen-QKV permutation, and synchronized timing checks (note: sorting alone does not resolve exact cutoff ties; upstream vLLM tracks full canonicalization with tie-breaking in `#67044` / `#74025` / `#74070`).
2. **Active QSA Linear LoRA Non-Determinism & `--enable-lora` Configuration Confound**:
   - At `T = 2,051` (`0.000000` repeatability floor), toggling `--enable-lora` with **no active adapter** flips `fuse_indexer_projection: true → false`, swaps `Qwen4ExpQSAQKVIndexerLinear`/`MoERunner` for LoRA wrappers, and shifts logprobs by `mean|Δ_t| = 0.1162`, `max = 0.668`, K3 proxy `0.0162` (zero-delta LoRA `B=0` matches inactive LoRA to 17 decimal places). Any dynamic-LoRA comparison must baseline against `lora_enabled_inactive` / `zero_delta`, never `enable_lora=False`.
   - Activating a non-zero rank-32 QSA linear LoRA on the MoE backbone introduced `max|Δ_t| = 0.565` (`mean = 0.075`, K3 proxy `0.00826`) repeat discrepancy under default split-K atomic accumulation in `vllm/lora/ops/triton_ops/lora_shrink_op.py` (upstream context: `vllm#70061` / `PR#70197` / `--lora-split-k-reduction`). Enabling deterministic kernel reduction (`use_lora_kernel_reduction = True`) restored **`0.000000` bitwise repeatability** at both `T = 2,051` and `T = 4,097`.
3. **Delayed-Residual `h15` Capture Contract**:
   - In `vllm/models/qwen4_exp/nvidia/model.py` (L367–406), `layers[16]` fuses layer 15's pending residual inside `attn_hyper_connection.combine_and_mix`. Capturing raw uncombined `hidden_states` omits `9.6%–10.1%` relative L2 (`max_abs = 2.492`). Calling `attn_hyper_connection.combine(...)` in a `with_kwargs=True` pre-hook reduces discrepancy against independent HuggingFace `L0..L15` execution to `cosine = 0.9987` (`rel_l2 = 5.05%`, strictly below the `0.999` threshold so `h15_validation.json` explicitly records `passed: false` against HF; Stage-1A will validate directly against vLLM's own post-combine tensor) and raises `L16` MoE top-8 overlap from `95.75%` to `99.51%`.
4. **BF16 Merge Precision Wall (Norm Ratio & Zeroed-Element Fraction)**:
   - On the 24 QSA suffix LoRA modules (`r=32, alpha=64`), immutable-base `BF16(FP32(W_0) + ΔW)` merging after a 1-step `lr=2e-5` update zeroed **`96.25%`** of updated elements (mean Frobenius norm ratio `||ΔW_real||_F / ||ΔW_int||_F = 34.1%`), whereas a 5-step `lr=1e-4` stress-test update retained **`99.24%`** Frobenius norm ratio (`49.7%` small elements zeroed) while patching only 3/33 safetensors shards in `4.49s`.

### Provisional Findings & Methodological Caveats (To Be Fixed in Stage-1A)

Following a rigorous code-level peer audit, **five Stage-0 methodological limitations** are explicitly documented and fixed (or scheduled for Stage-1A re-execution) before claiming causal RL fidelity gains:

1. **MoE Replay Weight-Gather Bug (FIXED locally in [`engine/model.py`](../engine/model.py))**:
   - During the Stage-0 H200 run, `MoERouteContext.step_layer` replaced expert IDs without recomputing differentiable router weights when `replay_weights` was omitted, potentially pairing replayed expert IDs with native top-K coefficients on tokens whose top-8 set changed.
   - **Fix applied & CPU-tested**: `MoERouteContext.step_layer` now ALWAYS gathers and renormalizes differentiable softmax weights from `router_logits` (or `(hidden_states, gate_mod)`) for replayed expert IDs and fails fast with `ValueError` otherwise.
   - **Status**: Stage-0's provisional prefill-to-trainer K3 proxy reduction (`0.03114 → 0.00100` at 4K; `0.00503 → 0.000868` at 16K) must be re-measured in Stage-1A with this fix enabled across all 8 factorial arms (`Native, H, M, Q, HM, HQ, MQ, HMQ` — including **`M-only`**!).
2. **5-Step Run Was a Constant-Advantage Optimization Stress Test (Not RLOO)**:
   - `stage0_step5_eupdate.py` used hardcoded `advantage = +1.0` on two static sequences with `replay_routes = {}` during backward — proving backward/optimizer/export/merge mechanics (`0.94s` per 2-seq step) and deterministic `0.000000` serving repeatability, **not** RLOO learning.
3. **Asymmetric Pre-Update Scorer Confound in Stage-0 `E_update` Comparison**:
   - Comparing `u_MH = l'_H - l_MH` against `u_H = l'_H - l_H` on the same post-update adapter reflects the pre-update static difference `l_H - l_MH` even at zero updates; additionally, `T = 4,097` mixed a pre-fix route reference with post-fix serving. Consequently, **we make NO claim that MoE replay reduced `E_update` in Stage-0**. Stage-1A Experiment 2 will run genuinely distinct paired optimizer trajectories from cloned initial states on verifiable code-repair LOO rewards (`lr=0` negative control + `lr=2e-5`) scored by identical natural before/after scorers on held-out probes.
4. **Teacher-Forced Prefill Routes vs True Decode Rollout Routes**:
   - Stage-0 cleared the capture buffer after generation and exported teacher-forced prefill traces. Stage-1A will capture and label **true decode rollout routes** separately from prefill routes.
5. **Exact Metric Definitions & Storage Accounting**:
   - Original `T = 16,384` `gen_vs_prefill` (`K3 = 0.0747`) used `temperature = 1.0`, while post-fix `proof1` (`K3 = 0.00974`) used greedy `temperature = 0.0` (different estimands — no `-87%` reduction is claimed).
   - `h15` replay costs `16,384 B/tok` in BF16; total per-token storage is `16,576 B/tok` for `H+M` vs `22,720 B/tok` for `H+M+Q` (`192` vs `6,144 B/tok` is the *marginal route* ratio, which is why testing **`M-only`** in Stage-1A is critical!).
   - K3 and ESS on non-i.i.d. single-sequence diagnostic probes are **discrepancy proxies**, and our symmetric ratio-outlier fraction differs from one-sided TIS clipping.

---

## Visual Summary (Stage-0 Diagnostic Measurements)

### Figure 1 — Sparse Phase Transition & Kernel Repeatability Fixes
![Determinism phase transition and fixes](../results/stage0_h200/figures/fig1_determinism_phase_transition.png)

### Figure 2 — Provisional Prefill-to-Trainer Replay Comparison (Pre-Fix Router Weight Gather; Stage-1A Re-Run Required)
![Provisional 4-axis replay comparison](../results/stage0_h200/figures/fig2_causal_replay_frontier.png)

### Figure 3 — Constant-Advantage Optimization Stress Test & BF16 Merge Precision Wall
![Stress test update alignment and BF16 wall](../results/stage0_h200/figures/fig3_eupdate_and_bf16_precision_wall.png)

---

## Completed Follow-Up: Stage-1A (`v0.2.0`)

All three planned Stage-1A follow-ups (kernel isolation & 3×3×2 LoRA×QSA matrix, corrected 8-arm decode-rollout replay factorial, and paired micro-step code-repair RLOO diagnostics) were executed on 1×H200 for `$9.41` and are reported with full scope caveats in [`stage1a-causal-report.md`](stage1a-causal-report.md).
