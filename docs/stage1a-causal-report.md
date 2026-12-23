# Stage-1A Causal Report (`v0.2.0`): Kernel Determinism, 8-Arm Replay Frontier & Paired Verifiable RLOO on `Qwen4-35B-A3B`

- **Hardware & Budget Accounting**:
  - Instance: `1× NVIDIA H200 NVL` (140 GiB HBM3e, SM90, `$3.642/hr`), destroyed immediately after download (`Instances (0)`, `Storage 0`, `$0.00/hr` verified).
  - **Stage-1A Spend**: **`$9.41`** (39% under `$15.50` cap).
  - **Combined Stage-0 + Stage-1A Spend**: `$6.43 + $9.41 = $15.84`, with **`$10.02`** Vast.ai credit remaining (zero top-ups).
- **Pinned Stack**: `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, BF16, CPU PLE), `vLLM 0.1.dev26393+gf247de72b` (`enforce_eager=True`), `qwen4-flash-qsa` suffix R9 trainer (`L16..L39`, 24 QSA-only FP32 LoRA modules `r=32, alpha=64`, fixed differentiable MoE router-weight gather in [`engine/model.py`](../engine/model.py)).

---

## Executive Summary

Stage-1A resolved all five methodological caveats identified in the Stage-0 audit and delivered three clean, reproducible empirical findings on live `Qwen4-35B-A3B` H200 runs:

1. **Upstream-Grade Kernel Isolation & +0.29%–0.77% Determinism Fix (Exp 0)**:
   - On 100 repeats of identical indexer logit tensors with **zero cutoff ties**, `torch.ops._C.persistent_topk` maintains **100.0% set agreement** with `torch.topk` across all visible block counts, but its exact ordered match collapses sharply at the sparse threshold: `visible ≤ 512` → `100.0%`, `visible = 513` → **`4.24%`**, `visible = 1,024` → **`0.008%`**, `visible = 4,096` → **`0.000%`**. Both `rows = 64` (`cooperative_topk`) and `rows = 65` (`persistent_topk`) show `0.0%` ordered match with `100.0%` set match.
   - Freezing identical `Q, K, V` tensors (`[4097, 2, 8, 256]`) and permuting only the order of identical top-512 block sets inside Triton Flash-QSA causes **`43.2%` BF16 bit mismatch (`rel_l2 = 0.263%`, `max_abs = 0.000977`)** inside a single QSA layer (`0.0000` on canonical repeat).
   - A sync-free, CUDA-graph-safe canonical ascending sort (`INT32_MAX` sentinel mapping for `-1` padding) eliminates prefill repeat divergence from **`max|Δ| = 2.01 / 3.90 / 5.42`** (`49.9% / 87.4% / 93.6%` bit mismatch at `4K / 16K / 32K`) down to **`0.00000` bitwise identical** for **`+0.4 ms (+0.29%)` at 4K**, **`+3.9 ms (+0.77%)` at 16K**, and **`+4.3 ms (+0.42%)` at 32K**.
   - A complete **3 × 3 × 2 LoRA reduction × QSA sort matrix** (`atomic / split_k=1 / kernel` × `inactive / zero / active_r32` × `sortOFF / sortON`) demonstrates exact double dissociation: `atomic + sortON` still diverges on active LoRA (`max|Δ| = 1.437` at 2K, `1.683` at 4K); `kernel/split_k_1 + sortOFF` still diverges at 4K (`1.669–4.274`); combining canonical QSA sort with either `kernel` or `split_k=1` LoRA reduction drives **all 12/12 cells to bitwise `0.0000`**.
   - Under matched `temperature = 1.0`, decode-vs-prefill discrepancy remains (`K3 = 0.024–0.034`), confirming canonical QSA ordering resolves prefill repeatability while decode-vs-prefill kernel divergence is a separate mechanism.

2. **Corrected 8-Arm Replay Factorial Across 8 Independent Prompts (`n=8`, True Decode Rollouts, Fixed Differentiable MoE Weight Gather — Exp 1)**:
   - With `MoERouteContext.step_layer` fixed to always gather and renormalize differentiable softmax router scores at replayed expert IDs, **paired rollout comparisons are unanimous across all 16 prompt-length pairs**: **`M < Native` in `16/16` pairs** and **`HM < M` in `16/16` pairs** (`p < 3.1 × 10⁻⁵` two-sided sign test):
     - **Ultra-lean `M-only` (`192 B/tok`, zero `h15` transfer — 85× smaller than `H`)**: strictly beats `H-only` (`16,384 B/tok`) on both mean and median at `4K` (median K3 `0.01231` vs `0.01415`) and `16K` (**median K3 `0.00291` vs `0.00923`**, mean `0.00491` vs `0.00930`, `ESS = 0.9883`, **`0.00%` one-sided TIS clip**).
     - **Near-exact parity `HM` (`16,576 B/tok`, zero QSA storage)**: cuts cross-engine K3 on true decode rollouts to median **`0.00071`** (mean `0.00076 ± 0.00018`, vs Native median `0.04479`; note one `max=2.604` prompt dominates Native's 4K mean `0.3877`) at `4K` and median **`0.00061`** (mean `0.00060 ± 0.00018`, vs Native median `0.02460`) at `16K`, achieving `ESS = 0.9985–0.9988`, `0.00%` TIS1 clip, `0.00s` wall overhead vs `H`, and matching teacher-forced prefill parity (`0.00077 / 0.00064`).
     - **QSA route replay (`6,144 B/tok`) is strictly dominated**: `Q-only` is worse than `Native` at both `4K` (median `0.06257` vs `0.04479`) and `16K` (median `0.02928` vs `0.02460`), and `HMQ` (`22,720 B/tok`) provides zero improvement over `HM` (`16,576 B/tok`).

3. **Critical Negative / Open Research Finding — Static Likelihood Parity Does Not Yet Guarantee Micro-Step Policy-Update Fidelity (`Exp 2`)**:
   - On 4 genuine mixed-reward algorithmic repair problems (`train_14 [0,1,0,0]`, `train_13 [1,1,1,0]`, `train_09 [1,0,1,1]`, `train_12 [1,1,1,0]`; `seq_len = 3,772–4,847`; 11 zero-variance groups logged and skipped; binary hidden-test sandbox verifier), training cloned identical initial LoRA + AdamW states separately reveals a striking disconnect:
     - **Direct Parameter-Space Causal Effect**: Replaying MoE routes on the exact same 16 verifiable rollouts shifts the actual RLOO parameter update `Δθ` substantially — **`cos(Δθ_H, Δθ_HM) = 0.819` (`rel_L2 = 60.0%`)** at 1 step `lr=2e-5` and `0.883` (`rel_L2 = 48.1%`) at 3 steps `lr=5e-5` — whereas adding QSA replay on top of `HM` barely changes `Δθ` (**`cos(Δθ_HM, Δθ_HMQ) = 0.953` / `0.986`**).
     - **Poor Deployed Micro-Step Update Fidelity (`E_update > 1` on Every Nonzero Arm)**: On 512 natural-entropy disjoint `T=4,097` rollout tokens under identical natural before/after scorers, `null_lr0` achieves exact **`0.0000` (`cos = +1.0000`)**. While every MoE-replay arm (`M, HM, HMQ`) improves over `H` (`HM` `E_upd = 1.088 / cos = +0.326` and `M` `1.186 / +0.254` vs `H` `1.487 / -0.032` at `lr=2e-5`), **every nonzero arm still suffers `E_update > 1.0`**! Because `||u|| ≈ 2.5–3.5` stays nearly invariant across an 8× jump in `||Δθ||` (`0.029 → 0.242`), we hypothesize a **discrete MoE router-flip noise floor** on small probe updates — a hypothesis that requires direct causal intervention (testing frozen-route vs natural-route probe scoring and multi-cohort replication) before extrapolating to online RLVR gains.

---

## Visual Evidence

### Figure 1 — Kernel Determinism Isolation, E2E Overhead & 2×2 LoRA Matrix
![Stage-1A Exp 0 kernel determinism and overhead](../results/stage1a_h200/figures/fig1_kernel_determinism_and_overhead.png)

### Figure 2 — Corrected 8-Arm Replay Factorial (`n=8`, True Decode Rollouts)
![Stage-1A Exp 1 8-arm replay Pareto frontier](../results/stage1a_h200/figures/fig2_8arm_replay_pareto.png)

### Figure 3 — Cloned Paired Verifiable RLOO (`Δθ` Matrix & Natural Probe `E_update`)
![Stage-1A Exp 2 paired RLOO parameter cosine and update fidelity](../results/stage1a_h200/figures/fig3_paired_rloo_param_and_update_fidelity.png)

---

## Detailed Quantitative Tables

### Table 1: Corrected 8-Arm Replay Factorial on True Autoregressive Decode Rollouts (`n=8` Independent Prompts; `M < Native` 16/16, `HM < M` 16/16)

| Arm | Total Bytes/tok | `T=4,097` K3 Median (Mean ± SD) | `T=4,097` ESS | `T=4,097` TIS1 (>2×) | `T=16,384` K3 Median (Mean ± SD) | `T=16,384` ESS | `T=16,384` TIS1 (>2×) | `T=16K` Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Native` | `0` | `0.04479` (`0.3877 ± 0.8992`*) | `0.7002` | `1.07%` | `0.02460` (`0.02738 ± 0.01926`) | `0.9245` | `0.39%` | `0.65s` |
| `Q` | `6,144` | `0.06257` (`0.4295 ± 0.9751`) | `0.6540` | `0.88%` | `0.02928` (`0.03140 ± 0.02219`) | `0.9025` | `0.78%` | `0.58s` |
| `H` | `16,384` | `0.01415` (`0.0176 ± 0.0077`) | `0.9535` | `0.49%` | `0.00923` (`0.00930 ± 0.00455`) | `0.9769` | `0.10%` | `0.65s` |
| `HQ` | `22,528` | `0.01639` (`0.0180 ± 0.0094`) | `0.9491` | `0.29%` | `0.01020` (`0.01048 ± 0.00621`) | `0.9725` | `0.20%` | `0.58s` |
| **`M` (no `h15`)** | **`192`** | **`0.01231`** (`0.0140 ± 0.0093`) | **`0.9545`** | **`0.20%`** | **`0.00291`** (`0.00491 ± 0.00420`) | **`0.9883`** | **`0.00%`** | **`0.66s`** |
| `MQ` | `6,336` | `0.01124` (`0.0132 ± 0.0086`) | `0.9604` | `0.20%` | `0.00335` (`0.00516 ± 0.00421`) | `0.9871` | `0.00%` | `0.58s` |
| **`HM`** | **`16,576`** | **`0.00071`** (`0.00076 ± 0.00018`) | **`0.9985`** | **`0.00%`** | **`0.00061`** (`0.00060 ± 0.00018`) | **`0.9988`** | **`0.00%`** | **`0.66s`** |
| `HMQ` | `22,720` | `0.00072` (`0.00075 ± 0.00019`) | `0.9985` | `0.00%` | `0.00072` (`0.00069 ± 0.00024`) | `0.9986` | `0.00%` | `0.58s` |

*\*At `T=4,097`, a single outlier prompt (`max = 2.604`) accounts for 84% of Native's mean; medians are reported first throughout.*

### Table 2: Genuine Paired Verifiable Code-Repair RLOO (`512` Natural-Entropy Disjoint Probe Tokens, Identical Natural Scorers)

| Regime | Arm | `\|\|Δθ\|\|_2` | `cos(Δθ, Δθ_HM)` | `\|\|u_train\|\|_2` | `\|\|u_serve\|\|_2` | `E_update` | `cos(u_tr, u_sv)` | Sign Agree |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `lr=2e-5, 1 step` | `null_lr0` | `0.00000` | — | `0.0000` | `0.0000` | **`0.0000`** | **`+1.0000`** | **`100.0%`** |
| `lr=2e-5, 1 step` | `H` | `0.02941` | `0.8190` | `2.4965` | `2.6691` | `1.4872` | `-0.0321` | `50.1%` |
| `lr=2e-5, 1 step` | **`M`** | `0.02941` | `0.7845` | `2.9244` | `2.7486` | **`1.1855`** | **`+0.2542`** | **`52.5%`** |
| `lr=2e-5, 1 step` | **`HM`** | `0.02941` | `1.0000` | `3.5275` | `3.0493` | **`1.0879`** | **`+0.3261`** | **`53.9%`** |
| `lr=2e-5, 1 step` | `HMQ` | `0.02941` | `0.9532` | `2.4397` | `2.4112` | `1.3290` | `+0.1064` | `50.7%` |
| `lr=5e-5, 3 steps` | `null_lr0` | `0.00000` | — | `0.0000` | `0.0000` | **`0.0000`** | **`+1.0000`** | **`100.0%`** |
| `lr=5e-5, 3 steps` | `H` | `0.23542` | `0.8827` | `2.8317` | `2.9216` | `1.5420` | `-0.1518` | `48.9%` |
| `lr=5e-5, 3 steps` | **`M`** | `0.24227` | `0.8181` | `2.8627` | `3.5385` | **`1.3372`** | **`+0.2992`** | **`52.1%`** |
| `lr=5e-5, 3 steps` | **`HM`** | `0.24177` | `1.0000` | `2.7169` | `3.1689` | **`1.4209`** | **`+0.1464`** | **`53.4%`** |
| `lr=5e-5, 3 steps` | `HMQ` | `0.24194` | `0.9856` | `2.8836` | `2.8599` | **`1.3066`** | **`+0.1394`** | **`51.6%`** |

---

## Honest Limitations & Decision Gate for Optional Stage-1B (`$200` Online RLVR)

1. **Upstream vLLM Contribution Readiness**: Discovery #1 (`sync_free_canonical_sort_block_indices` on SM90 `persistent_topk`/`cooperative_topk`) now has every prerequisite check completed (100-repeat 0-tie proof, frozen-QKV permutation proof, `64/65` & `511/512/513` boundary checks, `+0.29%–0.77%` E2E overhead at `4K/16K/32K`) and is ready to contribute to `vllm-project/vllm#54521` after verifying on current upstream `main`.
2. **Code-Repair Probe Format Lesson**: On the initial 4 reference-solution code probes (`paired_rloo_report_*.json`), appending a trailing `\n` after ` ``` ` created 4 off-distribution `logp ≈ -20` tokens that dominated 99% of `||u||_2` while 590/594 tokens sat at `med_abs = 0.00000`. Evaluating the exact same trained adapters on 512 natural-entropy on-policy `T=4,097` rollout tokens cleanly eliminated that artifact and revealed the discrete MoE router-flip floor (`||u_flip|| ≈ 2.8`).
3. **Recommended Next Priority Order (Ship `v0.2.0` + Upstream PR First; Hold `$200` Top-Up)**:
   1. Publish `v0.2.0` with the reproducible kernel isolation, 2×2 double dissociation, 8-arm corrected replay factorial (`16/16` paired wins), and honest `E_update > 1` negative/open finding.
   2. Contribute the `sync_free_canonical_sort_block_indices` reproducer & scoped fix to `vllm-project/vllm#54521` after verifying on current upstream `main`.
   3. Use the remaining **`$10.02`** Vast.ai balance (~2.7 H200-hours, zero top-up) to replicate Exp 2 across 3 independent cohorts including `Native` and directly test the router-flip floor hypothesis (comparing natural-route vs frozen-route probe evaluation across update norms).
   4. Only after establishing the mechanism behind the `E_update > 1` disconnect, decide whether to fund the `$200` online paired RLVR run (`Native` vs `M` vs `HM`, dropping `Q` and `HMQ` cleanly).
