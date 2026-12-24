# Stage-1A Train–Inference Fidelity Report (`v0.2.0`): Kernel Isolation, 8-Arm Replay Factorial & Micro-Step RLOO Diagnostics on `Qwen4-35B-A3B`

- **Hardware & Cost**: `1× NVIDIA H200 NVL` (140 GiB HBM3e, SM90, `$3.642/hr`), Stage-1A spend `$9.41` (Stage-0 + Stage-1A combined: `$15.84`).
- **Pinned Stack**: `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, BF16, CPU PLE), `vLLM 0.1.dev26393+gf247de72b` (`enforce_eager=True`), `qwen4-flash-qsa` suffix R9 trainer (`L16..L39`, 24 QSA-only FP32 LoRA modules `r=32, alpha=64`, differentiable MoE router-weight gather in [`engine/model.py`](../engine/model.py)).

---

## Summary of Measurements

Stage-1A resolved the five methodological caveats documented in [Stage-0](stage0-findings.md) and measured three cross-engine behaviors on `Qwen4-35B-A3B`:

1. **SM90 Kernel Repeatability Isolation & Local 2×2 LoRA×QSA Matrix (Exp 0)**:
   - On 100 repeats of identical indexer logit tensors with **zero cutoff ties**, `torch.ops._C.persistent_topk` maintains **100.0% set agreement** with `torch.topk` across all visible block counts, while exact ordered match drops past the sparse threshold: `visible ≤ 512` → `100.0%`, `visible = 513` → `4.24%`, `visible = 1,024` → `0.008%`, `visible = 4,096` → `0.000%`. Both `rows = 64` (`cooperative_topk`) and `rows = 65` (`persistent_topk`) show `0.0%` ordered match with `100.0%` set match.
   - Freezing identical `Q, K, V` tensors (`[4097, 2, 8, 256]`) and permuting only the order of identical top-512 block sets inside Triton Flash-QSA causes `43.2%` BF16 bit mismatch (`rel_l2 = 0.263%`, `max_abs = 0.000977`) inside a single QSA layer (`0.0000` on canonical repeat).
   - A local sync-free ascending sort (`INT32_MAX` sentinel mapping for `-1` padding) eliminates single-shape prefill repeat divergence on these prompts from `max|Δ| = 2.01 / 3.90 / 5.42` (`49.9% / 87.4% / 93.6%` bit mismatch at `4K / 16K / 32K`) down to `0.00000` bitwise identical for `+0.4 ms (+0.29%)` at 4K, `+3.9 ms (+0.77%)` at 16K, and `+4.3 ms (+0.42%)` at 32K.
   - **Important upstream context & scope limits**:
     - Our simple `torch.sort` post-pass only canonicalizes **order**, not **exact cutoff ties** (which matter in real serving). Upstream `vllm-project/vllm` already covers sparse-indexer top-k determinism with lowest-index cutoff tie-breaking across active PRs including `#67044`, `#74025`, and `#74070`, and already merged deterministic LoRA shrink reduction (`--lora-split-k-reduction kernel`) in `#70197` (`#70061`).
     - In our `3 × 3 × 2` LoRA reduction × QSA sort matrix (`atomic / split_k=1 / kernel` × `inactive / zero / active_r32` × `sortOFF / sortON`), reduction modes were toggled via local monkeypatches on `vLLM 0.1.dev26393+gf247de72b` ([`forensics/stage1a_kernel_suite.py`](../forensics/stage1a_kernel_suite.py)). On active rank-32 QSA LoRA at `T = 4,097`, `atomic + sortON` still diverges (`max|Δ| = 1.683`), `kernel + sortOFF` still diverges (`4.274`), and combining both achieves `0.0000` across all 12/12 cells. This provides independent empirical support for the mechanisms behind `#70197` and `#67044`, without claiming direct validation of their combined upstream branches or full batch invariance.
   - Under matched `temperature = 1.0`, decode-vs-prefill discrepancy remains (`K3 = 0.024–0.034`) after QSA index sorting, confirming prefill repeatability and decode-vs-prefill kernel divergence are separate mechanisms.

2. **8-Arm Static Replay Factorial Across 8 Independent Prompts (`n=8`, True Decode Rollouts — Exp 1)**:
   - With `MoERouteContext.step_layer` gathering and renormalizing differentiable softmax router scores at replayed expert IDs, paired rollout comparisons across `{4097, 16384}` show `M < Native` in `16/16` prompt-length pairs and `HM < M` in `16/16` pairs:
     - **`M-only` (`192 B/tok`, zero `h15` transfer)**: beats `H-only` (`16,384 B/tok`) on both mean and median at `4K` (median K3 `0.01231` vs `0.01415`) and `16K` (median K3 `0.00291` vs `0.00923`, mean `0.00491` vs `0.00930`, `ESS = 0.9883`, `0.00%` one-sided TIS clip).
     - **`HM` (`16,576 B/tok`, zero QSA storage)**: reduces cross-engine K3 on true decode rollouts to median `0.00071` (`mean 0.00076 ± 0.00018`, vs Native median `0.04479`) at `4K` and median `0.00061` (`mean 0.00060 ± 0.00018`, vs Native median `0.02460`) at `16K`, matching teacher-forced prefill parity (`0.00077 / 0.00064`).
     - **`Q` (QSA block-index replay, `6,144 B/tok`) does not help**: `Q-only` is slightly worse than `Native` at both `4K` (median `0.06257` vs `0.04479`) and `16K` (`0.02928` vs `0.02460`), and `HMQ` (`22,720 B/tok`) gives no gain over `HM` (`16,576 B/tok`).
   - **Scope**: MoE routing replay is an established technique in MoE RL systems (e.g., Rollout Routing Replay / R3, [arXiv:2510.11370](https://arxiv.org/abs/2510.11370)); this factorial characterizes `Qwen4-35B-A3B` specifically (showing that QSA block-index replay is unnecessary once MoE routes match), and the `H` (`h15`) factor is specific to our frozen-`L0..L15` suffix-trainer design.

3. **Micro-Step Paired Code-Repair RLOO Diagnostics (Exp 2 — Narrow Regime, Inconclusive Probe `E_update`)**:
   - Setup: 4 mixed-reward Python code-repair problems × 4 completions (`16` rollouts total, `seq_len = 3,772–4,847`; 11 zero-variance groups logged and skipped; binary hidden-test sandbox verifier), QSA-only suffix LoRA (`L16..L39`, 24 modules) initialized at `B = 0`, trained from cloned identical initial states for `1` step at `lr = 2e-5` (`||Δθ||_2 = 0.0294`) and `3` steps at `lr = 5e-5` (`||Δθ||_2 = 0.242`).
   - **Direct Parameter-Space Comparison**: On identical rollouts, toggling MoE replay shifts the RLOO parameter update (`cos(Δθ_H, Δθ_HM) = 0.819`, `rel_L2 = 60.0%` at 1 step; `0.883`, `rel_L2 = 48.1%` at 3 steps), whereas adding QSA replay on top of `HM` changes `Δθ` much less (`cos(Δθ_HM, Δθ_HMQ) = 0.953 / 0.986`).
   - **Out-of-Domain Probe `E_update` Observation (No Causal Attribution Claimed)**:
     - The initial 4 reference-solution code probes had a formatting artifact (trailing `\n` after ` ``` ` created 4 `logp ≈ -20` tokens dominating L2 norm). Re-evaluating the same saved adapters out-of-domain on 4 WikiText `T = 4,097` trajectories (`512` tokens) under natural (unreplayed) forward passes in both engines (which start at a baseline static gap of `mean |Δ| = 0.1276`) gives `null_lr0 = 0.0000`, while all nonzero arms yield `E_update = 1.09–1.54` (`cos = -0.15` to `+0.33`).
     - **Important caveats on interpreting `E_update`**:
       1. Letting $r = \|u_{\text{serve}}\|_2 / \|u_{\text{train}}\|_2$, we have $E_{\text{update}}^2 = 1 + r^2 - 2r\cos(u_{\text{train}}, u_{\text{serve}})$; any two small, weakly correlated vectors of similar norm naturally give $E_{\text{update}} \approx \sqrt{2} \approx 1.414$.
       2. Denominator sensitivity affects relative rankings: at `lr = 2e-5`, `HM` has the lowest relative `E_update` (`1.088`) **but the highest absolute L2 error (`3.838`, vs `HMQ 3.243`, `M 3.467`, `H 3.713`)** because its `||u_train||_2 = 3.528` is larger.
       3. Because `B = 0` initialization + 1–3 steps of QSA-only LoRA on 16 code rollouts produces a very small effective functional change `ΔW = BA` on out-of-domain WikiText tokens, these probe numbers are reported as an observed small-step diagnostic only — without claiming a causal mechanism or extrapolating to multi-step online RL learning dynamics.

---

## Visual Evidence

### Figure 1 — Kernel Determinism Isolation, E2E Overhead & Local 2×2 LoRA Matrix
![Stage-1A Exp 0 kernel determinism and overhead](../results/stage1a_h200/figures/fig1_kernel_determinism_and_overhead.png)

### Figure 2 — Corrected 8-Arm Replay Factorial (`n=8`, True Decode Rollouts)
![Stage-1A Exp 1 8-arm replay Pareto frontier](../results/stage1a_h200/figures/fig2_8arm_replay_pareto.png)

### Figure 3 — Cloned Paired Micro-Step RLOO (`Δθ` Matrix & Natural Probe `E_update`)
![Stage-1A Exp 2 paired RLOO parameter cosine and update fidelity](../results/stage1a_h200/figures/fig3_paired_rloo_param_and_update_fidelity.png)

---

## Detailed Quantitative Tables

### Table 1: 8-Arm Replay Factorial on True Autoregressive Decode Rollouts (`n=8` Independent Prompts; `M < Native` 16/16, `HM < M` 16/16)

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

### Table 2: Micro-Step Paired Code-Repair RLOO (`512` Out-of-Domain WikiText `T=4,097` Probe Tokens, Natural Unreplayed Scorers)

| Regime | Arm | `\|\|Δθ\|\|_2` | `cos(Δθ, Δθ_HM)` | `\|\|u_train\|\|_2` | `\|\|u_serve\|\|_2` | `\|\|u_tr - u_sv\|\|_2` | `E_update` | `cos(u_tr, u_sv)` | Sign Agree |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lr=2e-5, 1 step` | `null_lr0` | `0.00000` | — | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `+1.0000` | `100.0%` |
| `lr=2e-5, 1 step` | `H` | `0.02941` | `0.8190` | `2.4965` | `2.6691` | `3.7127` | `1.4872` | `-0.0321` | `50.1%` |
| `lr=2e-5, 1 step` | `M` | `0.02941` | `0.7845` | `2.9244` | `2.7486` | `3.4671` | `1.1855` | `+0.2542` | `52.5%` |
| `lr=2e-5, 1 step` | `HM` | `0.02941` | `1.0000` | `3.5275` | `3.0493` | `3.8376` | `1.0879` | `+0.3261` | `53.9%` |
| `lr=2e-5, 1 step` | `HMQ` | `0.02941` | `0.9532` | `2.4397` | `2.4112` | `3.2425` | `1.3290` | `+0.1064` | `50.7%` |
| `lr=5e-5, 3 steps` | `null_lr0` | `0.00000` | — | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `+1.0000` | `100.0%` |
| `lr=5e-5, 3 steps` | `H` | `0.23542` | `0.8827` | `2.8317` | `2.9216` | `4.3664` | `1.5420` | `-0.1518` | `48.9%` |
| `lr=5e-5, 3 steps` | `M` | `0.24227` | `0.8181` | `2.8627` | `3.5385` | `3.8281` | `1.3372` | `+0.2992` | `52.1%` |
| `lr=5e-5, 3 steps` | `HM` | `0.24177` | `1.0000` | `2.7169` | `3.1689` | `3.8605` | `1.4209` | `+0.1464` | `53.4%` |
| `lr=5e-5, 3 steps` | `HMQ` | `0.24194` | `0.9856` | `2.8836` | `2.8599` | `3.7677` | `1.3066` | `+0.1394` | `51.6%` |

---

## Scope & Limitations (`v0.2.0` Close-Out)

1. **Single-Model, Suffix-LoRA Scope**: All measurements are specific to `Qwen/Qwen4-35B-A3B` (BF16, `enforce_eager=True` in vLLM) paired with our frozen-prefix (`L0..L15`) QSA-only suffix FP32-LoRA trainer (`L16..L39`). Full-model multi-GPU RL trainers do not require `h15` transfer.
2. **Upstream vLLM Status**: LoRA deterministic split-K reduction (`#70197`) is already merged in upstream `vllm-project/vllm`, and sparse-indexer canonical top-k with cutoff tie-breaking is actively covered upstream (`#67044`, `#74025`, `#74070`, etc.). Our local `torch.sort` hook in `forensics/stage1a_kernel_suite.py` is strictly an experimental isolation tool and does not break cutoff ties.
3. **No Downstream RL Convergence Claim**: Exp 2 only tests 1-step and 3-step micro-updates on 16 code-repair rollouts. It demonstrates parameter-update sensitivity to MoE replay and documents raw small-step probe `E_update` behavior, but does not measure multi-step RLVR learning curves or held-out task improvement.
