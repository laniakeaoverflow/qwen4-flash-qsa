# Qwen4 Flash-QSA

**Direct-gather Triton sparse attention and single-H200 extreme-context (`16K–842K`) FP32-LoRA training for `Qwen4-35B-A3B`.**

`Qwen4-35B-A3B` · BF16 base · FP32 LoRA · Frozen `L0–L15` prefix cache · Trainable `L16–L39` suffix · Verified on `1× NVIDIA H200` (`52` CPU unit tests + `30` H200 GPU gates)

[Triton Kernel](flash_qsa/triton_flash_qsa.py) · [Mathematical Contract](docs/kernel-contract.md) · [Engineering Report (`v0.1.0`)](docs/engineering-report.md) · [Train–Inference Fidelity (`v0.2.0`)](docs/stage1a-causal-report.md) · [H200 Artifacts](results/) · [Tests](tests/) · [Reproduce](repro.sh)

---

This repository provides a standalone, zero-dependency **Direct-Gather Triton forward and backward kernel** for Qwen Sparse Attention (`QSA`) with FP32 online softmax and `relaxed` FP32 `dK`/`dV` atomic accumulation, integrated into a single-H200 extreme-context training engine for `Qwen/Qwen4-35B-A3B`. By caching the frozen lower 16 decoder layers in a separate process (with CPU-resident `40.96 GB` PLE lookup and `64K` overlapping chunked PLE) and training FP32 LoRA adapters across the upper 24 layers (`L16–L39`), a **single 141 GB H200** sustains **`4,276 tok/s` steady-state at `842,635` densely supervised tokens** (`130.95 GiB` peak allocated VRAM, zero OOM).

All benchmarks and correctness gates below were verified directly on a single `NVIDIA H200` (`139.8 GiB` usable HBM3e, `PyTorch 2.14.0+cu132`, `Triton 3.8.0`, `Transformers 5.27.0`, `FLA 0.6.1`) using **100% public, hash-pinned inputs**: official `Qwen/Qwen4-35B-A3B` weights (`c93e56b8`) and deterministic `Salesforce/wikitext` (`WikiText-103`, `b08601e0`) sequences.

---

## Single-H200 Public Training Benchmark (`L16–L39` FP32-LoRA, Dense WikiText-103)

| Context tokens | Supervised targets | Cold prefix (`L0–L15`) | Median update (`L16–L39`, `n=3`) | Steady-state tok/s | Peak VRAM alloc / res (GiB) | Slots (GPU / Host / Skip) | Prefetch | PCIe D2H / H2D copy (wait) | Loss (`step 1 → 3`) |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| `16,384` | `16,383` | `2.50 s` (`29.3 GiB`) | `3.16 s` | `5,193` | `52.6 / 53.4` | `24 / 0 / 0` | `off` | `0.00s / 0.00s` | `1.806 → 1.790` |
| `131,072` | `131,071` | `5.78 s` (`39.0 GiB`) | `23.38 s` | `5,607` | `85.6 / 111.3` | `14 / 10 / 0` | `on` | `0.40s / 0.44s` (`0.0001s` wait) | `1.846 → 1.831` |
| `432,821` | `432,820` | `20.16 s` (`63.3 GiB`) | `89.77 s` | `4,821` | `102.5 / 138.1` | `4 / 20 / 0` | `on` | `2.58s / 3.17s` (`0.0005s` wait) | `1.812 → 1.799` |
| **`842,635`** | **`842,634`** | **`45.56 s`** (`96.2 GiB`) | **`197.05 s`** | **`4,276`** | **`130.95 / 133.61`** | **`2 / 10 / 12`** | **`off`** | **`2.51s` (`0.00s`) / `2.50s` serialized** | **`1.799 → 1.790`** |

*All runs use `B = 1` contiguous unpadded sequences, FP32 LoRA (`r=32, alpha=64, dropout=0.0`, `150` modules / `23.0M` trainable FP32 params) on `L16–L39`, FP32 AdamW, `1` warmup + `3` measured steps, and 100% finite gradients. One-time process startup: prefix model load `66.51 s`, suffix model load `70.94 s`, `138 GiB` pinned pool init `85.88 s`. At `842,635` tokens, amortizing the `45.56 s` cold prefix build yields `3,473 tok/s` (`N=1`), `4,043 tok/s` (`N=4`), and `4,215 tok/s` (`N=16`) — or `1,809 / 3,189 / 3,940 tok/s` when also amortizing all `223.3 s` of one-time process startup. Full raw JSONL telemetry is checked into [results/h200/metrics.jsonl](results/h200/metrics.jsonl).*

![Single-H200 Extreme-Context Scaling](docs/figures/fig1_extreme_context_scaling.svg)

---

## Operator Microbenchmarks (Single H200, Fwd + Bwd)

### 1. Direct-Gather Triton Flash-QSA vs Union-SDPA (`T = 131,072`, controlled 64-query union expansion $\rho_{64}$)

| Target $\rho_{64}$ (measured mean) | Direct-Gather Triton QSA (`relaxed`) | Union-SDPA (`EFFICIENT_ATTENTION`) | Speedup vs EFFICIENT | Union-SDPA (`CUDNN_ATTENTION`) | Speedup vs CUDNN |
|---:|---:|---:|---:|---:|---:|
| `1` (`1.03`) | **`505.0 ms`** | `6,300.2 ms` | **`12.5×`** | `6,775.9 ms` | **`13.4×`** |
| `4` (`3.93`) | **`512.7 ms`** | `6,719.5 ms` | **`13.1×`** | — | — |
| `12` (`10.98`) | **`573.2 ms`** | `14,329.3 ms` | **`25.0×`** | `9,018.8 ms` | **`15.7×`** |
| `20` (`17.01`) | **`741.9 ms`** | `20,412.2 ms` | **`27.5×`** | — | — |
| `32` (`24.15`) | **`802.3 ms`** | `28,332.4 ms` | **`35.3×`** | `18,083.4 ms` | **`22.5×`** |

*On real public `Qwen4-35B-A3B` `L19` weights over `WikiText-103` (`T = 432,821`, `6,730` 64-query tiles), measured learned route expansion is `mean = 6.55`, `p50 = 6.55`, `p90 = 8.69`, `p99 = 10.61`, `max = 12.79`.*

![Sparse Route Expansion and Latency](docs/figures/fig2_sparse_route_expansion.svg)

### 2. Hopper Atomic Ordering (`acq_rel` vs `relaxed`) & Zero-Copy Layout Parity (`Zipf` routes)

| Length `T` | Direct-QSA `acq_rel` bwd | Direct-QSA `relaxed` bwd | Bwd speedup | Zero-copy `[T, 2, 256]` total | Head-first `[2, T, 256]` total |
|---:|---:|---:|---:|---:|---:|
| `16,384` | `161.89 ms` | **`48.40 ms`** | **`3.34×`** | — | `60.96 ms` |
| `131,072` | `1,571.50 ms` | **`480.90 ms`** | **`3.27×`** | `580.44 ms` | `588.69 ms` |
| `432,821` | `5,663.81 ms` | **`1,761.63 ms`** | **`3.22×`** | `2,151.99 ms` | `2,123.15 ms` |

*Across 30 repeats at `T = 4,097`, FP32 `dK` run-to-run non-associativity is indistinguishable between `acq_rel` (`rel_l2 = 7.52e-7`, `min_cos = 0.99999999999954`) and `relaxed` (`rel_l2 = 8.00e-7`, `min_cos = 0.99999999999949`) while `relaxed` is `3.26×` faster.*

---

## Correctness Gates (`49/49` Passed on H200)

| Verification gate | Scope | Verified H200 Result |
|---|---|---|
| CPU contract, validator, scheduler & FP64 oracle | `19` unit tests (no GPU) | **19/19 PASSED** |
| Independent FP64 oracle (fwd, LSE, bwd `dQ/dK/dV`) | Tiny `T=1..17`, irregular, partial `G_BLK` (`1..512`), empty rows, both layouts | **27/27 kernel GPU tests PASSED (`4.54 s`)** |
| 100-seed causality fuzzing & tail disjointness | Bitwise-zero future `K/V` influence + hostile duplicate/tail indices | **PASS** (exact `0.0` diff) |
| Real large-offset `int64` boundary | Allocated `T = 524,320` straddling `2^31` query element offset | **PASS** |
| Frozen `L0–L15` prefix & `64K` chunked PLE + EOS | Real Qwen4 weights (`L0 GDN`, `L3 QSA T=257/4097`, `65,600`-tok PLE boundary) | **PASS** (`L3 QSA4097 cos=0.999999`, **`64K PLE+EOS max_abs=0.000000`**) |
| 24-layer `L16–L39` autograd & offload parity | Real WikiText-103 `h15` at `T=257` & `T=4,097` (`seg_size=2048`, trailing `T_seg=1`, VRAM churn) | **PASS** (`T=257`: `rel_loss=0.0001%`, `agg_cos=0.999957`; `T=4097`: iso `L19 Flash-QSA dx_cos=0.999808`, `off_vs_gpu=0.999945`, `rel_loss=0.129%`, `24L agg_cos=0.979771`) |

*Full test metrics are recorded in [results/h200/correctness.json](results/h200/correctness.json).*

---

## Standalone Kernel API (`flash_qsa`)

`flash_qsa` has **zero dependency** on Transformers, PEFT, Accelerate, or FLA:

```python
import torch
from flash_qsa import flash_qsa

# q:    [M, 16, 256] contiguous BF16 (or [M, 2, 8, 256])
# k, v: [T,  2, 256] contiguous BF16 (zero-copy token-major) or [2, T, 256] (head-first)
# topg: [M,  K]      contiguous int32, 1 <= K <= 512, -1 padding, unique valid causal IDs
out = flash_qsa(q, k, v, topg, q_offset=0, validate=True)
out.backward(grad_out)
```

For segmented extreme-context loops that accumulate FP32 `dK`/`dV` across query segments, use `triton_flash_qsa_fwd`, `triton_flash_qsa_bwd`, and `triton_flash_qsa_autograd`.

---

## Architecture Overview

```text
Public WikiText-103 token sequence (B = 1, unpadded)
         │
         ▼
┌─────────────────────────────────────────────┐
│ Frozen prefix · L0–L15 (separate process)   │
│ 12 GDN + 4 QSA · CPU 40.96 GB PLE table     │
│ 64K chunked PLE (ov = 16 >= lookback 11)    │
└──────────────────────┬──────────────────────┘
                       │ Cached BF16 boundary [1, T, 8192]
                       ▼
┌─────────────────────────────────────────────┐
│ Trainable suffix · L16–L39 (18 GDN + 6 QSA) │
│ BF16 base · FP32 LoRA (r=32, a=64, drop=0)  │
│ Direct-Gather QSA · GDN-only skip schedule  │
│ 138 GiB pinned pool + CUDA-event telemetry  │
└──────────────────────┬──────────────────────┘
                       │ hyper_connection_mixer + lm_head
                       │ Dense chunked cross-entropy
                       ▼
                FP32 AdamW step
```

## Key Systems Forensics (Summary)

Full measurements, derivations, and all 4 figures are in [docs/engineering-report.md](docs/engineering-report.md):

1. **`IndexBackward0` sink-row trap**: Routing invalid `-1` gather slots to a sink row `T` exhibits the exact same atomic contention as clamping to `0` (`5.300 ms` vs `5.294 ms`, **`5.80×`** slower than spread indices `0.913 ms`).
2. **64-query tile union collapse**: Union-SDPA explodes `12.5×–35.3×` (`EFFICIENT`) / `13.4×–22.5×` (`CUDNN`) as tile union expansion $\rho_{64}$ grows, whereas Direct-Gather Triton QSA stays near-flat (`505 → 802 ms`).
3. **Hopper `relaxed` vs `acq_rel` atomics**: Switching disjoint-lifetime FP32 `dK`/`dV` accumulation from `acq_rel` to `relaxed` gives a **`3.22–3.34×`** backward speedup with unchanged numerical spread.
4. **Host memory & true CUDA-event transfer accounting**: `64K` overlapping chunked PLE avoids a `25.72 GiB` FP32 temp OOM (`max_abs = 0.000000` across EOS boundaries); a flat `138 GiB` pinned pool cuts per-step variable-shape slab slicing to `92 µs`; real CUDA events show `0.0005 s` exposed wait on `264.2 GiB` PCIe traffic at `432K` and honest `2.50 s` serialized H2D (`1.27%` of step) at `842K`.
5. **Silent MoE combine drift & cross-stream lifetimes**: Replacing BF16 `index_add_` (`12.66%` run-to-run element drift!) with atomic-free `bijection_fp32` eliminates forward combine drift (`0.0000%`, `2.2×` lower error vs FP64) while running faster (`2.088 ms` vs `2.112 ms` / `2.532 ms` for `fp32_index_add`). Backward input-gather (`index_select`) scatter still varies (`12.80%`) and is explicitly scoped rather than overstated.

---

## `v0.2.0` Train–Inference Fidelity Forensics (`vLLM ↔ qwen4-flash-qsa`)

In `v0.2.0`, we added cross-engine numerical diagnostics between `vLLM` (`0.1.dev26393+gf247de72b`, `enforce_eager=True`) and our `L16–L39` QSA-only FP32-LoRA suffix trainer on `Qwen/Qwen4-35B-A3B` (full tables, figures, and scope caveats in [docs/stage1a-causal-report.md](docs/stage1a-causal-report.md) and [docs/stage0-findings.md](docs/stage0-findings.md); raw JSONs in [results/stage1a_h200/](results/stage1a_h200/)):

1. **SM90 Repeatability Isolation & Local 2×2 LoRA×QSA Matrix**:
   - On 100 repeats of identical logits (0 cutoff ties), `persistent_topk` keeps `100.0%` set match vs `torch.topk` while ordered match drops from `100%` (`visible ≤ 512`) to `4.24%` (`513`) and `0.000%` (`4096`); permuting identical top-512 sets on frozen `Q, K, V` changes `43.2%` of BF16 outputs in a single QSA layer (`rel_l2 = 0.263%`).
   - Using local monkeypatches on `vLLM 0.1.dev26393` ([`forensics/stage1a_kernel_suite.py`](forensics/stage1a_kernel_suite.py)), combining deterministic LoRA shrink reduction with canonical QSA block sorting drives all 12/12 cells (`{2K, 4K} × {inactive, zero, active_r32}`) to `0.0000` single-shape repeat diff, whereas enabling only one leaves `max|Δ| = 1.683` (`atomic + sortON`) or `4.274` (`kernel + sortOFF`) at `T = 4,097`.
   - *Upstream context*: Upstream `vllm-project/vllm` already merged `--lora-split-k-reduction kernel` (`#70197`) and tracks full sparse-indexer top-k canonicalization with cutoff tie-breaking in open PRs (`#67044`, `#74025`, `#74070`). Our local sort does not handle cutoff ties and is used only as an experimental isolation hook.
2. **8-Arm Static Replay Factorial (`n=8` Prompts, True Decode Rollouts, `T ∈ {4097, 16384}`)**:
   - MoE expert-ID replay (`M`, `192 B/tok`, related to Rollout Routing Replay / R3) beats `L15` hidden-state replay (`H`, `16,384 B/tok`, specific to our suffix trainer) at both `4K` (median K3 `0.01231` vs `0.01415`) and `16K` (`0.00291` vs `0.00923`, vs `Native` `0.04479 / 0.02460`).
   - Combining `HM` (`16,576 B/tok`) reaches median K3 `0.00071` (`4K`) and `0.00061` (`16K`). Replaying QSA sparse block indices (`Q`, `6,144 B/tok`) does not improve parity (`Q-only` is slightly worse than `Native`, and `HMQ` adds no gain over `HM`).
3. **Micro-Step Paired RLOO Diagnostics (16 Rollouts, 1–3 Steps)**:
   - On 4 mixed-reward code-repair problems (`16` rollouts) trained from cloned `B=0` QSA-only suffix LoRA states, toggling MoE replay shifts the parameter update (`cos(Δθ_H, Δθ_HM) = 0.819 / 0.883` vs `cos(Δθ_HM, Δθ_HMQ) = 0.953 / 0.986`). Out-of-domain 512-token WikiText probe `E_update` remained `1.09–1.54` across nonzero arms (`null_lr0 = 0.0000`); see [docs/stage1a-causal-report.md](docs/stage1a-causal-report.md) for denominator caveats and why no causal claim or RL convergence claim is made from this micro-step probe.

---

## Complementary Ecosystem Positioning

| Project | Primary Focus |
|---|---|
| [NVIDIA NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel) (`fa4_qsa`) | Multi-GPU distributed training, context parallelism, FA4 QSA |
| [Unsloth](https://github.com/unslothai/unsloth) | Quantized / GGUF local fine-tuning with auto layer offload |
| **`qwen4-flash-qsa` (this repo)** | Standalone Direct-Gather Triton QSA kernel, single-H200 `432K–842K` suffix engine, and reproducible GPU systems forensics |

---

## Installation & Reproduction

### CPU-only contract & oracle tests (no GPU required)
```bash
pip install -e '.[dev]'
bash repro.sh cpu
```

### Single-H200 NVL (`≥240 GiB` Host RAM, `≥250 GiB` NVMe) full verification
```bash
pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.14.0+cu132
pip install -r requirements-h200.txt
pip install --no-deps -e .

bash repro.sh h200
```

See [docs/engineering-report.md](docs/engineering-report.md) for the full 5-part investigation, [docs/kernel-contract.md](docs/kernel-contract.md) for the exact kernel semantics and Hopper memory-model proof, and [THIRD_PARTY.md](THIRD_PARTY.md) for pinned upstream licenses and attributions.

---

## Citation & Community

If this kernel, single-H200 training engine, or GPU systems analysis helps your long-context post-training or systems work, feel free to **star the repository** or open an issue / PR.

```bibtex
@software{qwen4_flash_qsa_2026,
  title   = {qwen4-flash-qsa: Direct-Gather Triton Flash-QSA and Single-H200 Extreme-Context Training for Qwen4-35B-A3B},
  year    = {2026},
  version = {0.2.0},
  license = {Apache-2.0}
}
```

**Keywords**: `#qwen4` `#qwen4-35b-a3b` `#flash-qsa` `#qwen-sparse-attention` `#sparse-attention` `#triton` `#triton-kernels` `#long-context-training` `#single-gpu` `#h200` `#hopper` `#gated-deltanet` `#fla` `#fp32-lora` `#moe` `#gpu-systems` `#post-training`
