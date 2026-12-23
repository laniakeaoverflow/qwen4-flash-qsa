# Qwen4 Flash-QSA

**Direct-gather Triton sparse attention and extreme-context LoRA training for `Qwen4-35B-A3B` on a single H200.**

`Qwen4-35B-A3B` · BF16 base · FP32 LoRA · Frozen `L0–L15` prefix cache · Trainable `L16–L39` suffix

[Kernel](flash_qsa/triton_flash_qsa.py) · [Mathematical Contract](docs/kernel-contract.md) · [Tests](tests/) · [Reproduce](repro.sh) · [Engineering Report](docs/engineering-report.md)

---

This repository implements a standalone direct-gather Triton forward and backward kernel for Qwen Sparse Attention (QSA), with FP32 online softmax and relaxed FP32 `dK`/`dV` atomic accumulation. It integrates that kernel into a single-H200 training engine that caches the frozen lower 16 decoder layers (with CPU-resident 40.96 GB PLE lookup and 64K chunked PLE) and trains FP32 LoRA adapters across the upper 24 layers (`L16–L39`). The accompanying benchmarks and engineering report investigate how tile-level sparse route expansion, atomic contention, pinned host memory management, and silent MoE/stream numerical errors affect extreme-context training.

> **Verification status**: Clean-room `v0.1` codebase and CPU contract/oracle tests are ready; dashes (`—`) below are intentional placeholders to be populated strictly by `bash repro.sh h200` on pinned public `Qwen/Qwen4-35B-A3B` weights and deterministic `WikiText-103` sequences.

---

## Single-H200 Public Training Benchmark (`L16–L39` FP32-LoRA)

| Context tokens | Supervised targets | Prefix build (`L0–L15`) | Median update (`L16–L39`) | Context tok/s | Peak GPU GiB | Prefetch | D2H wait / H2D copy |
|---:|---:|---:|---:|---:|---:|:---:|---:|
| 16,384 | — | — | — | — | — | — | — |
| 131,072 | — | — | — | — | — | — | — |
| 432,821 | — | — | — | — | — | — | — |
| **842,635** | — | — | — | — | — | — | — |

*Pinned official `Qwen/Qwen4-35B-A3B` weights (`c93e56b8`) and deterministic `WikiText-103` inputs (`b08601e0`). One contiguous unpadded sequence per update (`B = 1`). Peak GPU memory and steady-state throughput refer to the cached-prefix suffix training stage; one-time setup and prefix construction times are reported separately.*

## Correctness Gates

| Verification gate | Scope | Result |
|---|---|---|
| Independent FP64 oracle (forward + LSE) | Tiny (`T=1..17`), irregular, partial `G_BLK`, empty rows | — *(run `repro.sh kernel`)* |
| Independent FP64 oracle (backward `dQ/dK/dV`) | Randomized VJP, expanded `grad_out`, both dense layouts | — *(run `repro.sh kernel`)* |
| 100-seed causality fuzzing | Bitwise-zero future K/V influence & tail disjointness | — *(run `repro.sh kernel`)* |
| Real large-offset `int64` boundary | Allocated `T = 524,320` straddling `2^31` query offset | — *(run `repro.sh kernel`)* |
| Native HF/PEFT 24-layer training parity | `T = 257` & `T = 4,097` (loss + all active LoRA grads) | — *(run `repro.sh h200`)* |

---

## Standalone Kernel API (`flash_qsa`)

`flash_qsa` has **zero dependency** on Transformers, PEFT, or FLA:

```python
import torch
from flash_qsa import flash_qsa

# q:    [M, 16, 256] contiguous BF16 (or [M, 2, 8, 256])
# k, v: [T,  2, 256] contiguous BF16 (zero-copy token-major) or [2, T, 256] (head-first)
# topg: [M,  K]      contiguous int32, 1 <= K <= 512, -1 padding, unique valid causal IDs
out = flash_qsa(q, k, v, topg, q_offset=0, validate=True)
out.backward(grad_out)
```

For low-level segmented training loops that accumulate FP32 `dK`/`dV` across query segments, use `triton_flash_qsa_fwd`, `triton_flash_qsa_bwd`, and `triton_flash_qsa_autograd`.

---

## Architecture Overview

```text
Public token sequence (B = 1, unpadded)
         │
         ▼
┌─────────────────────────────────────────────┐
│ Frozen prefix · L0–L15 (separate process)   │
│ 12 GDN + 4 QSA · CPU n-gram table           │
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

---

## Complementary Ecosystem Positioning

| Project | Primary Focus |
|---|---|
| [NVIDIA NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel) (`fa4_qsa`) | Multi-GPU distributed training, context parallelism, FA4 QSA |
| [Unsloth](https://github.com/unslothai/unsloth) | Quantized / GGUF local fine-tuning with auto layer offload |
| **`qwen4-flash-qsa` (this repo)** | Standalone Direct-Gather Triton QSA kernel, single-H200 `432K–842K` suffix engine, and reproducible systems forensics |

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

See [docs/engineering-report.md](docs/engineering-report.md) for the full 5-part systems investigation and [THIRD_PARTY.md](THIRD_PARTY.md) for pinned upstream licenses and attributions.
