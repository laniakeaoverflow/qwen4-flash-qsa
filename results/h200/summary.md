# Verified Public Benchmark Summary

- **Host**: `NVIDIA H200` (139.8 GiB VRAM), Host RAM `2015.51 GiB`, CUDA `13.2`
- **Commit**: `v0.1.0` (dirty=False) | PyTorch `2.14.0+cu132` | Triton `3.8.0` | FLA `0.6.1`

## Single-H200 Public Training Benchmark (WikiText-103, Upper 24 Layers L16-L39)

| Context tokens | Supervised targets | Prefix build | Median update | Context tok/s | Peak GPU GiB | Prefetch | D2H wait / H2D copy | Label |
|---:|---:|---:|---:|---:|---:|:---:|---:|---|
| 16,384 | 16,383 | 2.5 s | 3.15 s | 5,193.0 | 52.63 | off | 0.00s / 0.00s | `steady_state` |
| 131,072 | 131,071 | 5.8 s | 23.38 s | 5,606.6 | 85.60 | on | 0.00s / 0.44s | `steady_state` |
| 432,821 | 432,820 | 20.2 s | 89.77 s | 4,821.3 | 102.54 | on | 0.00s / 3.17s | `steady_state` |
| 842,635 | 842,634 | 45.6 s | 197.05 s | 4,276.3 | 130.95 | off | 0.00s / 2.50s | `steady_state` |

*One-time setup*: L16-L39 load `70.94 s`, pinned pool (138.0 GiB) init `85.88 s`.

## MoE Expert Combine Repeatability (20 Repeats)

| Combine mode | Fwd median (ms) | Fwd differing elems (%) | Fwd max abs drift | Rel L2 vs FP64 | Bwd dH differing elems (%) |
|---|---:|---:|---:|---:|---:|
| `bf16_index_add` | 2.112 | 12.6646% | 0.005859 | 0.003651 | 13.2659% |
| `fp32_index_add` | 2.532 | 0.0000% | 0.000000 | 0.001663 | 13.1697% |
| `bijection_fp32` | 2.088 | 0.0000% | 0.000000 | 0.001663 | 12.8039% |

