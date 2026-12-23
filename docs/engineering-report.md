# Training Qwen4-35B-A3B on One H200 at Extreme Context: Sparse Attention, Atomic Contention, and Silent Numerical Errors

> **Verification Record**: Every measurement, table, and figure in this report was produced on a single `NVIDIA H200` (`139.8 GiB` usable HBM3e, `sm_90`, `CUDA 13.2`, `PyTorch 2.14.0+cu132`, `Triton 3.8.0`, `Transformers 5.27.0`, `PEFT 0.22.0`, `FLA 0.6.1`) using pinned official `Qwen/Qwen4-35B-A3B` weights (`c93e56b88723044caa5fb44d752795e41f7a0cc8`) and deterministic `Salesforce/wikitext` (`WikiText-103`, `b08601e0`) sequences. Raw telemetry: [`results/h200/metrics.jsonl`](../results/h200/metrics.jsonl), [`results/h200/manifest.json`](../results/h200/manifest.json), [`results/h200/correctness.json`](../results/h200/correctness.json). All `49/49` automated tests pass.

---

## 1. Why a Direct-Gather Triton Kernel Is Needed

Qwen4-35B-A3B alternates Gated DeltaNet (`GDN`) layers with Query-Sparse Attention (`QSA`) layers (3:1 ratio across 40 decoder layers) and attaches a `40.96 GB` n-gram embedding table (`PLE`, `[160003584, 128]` BF16) to decoder layer 1 (`ple_layer_ids=[2]`, 1-indexed). Each QSA query attends to up to `512` selected 4-token groups (`2,048` tokens) plus an exact incomplete causal tail (`0..3` tokens).

As a calculated illustration of the naive unchunked gather footprint at $T = 842,635$ tokens (2 KV heads, head dimension 256, BF16, before GQA expansion):

$$842{,}635 \times 2{,}048 \times 2 \times 256 \times 2\text{ B} \times 2\text{ (K,V)} \approx 3.21\ \text{TiB}.$$

Chunking queries into 64-row tiles and gathering the **union** of their selected keys (`Union-SDPA`) avoids the 3.21 TiB materialization, but its cost scales linearly with the tile union expansion factor $\rho_{64} = |\bigcup_{i=1}^{64} G_i| / 512$ (both in HBM gather traffic and masked quadratic SDPA work). Our Direct-Gather Triton Flash-QSA kernel ([`flash_qsa/triton_flash_qsa.py`](../flash_qsa/triton_flash_qsa.py)) instead streams each query's exact selected `K/V` tiles directly from HBM in FP32 online softmax (`16` query heads packed into `2` KV heads × `8` GQA heads) without ever materializing gathered `K/V` tensors or boolean attention masks.

---

## 2. Single-H200 Architecture: Honest Scope, Scaling & Amortization

```text
Public WikiText-103 token sequence (B = 1, contiguous, unpadded)
         │
         ▼
┌──────────────────────────────────────────────────────────┐
│ Frozen Prefix · L0–L15 (separate subprocess, exits)      │
│ 12 GDN + 4 QSA · CPU-resident 40.96 GB PLE · 64K chunks  │
└───────────────────────────┬──────────────────────────────┘
                            │ Cached BF16 boundary [1, T, 8192]
                            │ (12.86 GiB at T = 842,635; 13.07 GiB on NVMe)
                            ▼
┌──────────────────────────────────────────────────────────┐
│ Trainable Suffix · L16–L39 (18 GDN + 6 QSA)              │
│ BF16 base weights · FP32 LoRA (r=32, alpha=64, drop=0)   │
│ Direct-Gather Flash-QSA · FLA GDN · 138 GiB pinned pool  │
└───────────────────────────┬──────────────────────────────┘
                            │ hyper_connection_mixer + lm_head
                            │ Memory-efficient dense chunked CE
                            ▼
                     FP32 AdamW update
```

### Verified Public Training Results (`WikiText-103`, Dense Supervision, `n = 3` Steady-State Steps)

| Context `T` | Supervised `n_sup` | Prefix build (`L0–L15`) | Prefix peak VRAM | Suffix median update (`min–max`) | Steady-state tok/s | Suffix peak alloc / res (GiB) | Slots (GPU/Host/Skip) | Prefetch | Loss (`step 1 → 3`) |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `16,384` | `16,383` | `2.50 s` (`0.25 GiB`) | `29.31 GiB` | `3.16 s` (`3.14–3.19 s`) | `5,193.0` | `52.63 / 53.39` | `24 / 0 / 0` | `off` | `1.8060 → 1.7896` |
| `131,072` | `131,071` | `5.78 s` (`2.03 GiB`) | `39.01 GiB` | `23.38 s` (`22.42–25.02 s`) | `5,606.6` | `85.60 / 111.34` | `14 / 10 / 0` | `on` | `1.8462 → 1.8313` |
| `432,821` | `432,820` | `20.16 s` (`6.71 GiB`) | `63.27 GiB` | `89.77 s` (`85.22–90.81 s`) | `4,821.3` | `102.54 / 138.10` | `4 / 20 / 0` | `on` | `1.8124 → 1.7994` |
| **`842,635`** | **`842,634`** | **`45.56 s`** (`13.07 GiB`) | **`96.20 GiB`** | **`197.05 s`** (`188.73–197.38 s`) | **`4,276.3`** | **`130.95 / 133.61`** | **`2 / 10 / 12`** | **`off`** | **`1.7989 → 1.7905`** |

Across a **`51.4×`** increase in sequence length (`16K → 842K`), steady-state throughput retains **82.3%** (`5,193 → 4,276 tok/s`) with **`6.2 GiB`** of headroom under the `139.8 GiB` usable HBM3e ceiling and 100% finite FP32-LoRA gradients.

![Single-H200 Extreme-Context Scaling](figures/fig1_extreme_context_scaling.svg)

### Honest Amortization Accounting

Prefix caching is an explicit single-GPU trade-off: running `L0–L15` in a separate process and exiting lets the OS reclaim 100% of the `40.96 GB` CPU PLE table before the suffix process allocates its `138 GiB` pinned pool, at the cost of freezing `L0–L15` and storing `[1, T, 8192]` boundaries on NVMe disk.

For $N$ training passes over a cached sequence of length $T$, amortized throughput is:

$$\text{amortized tok/s}(N) = \frac{N \cdot T}{t_{\mathrm{setup}} + t_{\mathrm{prefix}} + N \cdot t_{\mathrm{step}}}.$$

Using the measured one-time startup costs ($t_{\mathrm{prefix\_load}} = 66.51\text{ s}$, $t_{\mathrm{suffix\_load}} = 70.94\text{ s}$, $t_{\mathrm{pool\_init}} = 85.88\text{ s} \implies t_{\mathrm{setup}} = 223.33\text{ s}$) and `842,635`-token timings ($t_{\mathrm{prefix}} = 45.56\text{ s}$, $t_{\mathrm{step}} = 197.05\text{ s}$):

| Passes $N$ on `842,635`-tok sequence | Amortized tok/s (prefix + steps, steady server) | Amortized tok/s (full cold start + prefix + steps) |
|---:|---:|---:|
| `1` | `3,473.3 tok/s` | `1,808.5 tok/s` |
| `4` | `4,042.7 tok/s` | `3,188.5 tok/s` |
| `16` | `4,215.4 tok/s` | `3,940.3 tok/s` |
| $\infty$ (steady-state) | **`4,276.3 tok/s`** | **`4,276.3 tok/s`** |

---

## 3. Five Verified Systems & Numerical Findings

### Finding 1 — Routing Invalid Indices to a Sink Row Preserves `IndexBackward0` Atomic Contention

In sparse-indexed gather backward (`src.index_select(0, idx)`), clamping invalid `-1` indices to `0` (`clamp_min(0)`) forces half of all gradient writes to collide on row `0`. A common proposed fix is appending an extra dummy sink row `row T` and routing invalid slots there. Our H200 microbenchmark ([`benchmarks/forensics.py::probe_index_backward_contention`](../benchmarks/forensics.py), `16,384` source rows, `D = 256`, `2,097,152` gather slots, `50%` invalid) proves that a single sink row exhibits the **exact same atomic pileup**:

| Strategy | Forward median (ms) | Backward median (ms) | Backward min–max (ms) | Contention penalty vs spread |
|---|---:|---:|---:|---:|
| `clamp0` (invalid → row `0`) | `1.316` | `5.294` | `5.290–5.301` | **`5.80×`** |
| `sink_row_T` (invalid → row `T`) | `1.316` | `5.300` | `5.292–5.305` | **`5.81×`** |
| `spread_diagnostic` (uniform valid addresses) | `1.316` | `0.913` | `0.911–0.914` | `1.00×` |

Direct-Gather Triton Flash-QSA avoids `index_select` completely: invalid slots (`g < 0` or `g >= comp_groups`) are skipped inside the Triton inner loop with zero memory traffic and zero atomic writes.

---

### Finding 2 — Per-Query Sparsity Collapses at the 64-Query Tile Level

Although each QSA query attends to at most `512` groups (`2,048` tokens), a 64-query tile's union expansion $\rho_{64} = |\bigcup_{i=1}^{64} G_i| / 512$ grows rapidly on real long documents.

On real public `Qwen4-35B-A3B` **`L19`** weights over `WikiText-103` (`T = 432,821`, `6,730` 64-query tiles), we measured:
- `mean = 6.55`, `p50 = 6.55`, `p75 = 7.65`, `p90 = 8.69`, `p95 = 9.32`, **`p99 = 10.61`**, **`max = 12.79`**.

Controlled $\rho_{64}$ sweep at `T = 131,072` (full forward + backward median latency, including union construction, gather, boolean mask, SDPA, and backward scatter for Union-SDPA):

| Target $\rho_{64}$ (measured mean) | Direct-Gather Triton QSA (`relaxed`) | Union-SDPA `EFFICIENT_ATTENTION` | Speedup vs EFFICIENT | Union-SDPA `CUDNN_ATTENTION` | Speedup vs CUDNN |
|---:|---:|---:|---:|---:|---:|
| `1` (`1.03`) | **`505.0 ms`** (`13.32 GiB`) | `6,300.2 ms` (`12.91 GiB`) | **`12.5×`** | `6,775.9 ms` (`12.91 GiB`) | **`13.4×`** |
| `4` (`3.93`) | **`512.7 ms`** (`13.32 GiB`) | `6,719.5 ms` (`13.21 GiB`) | **`13.1×`** | — | — |
| `12` (`10.98`) | **`573.2 ms`** (`13.32 GiB`) | `14,329.3 ms` (`13.99 GiB`) | **`25.0×`** | `9,018.8 ms` (`13.99 GiB`) | **`15.7×`** |
| `20` (`17.01`) | **`741.9 ms`** (`13.32 GiB`) | `20,412.2 ms` (`14.78 GiB`) | **`27.5×`** | — | — |
| `32` (`24.15`) | **`802.3 ms`** (`13.32 GiB`) | `28,332.4 ms` (`15.95 GiB`) | **`35.3×`** | `18,083.4 ms` (`15.95 GiB`) | **`22.5×`** |

Direct-Gather latency rises only `1.59×` across a `32×` increase in tile union size (solely due to L2 cache miss pressure), whereas Union-SDPA scales to `18.1–28.3 s` per layer.

![Sparse Route Expansion and Latency](figures/fig2_sparse_route_expansion.svg)

---

### Finding 3 — Hopper Atomic Memory Ordering (`acq_rel` vs `relaxed`) Dominates QSA Backward

Triton's default `tl.atomic_add` emits GPU-scope `acq_rel` ordering. Because `_qsa_bwd_kernel` performs pure disjoint-lifetime additive accumulation into pre-zeroed FP32 `dK`/`dV` buffers that are never read inside the kernel (synchronization occurs strictly at kernel completion before the next stream op), `sem="relaxed"` is memory-model valid (see [`docs/kernel-contract.md`](kernel-contract.md) §4).

| Length `T` (`Zipf`, `head_first`) | Fwd (ms) | `acq_rel` Bwd (ms) | `relaxed` Bwd (ms) | Bwd Speedup | Zero-copy `[T, 2, 256]` Total (ms) | Head-first `[2, T, 256]` Total (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| `16,384` ($\bar{\rho}_{64}=4.44$) | `12.56` | `161.89` | **`48.40`** | **`3.34×`** | — | `60.96` |
| `131,072` ($\bar{\rho}_{64}=15.38$) | `107.78` | `1,571.50` | **`480.90`** | **`3.27×`** | `580.44` | `588.69` |
| `432,821` ($\bar{\rho}_{64}=21.55$) | `361.52` | `5,663.81` | **`1,761.63`** | **`3.22×`** | `2,151.99` | `2,123.15` |

Across **30 repeats** at `T = 4,097` (hot Zipf groups), FP32 `dK` run-to-run spread is virtually identical:
- `acq_rel`: `5.566 ms`, `max_abs = 2.98e-6`, `rel_l2 = 7.52e-7`, `min_cos = 0.99999999999954`
- `relaxed`: **`1.709 ms`** (`3.26×` faster), `max_abs = 2.86e-6`, `rel_l2 = 8.00e-7`, `min_cos = 0.99999999999949`

Zero-copy token-major `[T, 2, 256]` matches head-first `[2, T, 256]` within `1.4%` (`580.4 vs 588.7 ms` at `131K`; `2,152.0 vs 2,123.1 ms` at `432K`), eliminating `.transpose().contiguous()` copies in external integrations.

![Backward Bottlenecks](figures/fig3_backward_bottlenecks.svg)

---

### Finding 4 — Host Memory Hierarchy, PLE Temporary Explosion & Honest Transfer Accounting

Three non-attention constraints govern `842K` single-H200 feasibility:

1. **40.96 GB CPU PLE & 25.72 GiB FP32 normalization temp**: By default, Accelerate's CPU-offload hook copies the entire `40.96 GB` PLE table back onto GPU during forward (and again on `detach_hook` unless `AlignDevicesHook.original_devices` is rewritten to CPU). Furthermore, an unchunked `Qwen4MoeTextPLELayer` allocates a `25.72 GiB` FP32 `norm_key` tensor at `T = 842,635`. Because Qwen4 PLE has $n=3$ n-gram and dilated causal conv ($k=4, d=3$), its exact causal lookback is $(n-1) + (k-1)d = 11 \le 16$. Chunking in `65,536`-token blocks with `overlap = 16` bounds peak prefix VRAM to `96.20 GiB` at `842K` and achieves **`max_abs = 0.000000`** across the `65,536` boundary even with EOS resets inside the overlap window.
2. **Pre-allocated flat pinned slab (`138 GiB`)**: On H200, cold allocation of `10 × 2.0 GiB` pinned buffers took `8.282 s`, and the first varied-shape step (`+64 MiB/layer`, mimicking variable-length trajectories) triggered a `15.277 s` OS page-lock stall before PyTorch's `CachingHostAllocator` cached the enlarged blocks (`0.000 s` thereafter). Slicing a single pre-allocated `uint8` pinned slab (`12.168 s` one-time init for `21 GiB`; `85.88 s` for `138 GiB`) completes variable-length slot reservation in **`92 µs`** (`0.000092 s`) with deterministic peak Host RSS.
3. **Real CUDA-event transfer telemetry (fixing CPU-dispatch illusion)**: Wrapping `time.perf_counter()` around `compute_stream.wait_event()` measures only asynchronous CPU dispatch (~5 µs). Instrumenting both copy streams and consumer waits with `torch.cuda.Event(enable_timing=True)` reveals true PCIe Gen5 behavior:

| Length `T` | Layer boundary | PCIe traffic / step | Prefetch | D2H copy (wait) | H2D copy (wait) | Exposed transfer % of step |
|---:|---:|---:|:---:|---:|---:|---:|
| `131,072` | `2.00 GiB` | `20.0 GiB × 2` | `on` | `0.402 s` (`0.0000 s`) | `0.442 s` (`0.0001 s`) | `0.0004%` |
| `432,821` | `6.60 GiB` | `132.1 GiB × 2` | `on` | `2.584 s` (`0.0002 s`) | `3.174 s` (`0.0003 s`) | `0.0006%` |
| `842,635` | `12.86 GiB` | `128.6 GiB × 2` | `off` | `2.515 s` (`0.0000 s`) | `2.496 s` (serialized) | **`1.27%`** (`2.50 s / 197.05 s`) |

At `842K` (`12.86 GiB/layer > 10 GiB` threshold), async H2D prefetch is intentionally disabled to save `12.86 GiB` VRAM; the resulting serialized H2D copy adds only `2.50 s` (`1.27%`) at `51.5 GiB/s` PCIe Gen5.

![Memory and Time Accounting](figures/fig4_memory_and_time_accounting.svg)

---

### Finding 5 — Silent Numerical Errors: MoE Combine Races and Cross-Stream Lifetimes

Neither failure mode throws an exception or produces NaNs; both silently corrupt post-training signals (especially small KL regularization terms):

1. **MoE forward expert combine (`8,192` tokens, `H = 2048`, `256` experts, `top_k = 8`, 20 repeats)**:

| Combine mode | Fwd median (ms) | Fwd differing elems (%) | Fwd max abs drift | Fwd rel L2 vs FP64 | Bwd `dH` differing elems (%) |
|---|---:|---:|---:|---:|---:|
| `bf16_index_add` | `2.112` | **`12.6646%`** | `0.005859` | `0.003651` | `13.2659%` |
| `fp32_index_add` | `2.532` | `0.0000%` | `0.000000` | `0.001663` | `13.1697%` |
| **`bijection_fp32` (default)** | **`2.088`** | **`0.0000%`** | **`0.000000`** | **`0.001663`** | `12.8039%` |

Replacing BF16 `index_add_` with a collision-free inverse permutation (`inv_order`) + FP32 `.sum(dim=1)` eliminates forward combine nondeterminism (`12.66% → 0.00%`), cuts FP64 error by **`2.20×`**, and is **faster** than both `bf16_index_add` and `fp32_index_add`. We explicitly scope this claim: backward input-gather (`hidden_states.index_select(0, tok_idx)`) still routes through PyTorch's atomic `index_add_` for repeated token rows (`12.80%` `dH` variation), and `torch.bincount` retains a known implicit host synchronization on PyTorch 2.14 CUDA.

2. **Cross-stream tensor lifetimes & manual host-pool ownership**: Offloading activations on `copy_stream` without `h_cur.record_stream(copy_stream)` and `g_buf.record_stream(compute_stream)` lets PyTorch's caching allocator recycle GPU memory during in-flight DMA transfers. Independently, `record_stream()` does not protect manually sliced host slabs; `PreAllocatedPinnedPool` therefore enforces explicit non-overlapping slot ownership released only after full device synchronization. Verified under deliberate VRAM allocation churn (`tests/test_engine_parity.py`): offload vs all-GPU parity achieves **`agg_cos = 0.999954`** at `T = 257` and **`agg_cos = 0.999945`** at `T = 4,097`.

---

## 4. End-to-End Parity & Known Limitations

- **Verified 24-layer parity on real `WikiText-103` `h15`**:
  - `T = 257`: loss `0.281335` vs `0.281335` (`0.0001%` rel error), aggregate grad cosine **`0.999957`**, worst of 150 active LoRA modules **`0.999861`**.
  - `T = 4,097` (6 sparse Flash-QSA layers, `seg_size = 2048` including trailing `T_seg = 1` segment): isolated `L16` GDN `dx_cos = 0.999716`, isolated `L19` sparse Flash-QSA `dx_cos = 0.999808` (`min_param_cos = 0.999378`), 24-layer offload-vs-GPU `agg_cos = 0.999945`, 24-layer loss `1.832412` vs `1.830049` (`0.129%` rel error), 24-layer aggregate grad cosine `0.979771` (where BF16 rounding between HF SDPA and Triton Flash-QSA flips a small fraction of 256-expert top-8 MoE routers across 24 layers).
- **Explicit v0.1 scope**: `B = 1` unpadded sequence, Qwen4-35B-A3B head geometry (`N_KV = 2, GQA = 8, D = 256`), frozen `L0–L15` prefix, trainable `L16–L39` FP32 LoRA. Full 40-layer training and distributed context parallelism remain outside v0.1 scope (see NeMo AutoModel for multi-GPU CP).
- **What comes next**: Extending this numerical-forensics methodology from single-GPU long-context kernels to cross-engine online multi-turn RLVR (`vLLM <-> FSDP2` train–inference numerical consistency and branching credit assignment).
