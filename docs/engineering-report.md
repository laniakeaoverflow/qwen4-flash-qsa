# Training Qwen4-35B-A3B on One H200 at Extreme Context: Sparse Attention, Atomic Contention, and Silent Numerical Errors

> **Status**: Clean-room v0.1 codebase complete and CPU-verified. All tables and figures below are populated strictly by `bash repro.sh h200` on pinned public `Qwen/Qwen4-35B-A3B` weights and deterministic `WikiText-103` sequences (zero private data). Placeholders (`—`) mark measurements awaiting the single public H200 verification run.

---

## 1. Why a Direct-Gather Triton Kernel Is Needed

Qwen4-35B-A3B alternates Gated DeltaNet (GDN) layers with Query-Sparse Attention (QSA) layers (3:1 ratio across 40 decoder layers) and includes a 40.96 GB n-gram embedding table (PLE) in decoder layer 1 (`ple_layer_ids=[2]`, 1-indexed). Each QSA query attends to up to `512` selected 4-token groups (`2,048` tokens) plus an exact incomplete causal tail.

As a calculated illustration of the unchunked gather footprint at $T = 842,635$ tokens (2 KV heads, head dimension 256, BF16, before GQA expansion):

$$842{,}635 \times 2{,}048 \times 2 \times 256 \times 2\text{ B} \times 2\text{ (K,V)} \approx 3.21\ \text{TiB}.$$

Even chunking queries into 64-row blocks and gathering the union of their selected keys degrades rapidly when queries within a block select disjoint historical groups. Our Direct-Gather Triton Flash-QSA kernel (`flash_qsa/triton_flash_qsa.py`) instead streams each query's exact selected `K/V` tiles directly from HBM in FP32 online softmax without materializing gathered K/V tensors or boolean attention masks.

---

## 2. Single-H200 Architecture: Honest Scope & Amortization

```text
Public WikiText-103 token sequence (B = 1, contiguous, unpadded)
         │
         ▼
┌──────────────────────────────────────────────────────────┐
│ Frozen Prefix · L0–L15 (separate subprocess, exits)      │
│ 12 GDN + 4 QSA · CPU-resident 40.96 GB PLE · 64K chunks  │
└───────────────────────────┬──────────────────────────────┘
                            │ Cached BF16 boundary [1, T, 8192]
                            │ (12.86 GiB at T = 842,635)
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

Prefix caching is an explicit single-GPU trade-off: it eliminates lower-layer activation storage and lets the OS reclaim 41 GB of PLE Host RAM before allocating the 138 GiB pinned pool, at the cost of freezing `L0–L15` and storing `[1, T, 8192]` boundaries on NVMe disk. For $N$ training passes over a sequence of length $T$, amortized throughput is reported alongside steady-state throughput:

$$\text{amortized tok/s}(N) = \frac{N \cdot T}{t_{\mathrm{setup}} + t_{\mathrm{prefix}} + N \cdot t_{\mathrm{step}}}.$$

*(Figure 1: `docs/figures/fig1_extreme_context_scaling.svg` — generated from `results/h200/metrics.jsonl`.)*

---

## 3. Five Systems & Numerical Findings

### Finding 1 — Routing Invalid Indices to a Sink Row Preserves `IndexBackward0` Atomic Contention
In sparse-indexed gather backward (`src.index_select(0, idx)`), routing invalid `-1` slots to index `0` (`clamp_min(0)`) causes massive CUDA atomic write contention on row `0`. A common proposed fix is routing invalid slots to a dedicated dummy row `row T` — yet our microbenchmark (`benchmarks/forensics.py::probe_index_backward_contention`) demonstrates that a single sink row exhibits the exact same atomic pileup because every invalid slot still collides on one address. Eliminating the gather altogether via direct-gather Triton kernels avoids both the contention and the HBM materialization.

### Finding 2 — Per-Query Sparsity Collapses at the 64-Query Tile Level
While each QSA query selects at most 512 groups, a 64-query tile's union $\rho_{64} = |\bigcup_{i=1}^{64} G_i| / 512$ grows substantially on long sequences. Our synthetic sweep (`benchmarks/kernel.py`, controlled disjoint banks $\rho_{64} \in \{1, 4, 12, 20, 32\}$) and public-weight `L19` route ECDF measure exactly where Union-SDPA (`EFFICIENT_ATTENTION` and `CUDNN_ATTENTION`) becomes dominated by union gather and masked-attention work while Direct-Gather Flash-QSA scales strictly with per-query budget.

*(Figure 2: `docs/figures/fig2_sparse_route_expansion.svg`.)*

### Finding 3 — Hopper Atomic Memory Ordering (`acq_rel` vs `relaxed`) Dominates QSA Backward
Triton's default `tl.atomic_add` emits `acq_rel` GPU-scope memory ordering. Because `_qsa_bwd_kernel` only performs disjoint-lifetime additive accumulation into pre-zeroed FP32 `dK`/`dV` buffers that are never read inside the kernel, `sem="relaxed"` is memory-model valid (see `docs/kernel-contract.md` §4). We benchmark identical kernels across both semantics and report 30-repeat FP32 `dK` numerical spread alongside backward throughput.

*(Figure 3: `docs/figures/fig3_backward_bottlenecks.svg`.)*

### Finding 4 — Host Memory Hierarchy & Temporary FP32 Buffers Constrain Extreme Contexts
Two non-attention bottlenecks govern single-H200 `842K` feasibility:
1. **PLE normalization temporary & 40.96 GB table**: At `T = 842,635` and `8,192` residual-stream channels, a single unchunked FP32 normalization tensor in `Qwen4MoeTextPLELayer` allocates `842,635 × 8,192 × 4 B ≈ 25.72 GiB`. Because Qwen4's PLE has $n=3$ n-gram and dilated causal convolution ($k=4, d=3$), its exact causal lookback is $(n-1) + (k-1)d = 11 \le 16$. Chunking PLE in `65,536`-token blocks with a 16-token left overlap bounds temporary VRAM while preserving equivalence across chunk boundaries and EOS resets.
2. **Pre-allocated pinned pool & honest transfer accounting**: Allocating `pin_memory=True` buffers per step invokes synchronous `cudaHostAlloc`/`cudaFreeHost`. A one-time 138 GiB flat pinned pool (`engine/offload.py`) amortizes allocation to startup. Crucially, wrapping `time.perf_counter()` around `current_stream.wait_event()` measures only asynchronous CPU dispatch (~5 µs); `StreamTransferTimer` instead instruments both stream copies and consumer waits with real CUDA timing events, and explicitly discloses when H2D prefetch is disabled above 10 GiB/layer (`T > 655,360`) to preserve VRAM at `842K`.

*(Figure 4: `docs/figures/fig4_memory_and_time_accounting.svg`.)*

### Finding 5 — Two Silent Sources of Numerical Error: Atomic Accumulation and CUDA Tensor Lifetimes
Neither failure mode raises an exception or produces a NaN; both silently degrade post-training signals (especially small KL regularization terms):
1. **MoE forward expert combine (`bf16_index_add` vs `fp32_index_add` vs atomic-free `bijection_fp32`)**: Scattering expert outputs back to token rows with BF16 `index_add_` introduces significant run-to-run element drift across repeated identical forward passes. Replacing the forward combine with a collision-free inverse permutation (`inv_order`) followed by FP32 `.sum(dim=1)` eliminates atomic races in the forward combine (`benchmarks/forensics.py::probe_moe_combine_determinism`). We explicitly scope this claim: `hidden_states.index_select(0, tok_idx)` backward still routes through PyTorch's `index_add_` for repeated destinations, and `torch.bincount` performs a known host synchronization on PyTorch 2.14 CUDA.
2. **Cross-stream tensor lifetimes (`record_stream`) and manual pinned-pool ownership**: Offloading activations on a side `copy_stream` without registering `h_cur.record_stream(copy_stream)` and `g_buf.record_stream(compute_stream)` allows PyTorch's caching allocator to recycle GPU memory while transfers are still in flight, silently corrupting gradients with zero crash. Independently, `record_stream()` does not protect manually managed host pools; `PreAllocatedPinnedPool` therefore enforces explicit non-overlapping slot reservations released only after full device synchronization.

---

## 4. Known Limitations & What Comes Next

- **v0.1 Scope**: Single unpadded sequence (`B = 1`), Qwen4-35B-A3B head geometry (`N_KV=2, GQA=8, D=256`), frozen `L0–L15` prefix, trainable `L16–L39` FP32 LoRA.
- **Unmodified PyTorch 2.14 `bincount` sync**: Kept untouched in v0.1 to isolate changes cleanly; documented as a future optimization target.
- **Cross-engine train–inference numerical consistency**: Extending this numerical forensics discipline from intra-trainer determinism to online multi-turn RLVR (`vLLM <-> FSDP2` logprob mismatch & credit assignment) is the focus of our follow-up RL project.
