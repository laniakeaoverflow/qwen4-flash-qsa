# Flash-QSA Kernel Contract

This document specifies the exact mathematical, layout, memory-safety, and numerical contract for `flash_qsa/triton_flash_qsa.py`.

---

## 1. Supported Geometry (Qwen4-35B-A3B Specialization)

| Parameter | Value | Enforcement |
|---|---:|---|
| KV heads (`N_KV`) | `2` | Asserted |
| GQA ratio (`GQA`) | `8` (`16` Q heads total) | Asserted (`BLOCK_M = 16` = 8 real + 8 zero-padded) |
| Head dimension (`D`) | `256` | Asserted |
| Compression group size | `4` tokens / group | Hardcoded |
| Sparse group budget (`K`) | `1 ≤ K ≤ 512` (`≤ 2,048` selected tokens) | Asserted; partial final `G_BLK=8` tiles masked |
| Sequence packing | Single contiguous unpadded sequence (`B = 1`) | v0.1 scope |

---

## 2. Exact Mathematical Definition

For local query row $i \in \{0, \dots, M-1\}$ with global position $q = q_{\mathrm{offset}} + i$ and completed-group count:

$$c = \left\lfloor \frac{q + 1}{4} \right\rfloor,$$

the attended token set $S_q$ over $T$ keys is:

$$S_q = \bigcup_{\substack{g \in G_q \\ 0 \le g < c}} \{4g, 4g+1, 4g+2, 4g+3\} \;\cup\; \{4c, \dots, \min(q, T - 1)\},$$

where the causal tail $\{4c, \dots, q\}$ is **empty** whenever $4c = q + 1$ (i.e., $q \equiv 3 \pmod 4$).

### Reference Boundary Examples

| Global query $q$ | Completed groups available $[0, c)$ | Automatically included tail |
|---:|---|---|
| `0` | None | `[0]` |
| `1` | None | `[0, 1]` |
| `2` | None | `[0, 1, 2]` |
| `3` | `{0}` | Empty |
| `4` | `{0}` | `[4]` |
| `7` | `{0, 1}` | Empty |
| `8` | `{0, 1}` | `[8]` |

### Index & Empty-Row Semantics
- **Padding**: `-1` is the only valid padding sentinel in `topg`.
- **Uniqueness**: Nonnegative group IDs in each row of `topg` must be unique (duplicate IDs double-count keys in softmax and are rejected when `validate=True`).
- **Kernel-level memory safety**: Even with `validate=False`, the Triton kernel rejects any group outside $[0, c)$ before multiplying by `4` or indexing `K/V`, and masks partial final `G_BLK` loads with `slot_ok = (g0 + offs_g) < N_GROUPS`.
- **Empty attention rows** (e.g., all `-1` routes at $q = 3, 7, \dots$ where the tail is empty):
  - Forward defines `O[i] = 0.0`, `LSE[i] = -inf` (avoiding `0/0 = NaN` by replacing `l_i == 0.0` denominator with `1.0` *before* division/log).
  - Backward sets `row_ok = mask_m & (lse != -inf)`, producing exact zero `dQ`, `dK`, `dV` contributions without evaluating `exp(qk - (-inf))`.

---

## 3. Physical Layout & Stride Contract

To avoid a `~1.61 GiB` transpose copy at `T = 842,635` while guaranteeing memory safety for shared `K/V/dK/dV` strides, `flash_qsa` accepts **exactly two dense physical layouts**:

1. **Head-first**: `K, V` contiguous `[2, T, 256]`;
2. **Token-major (zero-copy)**: `K, V` contiguous `[T, 2, 256]` (transposed internally with zero allocation).

Non-dense strided views (such as slices of a fused QKV tensor `fused[:, :2, :]`) are **rejected** by `validate_qsa_inputs`. In `triton_flash_qsa_bwd`, `dK_fp32` and `dV_fp32` MUST have `dtype=torch.float32` and exact element strides matching `K` and `V` (`allocate_matching_kv_accumulator(k_hf)`).

### 64-Bit Pointer Safety
With 16 query heads and `D = 256`, each query row spans 4,096 elements; signed 32-bit element offsets overflow at exactly `524,288` rows (`524,288 × 4,096 = 2^31`). Both kernels widen program IDs (`q_loc`, `h_kv`), loop offsets, and scalar parameters (`tl.cast(Q_OFFSET, tl.int64)`, `tl.cast(T_TOTAL, tl.int64)`) to `tl.int64` before stride multiplication, avoiding Triton 3.8 scalar-specialization failures at `T_TOTAL=1` or `Q_OFFSET=1`.

---

## 4. Relaxed FP32 Atomics (`sem="relaxed"`) Justification

In `_qsa_bwd_kernel`, concurrent query programs accumulate into shared FP32 `dK` and `dV` buffers via `tl.atomic_add(..., sem="relaxed")`.

Why `sem="relaxed"` is memory-model sound here (rather than Triton's default `acq_rel`):
1. `dK_fp32` and `dV_fp32` are zero-initialized strictly before kernel launch.
2. Concurrent programs perform **only** additive atomic RMW updates (`atomic_add`) to those addresses.
3. No program within `_qsa_bwd_kernel` reads from `dK_fp32` or `dV_fp32` to synchronize or consume intermediate values.
4. All subsequent consumers (segment reduction / `K/V` weight backward) execute strictly after kernel completion via CUDA stream ordering or CUDA events.

**Determinism caveat**: Both `acq_rel` and `relaxed` FP32 atomics are hardware-nondeterministic because floating-point addition order varies across thread-block scheduling. `triton_flash_qsa_bwd` explicitly raises `RuntimeError` if `torch.are_deterministic_algorithms_enabled()` is True. Run-to-run numerical spread is measured across 30 repeats at `T = 4,097` and published alongside the benchmark results.
