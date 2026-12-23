"""Input contracts and layout/index validation for Qwen4 Direct-Gather Flash-QSA."""
from __future__ import annotations

import torch

NUM_KV_HEADS = 2
GQA_RATIO = 8
NUM_Q_HEADS = NUM_KV_HEADS * GQA_RATIO  # 16
HEAD_DIM = 256
GROUP_SIZE = 4
MAX_GROUPS = 512


def normalize_q_layout(q: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Normalize Q from [M, 16, 256] or [M, 2, 8, 256] to contiguous [M, 2, 8, 256].

    Returns (q_4d, was_3d).
    """
    if q.ndim == 3:
        if q.shape[1] != NUM_Q_HEADS or q.shape[2] != HEAD_DIM:
            raise ValueError(
                f"Expected Q shape [M, {NUM_Q_HEADS}, {HEAD_DIM}] (or [M, {NUM_KV_HEADS}, {GQA_RATIO}, {HEAD_DIM}]), "
                f"got {tuple(q.shape)}"
            )
        if not q.is_contiguous():
            raise ValueError("Q tensor must be contiguous in [M, 16, 256] layout")
        return q.view(q.shape[0], NUM_KV_HEADS, GQA_RATIO, HEAD_DIM), True
    if q.ndim == 4:
        if q.shape[1] != NUM_KV_HEADS or q.shape[2] != GQA_RATIO or q.shape[3] != HEAD_DIM:
            raise ValueError(
                f"Expected Q shape [M, {NUM_KV_HEADS}, {GQA_RATIO}, {HEAD_DIM}], got {tuple(q.shape)}"
            )
        if not q.is_contiguous():
            raise ValueError("Q tensor must be contiguous in [M, 2, 8, 256] layout")
        return q, False
    raise ValueError(f"Expected 3D or 4D Q tensor, got {q.ndim}D with shape {tuple(q.shape)}")


def normalize_kv_layout(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    kv_layout: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Validate and normalize K, V into head-first view [2, T, 256] with ZERO copy.

    Supports ONLY the two dense physical layouts:
      - head_first:  [2, T, 256] contiguous
      - token_major: [T, 2, 256] contiguous (returned as zero-copy .transpose(0, 1) view)

    Non-dense strided views (e.g., slices of a fused QKV projection) are rejected so that
    shared-stride K/V/dK/dV indexing in the Triton kernel is strictly memory-safe.
    """
    if k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"Expected 3D K and V tensors, got K={tuple(k.shape)}, V={tuple(v.shape)}")
    if k.shape != v.shape:
        raise ValueError(f"K and V shapes must match, got K={tuple(k.shape)}, V={tuple(v.shape)}")
    if k.shape[2] != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got K={tuple(k.shape)}")
    if k.stride() != v.stride():
        raise ValueError(f"K and V strides must match exactly, got K={k.stride()}, V={v.stride()}")

    if kv_layout not in ("auto", "head_first", "token_major"):
        raise ValueError(f"kv_layout must be 'auto', 'head_first', or 'token_major', got {kv_layout!r}")

    if kv_layout == "head_first":
        is_hf = True
    elif kv_layout == "token_major":
        is_hf = False
    else:
        # Disambiguate T == 2 cleanly by checking physical contiguity first, defaulting to head_first.
        if k.shape[0] == NUM_KV_HEADS and k.shape[1] != NUM_KV_HEADS:
            is_hf = True
        elif k.shape[1] == NUM_KV_HEADS and k.shape[0] != NUM_KV_HEADS:
            is_hf = False
        elif k.shape[0] == NUM_KV_HEADS and k.shape[1] == NUM_KV_HEADS:
            is_hf = k.is_contiguous()
        else:
            raise ValueError(
                f"Expected K/V shape [{NUM_KV_HEADS}, T, {HEAD_DIM}] or [T, {NUM_KV_HEADS}, {HEAD_DIM}], "
                f"got {tuple(k.shape)}"
            )

    if is_hf:
        if k.shape[0] != NUM_KV_HEADS:
            raise ValueError(f"Expected head_first K/V shape [{NUM_KV_HEADS}, T, {HEAD_DIM}], got {tuple(k.shape)}")
        if not (k.is_contiguous() or k.transpose(0, 1).is_contiguous()):
            raise ValueError(
                f"K/V must use dense [2, T, 256] or [T, 2, 256] physical layout (no fused-QKV gaps); "
                f"got shape={tuple(k.shape)}, stride={k.stride()}"
            )
        return k, v, "head_first"

    if k.shape[1] != NUM_KV_HEADS:
        raise ValueError(f"Expected token_major K/V shape [T, {NUM_KV_HEADS}, {HEAD_DIM}], got {tuple(k.shape)}")
    if not k.is_contiguous():
        raise ValueError(
            f"token_major K/V must be contiguous [T, 2, 256] (no fused-QKV gaps); "
            f"got shape={tuple(k.shape)}, stride={k.stride()}"
        )
    return k.transpose(0, 1), v.transpose(0, 1), "token_major"


def allocate_matching_kv_accumulator(k_hf: torch.Tensor) -> torch.Tensor:
    """Allocate a zeroed FP32 accumulator whose element strides match `k_hf` [2, T, 256] exactly."""
    if k_hf.is_contiguous():
        buf = torch.zeros(k_hf.shape, device=k_hf.device, dtype=torch.float32)
    elif k_hf.transpose(0, 1).is_contiguous():
        T = k_hf.shape[1]
        buf = torch.zeros((T, NUM_KV_HEADS, HEAD_DIM), device=k_hf.device, dtype=torch.float32).transpose(0, 1)
    else:
        raise ValueError(
            f"Unsupported K/V physical layout for FP32 accumulator: shape={tuple(k_hf.shape)}, stride={k_hf.stride()}"
        )
    assert buf.stride() == k_hf.stride(), f"Accumulator stride {buf.stride()} != K stride {k_hf.stride()}"
    return buf


def validate_topg_contract(
    topg: torch.Tensor,
    *,
    n_q: int,
    t_total: int,
    q_offset: int = 0,
    strict_indices: bool = True,
    chunk_rows: int = 16384,
) -> None:
    """Validate QSA top-group tensor shape, dtype, bounds, causality, and per-row uniqueness.

    Contract for local row `i`:
      q_global = q_offset + i
      cg = (q_global + 1) // 4   (number of completed 4-token groups strictly before causal tail)
      Every entry g in topg[i] must be either:
        -1             (padding), or
        0 <= g < cg    and  4 * g + 3 < t_total,
      with NO duplicate nonnegative group IDs in row `i`.
    """
    if topg.ndim != 2:
        raise ValueError(f"Expected 2D topg tensor [M, K], got {tuple(topg.shape)}")
    if topg.shape[0] != n_q:
        raise ValueError(f"topg row count {topg.shape[0]} != query count {n_q}")
    n_groups = int(topg.shape[1])
    if not (1 <= n_groups <= MAX_GROUPS):
        raise ValueError(f"topg group budget K must satisfy 1 <= K <= {MAX_GROUPS}, got {n_groups}")
    if topg.dtype != torch.int32:
        raise ValueError(f"topg dtype must be torch.int32, got {topg.dtype}")
    if not topg.is_contiguous():
        raise ValueError("topg tensor must be contiguous [M, K]")
    if q_offset < 0:
        raise ValueError(f"q_offset must be >= 0, got {q_offset}")
    if t_total < 1:
        raise ValueError(f"Sequence length T must be >= 1, got {t_total}")
    if n_q < 0:
        raise ValueError(f"Query count M must be >= 0, got {n_q}")
    if not strict_indices or n_q == 0:
        return

    max_complete_groups_in_kv = t_total // GROUP_SIZE
    dev = topg.device
    for s in range(0, n_q, chunk_rows):
        e = min(s + chunk_rows, n_q)
        chunk = topg[s:e]

        if bool((chunk < -1).any().item()):
            bad = int(chunk[chunk < -1][0].item())
            raise ValueError(f"Malformed group ID {bad} < -1 in topg[{s}:{e}] (only -1 is valid padding)")

        q_glob = torch.arange(q_offset + s, q_offset + e, device=dev, dtype=torch.int64)
        cg = torch.clamp((q_glob + 1) // GROUP_SIZE, max=max_complete_groups_in_kv).unsqueeze(1)
        chunk_i64 = chunk.to(torch.int64)

        future_or_oob = (chunk_i64 >= 0) & (chunk_i64 >= cg)
        if bool(future_or_oob.any().item()):
            idx = future_or_oob.nonzero(as_tuple=False)[0]
            r, c = int(idx[0].item()), int(idx[1].item())
            bad_g = int(chunk_i64[r, c].item())
            lim = int(cg[r, 0].item())
            raise ValueError(
                f"Out-of-range or non-causal group ID {bad_g} at row {s + r} (q_global={q_offset + s + r}): "
                f"valid completed groups are [0, {lim})"
            )

        if n_groups > 1:
            sorted_g, _ = torch.sort(chunk, dim=1)
            dup = (sorted_g[:, 1:] >= 0) & (sorted_g[:, 1:] == sorted_g[:, :-1])
            if bool(dup.any().item()):
                idx = dup.nonzero(as_tuple=False)[0]
                r, c = int(idx[0].item()), int(idx[1].item())
                dup_g = int(sorted_g[r, c + 1].item())
                raise ValueError(
                    f"Duplicate nonnegative group ID {dup_g} in topg row {s + r} (q_global={q_offset + s + r}); "
                    "QSA contract requires unique nonnegative group IDs per query"
                )


def validate_qsa_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topg: torch.Tensor,
    *,
    q_offset: int = 0,
    kv_layout: str = "auto",
    strict_indices: bool = True,
    allow_fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool, str]:
    """Validate all QSA inputs and return zero-copy normalized views.

    Returns:
      (q_4d [M, 2, 8, 256], k_hf [2, T, 256], v_hf [2, T, 256], q_was_3d, orig_kv_layout)
    """
    if q.device != k.device or q.device != v.device or q.device != topg.device:
        raise ValueError(
            f"All tensors must be on the same device, got Q={q.device}, K={k.device}, V={v.device}, topg={topg.device}"
        )
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(f"Q, K, V dtypes must match, got Q={q.dtype}, K={k.dtype}, V={v.dtype}")
    allowed = (torch.bfloat16, torch.float16, torch.float32, torch.float64) if allow_fp64 else (torch.bfloat16, torch.float16, torch.float32)
    if q.dtype not in allowed:
        raise ValueError(f"Unsupported Q/K/V dtype {q.dtype}")

    q_4d, q_was_3d = normalize_q_layout(q)
    k_hf, v_hf, orig_kv_layout = normalize_kv_layout(k, v, kv_layout=kv_layout)
    validate_topg_contract(
        topg,
        n_q=int(q_4d.shape[0]),
        t_total=int(k_hf.shape[1]),
        q_offset=q_offset,
        strict_indices=strict_indices,
    )
    return q_4d, k_hf, v_hf, q_was_3d, orig_kv_layout
