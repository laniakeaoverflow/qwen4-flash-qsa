"""Independent FP64 PyTorch reference oracle for Qwen4 QSA (Query-Sparse Attention).

Deliberately does NOT share any index-expansion logic with `triton_flash_qsa.py`.
For each local query row i (global position q = q_offset + i):
  c = (q + 1) // 4
  S_q = union_{g in G_q, 0 <= g < c} {4g, 4g+1, 4g+2, 4g+3}  U  {4c, ..., min(q, T-1)}
  (where the second interval is empty when 4c == q + 1).

When S_q is empty (e.g., all -1 routes at q = 3, 7, ...), defines:
  O[i] = 0.0, LSE[i] = -inf, and zero gradient contribution.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch

from .validate import GQA_RATIO, GROUP_SIZE, HEAD_DIM, NUM_KV_HEADS, validate_qsa_inputs


def selected_tokens_for_query(
    group_ids: Iterable[int],
    q_global: int,
    t_total: int,
) -> list[int]:
    """Pure-Python reference set S_q matching the QSA mathematical contract."""
    cg = (q_global + 1) // GROUP_SIZE
    max_group_tok = min(cg * GROUP_SIZE, t_total)

    toks: set[int] = set()
    for raw_g in group_ids:
        g = int(raw_g)
        if 0 <= g < cg:
            base = g * GROUP_SIZE
            for off in range(GROUP_SIZE):
                t = base + off
                if t < max_group_tok:
                    toks.add(t)

    tail_start = cg * GROUP_SIZE
    tail_end = min(q_global + 1, t_total)
    for t in range(tail_start, tail_end):
        toks.add(t)

    return sorted(toks)


def reference_qsa_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topg: torch.Tensor,
    *,
    q_offset: int = 0,
    kv_layout: str = "auto",
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 PyTorch autograd oracle for small/medium sequences.

    Inputs may be BF16/FP16/FP32; values are promoted to FP64 before attention so kernel
    arithmetic error is measured separately from BF16 input quantization.

    Returns:
      (out_fp64 [same shape as q], lse_fp64 [M, 2, 8] or [M, 16] matching q_was_3d)
    """
    q_4d, k_hf, v_hf, q_was_3d, _ = validate_qsa_inputs(
        q, k, v, topg, q_offset=q_offset, kv_layout=kv_layout, strict_indices=validate, allow_fp64=True
    )
    n_q = int(q_4d.shape[0])
    t_total = int(k_hf.shape[1])
    dev = q_4d.device

    q64 = q_4d.to(torch.float64)
    k64 = k_hf.to(torch.float64)
    v64 = v_hf.to(torch.float64)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    topg_cpu = topg.detach().to("cpu").tolist()

    out_rows: list[torch.Tensor] = []
    lse_rows: list[torch.Tensor] = []

    for i in range(n_q):
        q_glob = q_offset + i
        toks = selected_tokens_for_query(topg_cpu[i], q_glob, t_total)
        if not toks:
            out_rows.append(torch.zeros((NUM_KV_HEADS, GQA_RATIO, HEAD_DIM), device=dev, dtype=torch.float64))
            lse_rows.append(torch.full((NUM_KV_HEADS, GQA_RATIO), -float("inf"), device=dev, dtype=torch.float64))
            continue

        idx = torch.tensor(toks, device=dev, dtype=torch.long)
        # k_sel, v_sel: [2, S, 256]
        k_sel = k64.index_select(1, idx)
        v_sel = v64.index_select(1, idx)
        # q_row: [2, 8, 256]
        q_row = q64[i]
        # scores: [2, 8, S]
        scores = torch.matmul(q_row, k_sel.transpose(-1, -2)) * scale
        lse_row = torch.logsumexp(scores, dim=-1)  # [2, 8]
        probs = torch.softmax(scores, dim=-1)      # [2, 8, S]
        out_row = torch.matmul(probs, v_sel)       # [2, 8, 256]
        out_rows.append(out_row)
        lse_rows.append(lse_row)

    if n_q == 0:
        out_4d = torch.empty((0, NUM_KV_HEADS, GQA_RATIO, HEAD_DIM), device=dev, dtype=torch.float64)
        lse_3d = torch.empty((0, NUM_KV_HEADS, GQA_RATIO), device=dev, dtype=torch.float64)
    else:
        out_4d = torch.stack(out_rows, dim=0)
        lse_3d = torch.stack(lse_rows, dim=0)

    if q_was_3d:
        return out_4d.reshape(n_q, NUM_KV_HEADS * GQA_RATIO, HEAD_DIM), lse_3d.reshape(n_q, NUM_KV_HEADS * GQA_RATIO)
    return out_4d, lse_3d


@torch.no_grad()
def reference_qsa_sampled_rows_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topg: torch.Tensor,
    row_indices: list[int],
    *,
    q_offset: int = 0,
    kv_layout: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 forward oracle evaluated on selected local query rows (safe at T = 842K)."""
    q_4d, k_hf, v_hf, q_was_3d, _ = validate_qsa_inputs(
        q, k, v, topg, q_offset=q_offset, kv_layout=kv_layout, strict_indices=False, allow_fp64=True
    )
    t_total = int(k_hf.shape[1])
    dev = q_4d.device
    scale = 1.0 / math.sqrt(HEAD_DIM)

    out_rows: list[torch.Tensor] = []
    lse_rows: list[torch.Tensor] = []
    for i in row_indices:
        q_glob = q_offset + int(i)
        g_list = topg[i].detach().to("cpu").tolist()
        toks = selected_tokens_for_query(g_list, q_glob, t_total)
        if not toks:
            out_rows.append(torch.zeros((NUM_KV_HEADS, GQA_RATIO, HEAD_DIM), device=dev, dtype=torch.float64))
            lse_rows.append(torch.full((NUM_KV_HEADS, GQA_RATIO), -float("inf"), device=dev, dtype=torch.float64))
            continue
        idx = torch.tensor(toks, device=dev, dtype=torch.long)
        q_row = q_4d[i].to(torch.float64)
        k_sel = k_hf.index_select(1, idx).to(torch.float64)
        v_sel = v_hf.index_select(1, idx).to(torch.float64)
        scores = torch.matmul(q_row, k_sel.transpose(-1, -2)) * scale
        lse_rows.append(torch.logsumexp(scores, dim=-1))
        out_rows.append(torch.matmul(torch.softmax(scores, dim=-1), v_sel))

    out_4d = torch.stack(out_rows, dim=0)
    lse_3d = torch.stack(lse_rows, dim=0)
    if q_was_3d:
        return out_4d.reshape(len(row_indices), NUM_KV_HEADS * GQA_RATIO, HEAD_DIM), lse_3d.reshape(
            len(row_indices), NUM_KV_HEADS * GQA_RATIO
        )
    return out_4d, lse_3d
