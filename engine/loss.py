"""Memory-efficient closed-form chunked cross-entropy + hidden-state gradient for Qwen4.

Eliminates redundant `h_sup` and `dh_sup` full-sequence copies (saving ~6.43 GiB at T=842,635
under dense next-token supervision) while keeping exact global supervised-token normalization
and zero gradients for all unsupervised positions (including the final token `T - 1`).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _compute_ce_chunk_grad(
    h_chunk: torch.Tensor,   # [B_c, H]
    y_chunk: torch.Tensor,   # [B_c] int64
    W: torch.Tensor,         # [V, H]
    grad_scale: float,
) -> tuple[float, torch.Tensor]:
    """Compute FP32 chunk cross-entropy sum and exact closed-form dL/dh_chunk."""
    logits = F.linear(h_chunk, W).float()
    loss_sum = float(F.cross_entropy(logits, y_chunk, reduction="sum").item())
    probs = F.softmax(logits, dim=-1)
    probs.scatter_add_(
        1,
        y_chunk.unsqueeze(1),
        torch.full((y_chunk.shape[0], 1), -1.0, device=probs.device, dtype=torch.float32),
    )
    dz = (probs * grad_scale).to(W.dtype)
    dh_chunk = dz @ W
    del logits, probs, dz
    return loss_sum, dh_chunk


def chunked_cross_entropy_and_dh(
    h_pre_mixer: torch.Tensor,    # [1, T, 8192] (4 residual streams)
    hc_mixer: nn.Module,          # maps [1, seg, 8192] -> ([1, seg, 2048], ...) or [1, seg, 2048]
    lm_head: nn.Module,           # linear [2048 -> V]
    labels: torch.Tensor,         # [T] int64, -100 for ignored targets
    *,
    loss_scale: float = 1.0,
    chunk_toks: int = 2048,
    seg_mixer: int = 32768,
) -> tuple[float, torch.Tensor, int]:
    """Compute exact next-token cross-entropy and `dL/dh_pre_mixer` without materializing [T, V] logits.

    Uses a dense fast path when all `T - 1` next-token targets are supervised (eliminating both
    `index_select` and `index_copy_`), and a chunked sparse path otherwise. Both paths normalize
    every chunk by the global supervised token count `n_sup` so partial trailing chunks (e.g., 906
    tokens at `T = 842,635` with `chunk_toks = 2048`) receive exact weighting.
    """
    if h_pre_mixer.ndim != 3 or h_pre_mixer.shape[0] != 1:
        raise ValueError(f"Expected h_pre_mixer [1, T, 4*H], got {tuple(h_pre_mixer.shape)}")
    T = int(h_pre_mixer.shape[1])
    if labels.ndim != 1 or int(labels.shape[0]) != T:
        raise ValueError(f"Expected labels shape [{T}], got {tuple(labels.shape)}")

    dh_pre = torch.zeros_like(h_pre_mixer)
    if T <= 1:
        return 0.0, dh_pre, 0

    shift_y = labels[1:]
    valid_mask = shift_y != -100
    n_sup = int(valid_mask.sum().item())
    if n_sup == 0:
        return 0.0, dh_pre, 0

    is_dense = n_sup == (T - 1)
    hidden_out_dim = int(lm_head.weight.shape[1])

    def _run_mixer(x_seg: torch.Tensor) -> torch.Tensor:
        out = hc_mixer(x_seg)
        return out[0] if isinstance(out, tuple) else out

    with torch.no_grad():
        h_mixed = torch.empty((T, hidden_out_dim), device=h_pre_mixer.device, dtype=h_pre_mixer.dtype)
        for s in range(0, T, seg_mixer):
            e = min(s + seg_mixer, T)
            h_mixed[s:e].copy_(_run_mixer(h_pre_mixer[:, s:e, :])[0])

        # Unsupervised positions (including final token T - 1) stay strictly zero.
        dh_mixed = torch.zeros_like(h_mixed)
        W = lm_head.weight
        loss_sum = 0.0
        grad_scale = float(loss_scale) / float(n_sup)

        if is_dense:
            for s in range(0, T - 1, chunk_toks):
                e = min(s + chunk_toks, T - 1)
                l_c, dh_c = _compute_ce_chunk_grad(h_mixed[s:e], shift_y[s:e], W, grad_scale)
                loss_sum += l_c
                dh_mixed[s:e].copy_(dh_c)
                del dh_c
        else:
            valid_pos = valid_mask.nonzero(as_tuple=False).squeeze(-1)
            # `nonzero` on a 1D mask produces strictly increasing unique indices.
            for s in range(0, n_sup, chunk_toks):
                e = min(s + chunk_toks, n_sup)
                pos_c = valid_pos[s:e]
                h_c = h_mixed.index_select(0, pos_c)
                y_c = shift_y.index_select(0, pos_c)
                l_c, dh_c = _compute_ce_chunk_grad(h_c, y_c, W, grad_scale)
                loss_sum += l_c
                dh_mixed.index_copy_(0, pos_c, dh_c)
                del h_c, y_c, dh_c

        del h_mixed

    # Backpropagate dh_mixed through hc_mixer in segments
    for s in range(0, T, seg_mixer):
        e = min(s + seg_mixer, T)
        if not bool(dh_mixed[s:e].any().item()):
            continue
        x = h_pre_mixer[:, s:e, :].detach().requires_grad_(True)
        with torch.enable_grad():
            y = _run_mixer(x)[0]
        y.backward(dh_mixed[s:e])
        dh_pre[:, s:e, :].copy_(x.grad)
        del x, y

    del dh_mixed
    return loss_sum / float(n_sup), dh_pre, n_sup
