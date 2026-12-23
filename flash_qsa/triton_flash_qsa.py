"""Direct-Gather Triton Flash-QSA Kernel (Forward + Backward) for Qwen4-35B-A3B.

Zero HBM materialization of gathered K/V, zero boolean mask bias, exact incomplete causal tail,
FP32 online softmax, and FP32 atomic dK/dV accumulation (`sem="relaxed"` by default, or `"acq_rel"`).

Hardened guarantees:
  - Uses `tl.cast(scalar, tl.int64)` (never `scalar.to(...)`) so Triton 3.8 scalar specialization
    at `T_TOTAL=1`, `Q_OFFSET=1`, or `N_Q=1` compiles cleanly.
  - Masks partial final group blocks (`g0 + offs_g < N_GROUPS`) and skips completely invalid tiles.
  - Pre-guards denominators and `m_ij` before division/`exp` so empty rows (`all -1` with empty tail)
    deterministically yield `O=0`, `LSE=-inf`, and zero backward gradient without `0/0` or `exp(+inf)`.
  - Enforces strict shared-stride equality across K, V, dK, dV for the two dense physical layouts:
    head-first `[2, T, 256]` and zero-copy token-major `[T, 2, 256]`.
  - Rejects `torch.are_deterministic_algorithms_enabled()` in backward because FP32 atomic
    accumulation order is hardware-nondeterministic.
"""
from __future__ import annotations

import math
from typing import Literal

import torch

from .validate import (
    GQA_RATIO,
    HEAD_DIM,
    NUM_KV_HEADS,
    allocate_matching_kv_accumulator,
    validate_qsa_inputs,
)

AtomicSem = Literal["relaxed", "acq_rel"]

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _qsa_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, TopG_ptr, O_ptr, LSE_ptr,
        N_Q, Q_OFFSET, T_TOTAL, scale,
        stride_qt, stride_qkv, stride_qh, stride_qd,
        stride_kv_h, stride_kv_t, stride_kv_d,
        stride_gt, stride_gg,
        stride_ot, stride_okv, stride_oh, stride_od,
        stride_lt, stride_lkv, stride_lh,
        N_GROUPS: tl.constexpr,   # 1..512
        G_BLK: tl.constexpr,      # 8 -> BLOCK_N = 32
        HEAD_DIM_C: tl.constexpr, # 256
        BLOCK_M: tl.constexpr,    # 16 (8 real GQA heads + 8 zero-padded)
    ):
        q_loc_i32 = tl.program_id(0)
        h_kv_i32 = tl.program_id(1)
        if q_loc_i32 >= N_Q:
            return

        q_loc = q_loc_i32.to(tl.int64)
        h_kv = h_kv_i32.to(tl.int64)
        t_total = tl.cast(T_TOTAL, tl.int64)
        q_global = tl.cast(Q_OFFSET, tl.int64) + q_loc
        cg = (q_global + 1) // 4
        causal_group_end = tl.minimum(cg * 4, t_total)

        offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM_C).to(tl.int64)
        mask_m = offs_m < 8

        q_ptrs = (
            Q_ptr
            + q_loc * stride_qt
            + h_kv * stride_qkv
            + offs_m[:, None] * stride_qh
            + offs_d[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM_C], dtype=tl.float32)

        kv_base = h_kv * stride_kv_h
        g_base = TopG_ptr + q_loc * stride_gt
        offs_g = tl.arange(0, G_BLK).to(tl.int64)
        offs_sub = tl.arange(0, 4).to(tl.int64)

        for g0 in range(0, N_GROUPS, G_BLK):
            slots = g0 + offs_g
            slot_ok = slots < N_GROUPS
            g_ids = tl.load(g_base + slots * stride_gg, mask=slot_ok, other=-1).to(tl.int64)
            group_ok = slot_ok & (g_ids >= 0) & (g_ids < cg)

            if tl.max(group_ok.to(tl.int32), axis=0) > 0:
                safe_gid = tl.where(group_ok, g_ids, 0)
                tok = tl.reshape(safe_gid[:, None] * 4 + offs_sub[None, :], [G_BLK * 4])
                tok_ok = tl.reshape(group_ok[:, None] & (offs_sub[None, :] >= 0), [G_BLK * 4])
                valid = tok_ok & (tok < causal_group_end) & (tok < t_total)
                safe_tok = tl.where(valid, tok, 0)

                kv_ptrs = kv_base + safe_tok[:, None] * stride_kv_t + offs_d[None, :] * stride_kv_d
                k = tl.load(K_ptr + kv_ptrs, mask=valid[:, None], other=0.0)
                v = tl.load(V_ptr + kv_ptrs, mask=valid[:, None], other=0.0)

                qk = tl.dot(q, tl.trans(k)) * scale
                qk = tl.where(valid[None, :] & mask_m[:, None], qk, -float("inf"))

                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                safe_m_ij = tl.where(m_ij == -float("inf"), 0.0, m_ij)
                alpha = tl.where(m_ij == -float("inf"), 1.0, tl.exp(m_i - safe_m_ij))
                log_p = tl.where(valid[None, :] & mask_m[:, None], qk - safe_m_ij[:, None], -float("inf"))
                p = tl.exp(log_p)

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                m_i = m_ij

        # Exact causal tail in incomplete group cg = (q_global + 1) // 4
        offs_tail = tl.arange(0, 16).to(tl.int64)
        tail_tok = cg * 4 + offs_tail
        tail_valid = (offs_tail < 3) & (tail_tok <= q_global) & (tail_tok < t_total)
        if tl.max(tail_valid.to(tl.int32), axis=0) > 0:
            safe_tail = tl.where(tail_valid, tail_tok, 0)
            kv_ptrs = kv_base + safe_tail[:, None] * stride_kv_t + offs_d[None, :] * stride_kv_d
            kt = tl.load(K_ptr + kv_ptrs, mask=tail_valid[:, None], other=0.0)
            vt = tl.load(V_ptr + kv_ptrs, mask=tail_valid[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(kt)) * scale
            qk = tl.where(tail_valid[None, :] & mask_m[:, None], qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m_ij = tl.where(m_ij == -float("inf"), 0.0, m_ij)
            alpha = tl.where(m_ij == -float("inf"), 1.0, tl.exp(m_i - safe_m_ij))
            log_p = tl.where(tail_valid[None, :] & mask_m[:, None], qk - safe_m_ij[:, None], -float("inf"))
            p = tl.exp(log_p)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
            m_i = m_ij

        # Guard denominator BEFORE division/log (tl.where evaluates both operands eagerly).
        empty = l_i == 0.0
        den = tl.where(empty, 1.0, l_i)
        out = acc / den[:, None]
        lse = m_i + tl.log(den)

        o_ptrs = (
            O_ptr
            + q_loc * stride_ot
            + h_kv * stride_okv
            + offs_m[:, None] * stride_oh
            + offs_d[None, :] * stride_od
        )
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty), mask=mask_m[:, None])
        l_ptrs = LSE_ptr + q_loc * stride_lt + h_kv * stride_lkv + offs_m * stride_lh
        tl.store(l_ptrs, lse, mask=mask_m)

    @triton.jit
    def _qsa_bwd_kernel(
        Q_ptr, K_ptr, V_ptr, TopG_ptr, O_ptr, LSE_ptr, dO_ptr,
        dQ_ptr, dK_ptr, dV_ptr,
        N_Q, Q_OFFSET, T_TOTAL, scale,
        stride_qt, stride_qkv, stride_qh, stride_qd,
        stride_kv_h, stride_kv_t, stride_kv_d,
        stride_gt, stride_gg,
        stride_lt, stride_lkv, stride_lh,
        N_GROUPS: tl.constexpr,
        G_BLK: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ATOMIC_SEM: tl.constexpr,  # "relaxed" or "acq_rel"
    ):
        q_loc_i32 = tl.program_id(0)
        h_kv_i32 = tl.program_id(1)
        if q_loc_i32 >= N_Q:
            return

        q_loc = q_loc_i32.to(tl.int64)
        h_kv = h_kv_i32.to(tl.int64)
        t_total = tl.cast(T_TOTAL, tl.int64)
        q_global = tl.cast(Q_OFFSET, tl.int64) + q_loc
        cg = (q_global + 1) // 4
        causal_group_end = tl.minimum(cg * 4, t_total)

        offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM_C).to(tl.int64)
        mask_m = offs_m < 8

        q_off = (
            q_loc * stride_qt
            + h_kv * stride_qkv
            + offs_m[:, None] * stride_qh
            + offs_d[None, :] * stride_qd
        )
        q = tl.load(Q_ptr + q_off, mask=mask_m[:, None], other=0.0)
        o = tl.load(O_ptr + q_off, mask=mask_m[:, None], other=0.0)
        do = tl.load(dO_ptr + q_off, mask=mask_m[:, None], other=0.0)
        lse = tl.load(
            LSE_ptr + q_loc * stride_lt + h_kv * stride_lkv + offs_m * stride_lh,
            mask=mask_m,
            other=-float("inf"),
        )

        row_ok = mask_m & (lse != -float("inf"))
        safe_lse = tl.where(row_ok, lse, 0.0)

        delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
        dq = tl.zeros([BLOCK_M, HEAD_DIM_C], dtype=tl.float32)

        kv_base = h_kv * stride_kv_h
        g_base = TopG_ptr + q_loc * stride_gt
        offs_g = tl.arange(0, G_BLK).to(tl.int64)
        offs_sub = tl.arange(0, 4).to(tl.int64)

        for g0 in range(0, N_GROUPS, G_BLK):
            slots = g0 + offs_g
            slot_ok = slots < N_GROUPS
            g_ids = tl.load(g_base + slots * stride_gg, mask=slot_ok, other=-1).to(tl.int64)
            group_ok = slot_ok & (g_ids >= 0) & (g_ids < cg)

            if tl.max(group_ok.to(tl.int32), axis=0) > 0:
                safe_gid = tl.where(group_ok, g_ids, 0)
                tok = tl.reshape(safe_gid[:, None] * 4 + offs_sub[None, :], [G_BLK * 4])
                tok_ok = tl.reshape(group_ok[:, None] & (offs_sub[None, :] >= 0), [G_BLK * 4])
                valid = tok_ok & (tok < causal_group_end) & (tok < t_total)
                safe_tok = tl.where(valid, tok, 0)

                kv_ptrs = kv_base + safe_tok[:, None] * stride_kv_t + offs_d[None, :] * stride_kv_d
                k = tl.load(K_ptr + kv_ptrs, mask=valid[:, None], other=0.0)
                v = tl.load(V_ptr + kv_ptrs, mask=valid[:, None], other=0.0)

                qk = tl.dot(q, tl.trans(k)) * scale
                keep = valid[None, :] & row_ok[:, None]
                log_p = tl.where(keep, qk - safe_lse[:, None], -float("inf"))
                p = tl.exp(log_p)

                dv_tile = tl.dot(tl.trans(p.to(do.dtype)), do)
                dp = tl.dot(do, tl.trans(v))
                ds_s = (p * (dp - delta[:, None]) * scale).to(q.dtype)

                dq += tl.dot(ds_s, k)
                dk_tile = tl.dot(tl.trans(ds_s), q)

                tl.atomic_add(dK_ptr + kv_ptrs, dk_tile, mask=valid[:, None], sem=ATOMIC_SEM)
                tl.atomic_add(dV_ptr + kv_ptrs, dv_tile, mask=valid[:, None], sem=ATOMIC_SEM)

        offs_tail = tl.arange(0, 16).to(tl.int64)
        tail_tok = cg * 4 + offs_tail
        tail_valid = (offs_tail < 3) & (tail_tok <= q_global) & (tail_tok < t_total)
        if tl.max(tail_valid.to(tl.int32), axis=0) > 0:
            safe_tail = tl.where(tail_valid, tail_tok, 0)
            kv_ptrs = kv_base + safe_tail[:, None] * stride_kv_t + offs_d[None, :] * stride_kv_d
            kt = tl.load(K_ptr + kv_ptrs, mask=tail_valid[:, None], other=0.0)
            vt = tl.load(V_ptr + kv_ptrs, mask=tail_valid[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(kt)) * scale
            keep = tail_valid[None, :] & row_ok[:, None]
            log_p = tl.where(keep, qk - safe_lse[:, None], -float("inf"))
            p = tl.exp(log_p)

            dv_t = tl.dot(tl.trans(p.to(do.dtype)), do)
            dp = tl.dot(do, tl.trans(vt))
            ds_s = (p * (dp - delta[:, None]) * scale).to(q.dtype)

            dq += tl.dot(ds_s, kt)
            dk_t = tl.dot(tl.trans(ds_s), q)

            tl.atomic_add(dK_ptr + kv_ptrs, dk_t, mask=tail_valid[:, None], sem=ATOMIC_SEM)
            tl.atomic_add(dV_ptr + kv_ptrs, dv_t, mask=tail_valid[:, None], sem=ATOMIC_SEM)

        tl.store(dQ_ptr + q_off, dq.to(dQ_ptr.dtype.element_ty), mask=mask_m[:, None])


def _require_triton_cuda(t: torch.Tensor) -> None:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not installed; Triton Flash-QSA requires a CUDA environment with Triton.")
    if not t.is_cuda:
        raise ValueError(f"Triton Flash-QSA requires CUDA tensors, got device={t.device}")


def _check_atomic_sem(atomic_sem: AtomicSem) -> str:
    if atomic_sem not in ("relaxed", "acq_rel"):
        raise ValueError(f"atomic_sem must be 'relaxed' or 'acq_rel', got {atomic_sem!r}")
    return atomic_sem


def triton_flash_qsa_fwd(
    Q_seg: torch.Tensor,     # [n_q, 2, 8, 256] (or [n_q, 16, 256]) contiguous
    K_all: torch.Tensor,     # [2, T_total, 256] or [T_total, 2, 256] dense
    V_all: torch.Tensor,     # same layout & stride as K_all
    topg_seg: torch.Tensor,  # [n_q, K] int32 contiguous, 1 <= K <= 512
    *,
    q_offset: int = 0,
    g_blk: int = 8,
    kv_layout: str = "auto",
    validate: bool = False,
    check_lse_finite: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Low-level Direct-Gather Triton Flash-QSA forward pass returning `(O, LSE_fp32)`."""
    _require_triton_cuda(Q_seg)
    q_4d, k_hf, v_hf, q_was_3d, _ = validate_qsa_inputs(
        Q_seg, K_all, V_all, topg_seg, q_offset=q_offset, kv_layout=kv_layout, strict_indices=validate
    )
    n_q = int(q_4d.shape[0])
    t_total = int(k_hf.shape[1])
    O_4d = torch.empty_like(q_4d)
    LSE = torch.empty((n_q, NUM_KV_HEADS, GQA_RATIO), device=q_4d.device, dtype=torch.float32)

    if n_q > 0:
        scale = 1.0 / math.sqrt(HEAD_DIM)
        _qsa_fwd_kernel[(n_q, NUM_KV_HEADS)](
            q_4d, k_hf, v_hf, topg_seg, O_4d, LSE,
            n_q, int(q_offset), t_total, scale,
            q_4d.stride(0), q_4d.stride(1), q_4d.stride(2), q_4d.stride(3),
            k_hf.stride(0), k_hf.stride(1), k_hf.stride(2),
            topg_seg.stride(0), topg_seg.stride(1),
            O_4d.stride(0), O_4d.stride(1), O_4d.stride(2), O_4d.stride(3),
            LSE.stride(0), LSE.stride(1), LSE.stride(2),
            N_GROUPS=int(topg_seg.shape[1]),
            G_BLK=int(g_blk),
            HEAD_DIM_C=HEAD_DIM,
            BLOCK_M=16,
            num_warps=4,
            num_stages=2,
        )
        if check_lse_finite:
            # All nonempty rows must have finite LSE; empty rows legitimately have -inf.
            if bool(torch.isnan(LSE).any().item()) or bool(torch.isposinf(LSE).any().item()):
                raise FloatingPointError(
                    f"NaN or +inf LSE detected in triton_flash_qsa_fwd (q_offset={q_offset}, n_q={n_q})"
                )

    O_out = O_4d.view(n_q, NUM_KV_HEADS * GQA_RATIO, HEAD_DIM) if q_was_3d else O_4d
    LSE_out = LSE.view(n_q, NUM_KV_HEADS * GQA_RATIO) if q_was_3d else LSE
    return O_out, LSE_out


def triton_flash_qsa_bwd(
    Q_seg: torch.Tensor,
    K_all: torch.Tensor,
    V_all: torch.Tensor,
    topg_seg: torch.Tensor,
    O_seg: torch.Tensor,
    LSE_seg: torch.Tensor,
    dO_seg: torch.Tensor,
    dK_fp32: torch.Tensor,
    dV_fp32: torch.Tensor,
    *,
    q_offset: int = 0,
    g_blk: int = 8,
    kv_layout: str = "auto",
    atomic_sem: AtomicSem = "relaxed",
) -> torch.Tensor:
    """Low-level Direct-Gather Triton Flash-QSA backward pass.

    Returns `dQ` in the same layout/dtype as `Q_seg` and atomically accumulates FP32
    gradients into pre-allocated `dK_fp32` and `dV_fp32` (whose strides MUST match `K_all`/`V_all`).
    """
    _require_triton_cuda(Q_seg)
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError(
            "triton_flash_qsa_bwd uses FP32 atomic_add accumulation into dK/dV and does not support "
            "torch.use_deterministic_algorithms(True)."
        )
    sem = _check_atomic_sem(atomic_sem)
    q_4d, k_hf, v_hf, q_was_3d, orig_kv = validate_qsa_inputs(
        Q_seg, K_all, V_all, topg_seg, q_offset=q_offset, kv_layout=kv_layout, strict_indices=False
    )
    o_4d = O_seg.view(q_4d.shape) if q_was_3d else O_seg
    do_4d = dO_seg.contiguous().view(q_4d.shape) if q_was_3d else dO_seg.contiguous()
    lse_3d = LSE_seg.contiguous().view(q_4d.shape[0], NUM_KV_HEADS, GQA_RATIO)

    dk_hf = dK_fp32.transpose(0, 1) if orig_kv == "token_major" else dK_fp32
    dv_hf = dV_fp32.transpose(0, 1) if orig_kv == "token_major" else dV_fp32

    def _strides_compatible(shape: tuple[int, ...], s1: tuple[int, ...], s2: tuple[int, ...]) -> bool:
        return all(a == b for dim, a, b in zip(shape, s1, s2) if dim > 1)

    if not _strides_compatible(q_4d.shape, q_4d.stride(), o_4d.stride()) or not _strides_compatible(
        q_4d.shape, q_4d.stride(), do_4d.stride()
    ):
        raise ValueError(
            f"Q/O/dO strides must match on all dims > 1: shape={tuple(q_4d.shape)}, "
            f"Q={q_4d.stride()}, O={o_4d.stride()}, dO={do_4d.stride()}"
        )
    if dk_hf.dtype != torch.float32 or dv_hf.dtype != torch.float32:
        raise ValueError(f"dK_fp32 and dV_fp32 must be torch.float32, got {dk_hf.dtype}, {dv_hf.dtype}")
    if dk_hf.shape != k_hf.shape or dv_hf.shape != v_hf.shape:
        raise ValueError(f"dK/dV shapes must match K/V: dK={tuple(dk_hf.shape)}, K={tuple(k_hf.shape)}")
    if not _strides_compatible(k_hf.shape, k_hf.stride(), dk_hf.stride()) or not _strides_compatible(
        v_hf.shape, v_hf.stride(), dv_hf.stride()
    ):
        raise ValueError(
            f"dK/dV strides must match K/V on all dims > 1: shape={tuple(k_hf.shape)}, "
            f"K={k_hf.stride()}, dK={dk_hf.stride()}, dV={dv_hf.stride()}"
        )

    n_q = int(q_4d.shape[0])
    t_total = int(k_hf.shape[1])
    dQ_4d = torch.empty_like(q_4d)

    if n_q > 0:
        scale = 1.0 / math.sqrt(HEAD_DIM)
        _qsa_bwd_kernel[(n_q, NUM_KV_HEADS)](
            q_4d, k_hf, v_hf, topg_seg, o_4d, lse_3d, do_4d,
            dQ_4d, dk_hf, dv_hf,
            n_q, int(q_offset), t_total, scale,
            q_4d.stride(0), q_4d.stride(1), q_4d.stride(2), q_4d.stride(3),
            k_hf.stride(0), k_hf.stride(1), k_hf.stride(2),
            topg_seg.stride(0), topg_seg.stride(1),
            lse_3d.stride(0), lse_3d.stride(1), lse_3d.stride(2),
            N_GROUPS=int(topg_seg.shape[1]),
            G_BLK=int(g_blk),
            HEAD_DIM_C=HEAD_DIM,
            BLOCK_M=16,
            ATOMIC_SEM=sem,
            num_warps=4,
            num_stages=2,
        )

    return dQ_4d.view(n_q, NUM_KV_HEADS * GQA_RATIO, HEAD_DIM) if q_was_3d else dQ_4d


class _TritonFlashQSASegmentedFn(torch.autograd.Function):
    """Segmented engine bridge: returns dQ and atomically accumulates into caller's FP32 dK/dV."""

    @staticmethod
    def forward(
        ctx,
        q_seg: torch.Tensor,
        K_all: torch.Tensor,
        V_all: torch.Tensor,
        topg_seg: torch.Tensor,
        dK_fp32: torch.Tensor,
        dV_fp32: torch.Tensor,
        q_offset: int,
        g_blk: int,
        check_lse: bool,
        atomic_sem: AtomicSem,
    ) -> torch.Tensor:
        q_c = q_seg.contiguous()
        o_seg, lse_seg = triton_flash_qsa_fwd(
            q_c,
            K_all,
            V_all,
            topg_seg,
            q_offset=q_offset,
            g_blk=g_blk,
            validate=False,
            check_lse_finite=check_lse,
        )
        ctx.save_for_backward(q_c, K_all, V_all, topg_seg, o_seg, lse_seg)
        ctx.dK_fp32 = dK_fp32
        ctx.dV_fp32 = dV_fp32
        ctx.q_offset = q_offset
        ctx.g_blk = g_blk
        ctx.atomic_sem = atomic_sem
        return o_seg

    @staticmethod
    def backward(ctx, do_seg: torch.Tensor):
        q_c, K_all, V_all, topg_seg, o_seg, lse_seg = ctx.saved_tensors
        dq = triton_flash_qsa_bwd(
            q_c,
            K_all,
            V_all,
            topg_seg,
            o_seg,
            lse_seg,
            do_seg.contiguous(),
            ctx.dK_fp32,
            ctx.dV_fp32,
            q_offset=ctx.q_offset,
            g_blk=ctx.g_blk,
            atomic_sem=ctx.atomic_sem,
        )
        return dq, None, None, None, None, None, None, None, None, None


def triton_flash_qsa_autograd(
    q_seg: torch.Tensor,
    K_all: torch.Tensor,
    V_all: torch.Tensor,
    topg_seg: torch.Tensor,
    dK_fp32: torch.Tensor,
    dV_fp32: torch.Tensor,
    q_offset: int,
    g_blk: int = 8,
    check_lse_finite: bool = False,
    atomic_sem: AtomicSem = "relaxed",
) -> torch.Tensor:
    """Segmented QSA autograd bridge used by the R9 suffix backward pass."""
    return _TritonFlashQSASegmentedFn.apply(
        q_seg, K_all, V_all, topg_seg, dK_fp32, dV_fp32, q_offset, g_blk, check_lse_finite, atomic_sem
    )


class _FlashQSAStandaloneFn(torch.autograd.Function):
    """Full standalone autograd function differentiating wrt Q, K, and V."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        topg: torch.Tensor,
        q_offset: int,
        g_blk: int,
        kv_layout: str,
        validate: bool,
        check_lse: bool,
        atomic_sem: AtomicSem,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_4d, k_hf, v_hf, q_was_3d, orig_kv = validate_qsa_inputs(
            q, k, v, topg, q_offset=q_offset, kv_layout=kv_layout, strict_indices=validate
        )
        o_4d, lse_3d = triton_flash_qsa_fwd(
            q_4d,
            k_hf,
            v_hf,
            topg,
            q_offset=q_offset,
            g_blk=g_blk,
            kv_layout="head_first",
            validate=False,
            check_lse_finite=check_lse,
        )
        ctx.save_for_backward(q_4d, k_hf, v_hf, topg, o_4d, lse_3d)
        ctx.q_was_3d = q_was_3d
        ctx.orig_kv = orig_kv
        ctx.q_offset = q_offset
        ctx.g_blk = g_blk
        ctx.atomic_sem = atomic_sem
        ctx.k_dtype = k.dtype
        ctx.v_dtype = v.dtype

        o_out = o_4d.view(q_4d.shape[0], NUM_KV_HEADS * GQA_RATIO, HEAD_DIM) if q_was_3d else o_4d
        lse_out = lse_3d.view(q_4d.shape[0], NUM_KV_HEADS * GQA_RATIO) if q_was_3d else lse_3d
        ctx.mark_non_differentiable(lse_out)
        return o_out, lse_out

    @staticmethod
    def backward(ctx, do: torch.Tensor, _dlse: torch.Tensor | None):
        q_4d, k_hf, v_hf, topg, o_4d, lse_3d = ctx.saved_tensors
        do_4d = do.contiguous().view(q_4d.shape) if ctx.q_was_3d else do.contiguous()
        dk_fp32_hf = allocate_matching_kv_accumulator(k_hf)
        dv_fp32_hf = allocate_matching_kv_accumulator(v_hf)

        dq_4d = triton_flash_qsa_bwd(
            q_4d,
            k_hf,
            v_hf,
            topg,
            o_4d,
            lse_3d,
            do_4d,
            dk_fp32_hf,
            dv_fp32_hf,
            q_offset=ctx.q_offset,
            g_blk=ctx.g_blk,
            kv_layout="head_first",
            atomic_sem=ctx.atomic_sem,
        )
        dq = dq_4d.view(q_4d.shape[0], NUM_KV_HEADS * GQA_RATIO, HEAD_DIM) if ctx.q_was_3d else dq_4d
        dk_hf_out = dk_fp32_hf.to(ctx.k_dtype)
        dv_hf_out = dv_fp32_hf.to(ctx.v_dtype)
        dk = dk_hf_out.transpose(0, 1) if ctx.orig_kv == "token_major" else dk_hf_out
        dv = dv_hf_out.transpose(0, 1) if ctx.orig_kv == "token_major" else dv_hf_out
        return dq, dk, dv, None, None, None, None, None, None, None


def flash_qsa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topg: torch.Tensor,
    *,
    q_offset: int = 0,
    g_blk: int = 8,
    kv_layout: str = "auto",
    validate: bool = True,
    check_lse_finite: bool = False,
    atomic_sem: AtomicSem = "relaxed",
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Standalone Direct-Gather Triton Flash-QSA for Qwen4-35B-A3B.

    Args:
      q: `[M, 16, 256]` or `[M, 2, 8, 256]` contiguous CUDA tensor (typically BF16).
      k, v: `[T, 2, 256]` (token-major, zero-copy) or `[2, T, 256]` (head-first) dense CUDA tensors.
      topg: `[M, K]` contiguous int32 tensor with `1 <= K <= 512`, `-1` padding, unique valid IDs.
      q_offset: global position of `q[0]` for segment-sliced execution.
      validate: run chunked bounds/causality/uniqueness check (set `False` on trusted production routes).
      atomic_sem: `"relaxed"` (default, faster on Hopper) or `"acq_rel"`.
      return_lse: if True, also return non-differentiable FP32 log-sum-exp.
    """
    out, lse = _FlashQSAStandaloneFn.apply(
        q, k, v, topg, int(q_offset), int(g_blk), kv_layout, bool(validate), bool(check_lse_finite), atomic_sem
    )
    if return_lse:
        return out, lse
    return out
