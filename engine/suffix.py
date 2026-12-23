"""Flattened single-level segmented forward/backward engine (R9) for Qwen4-35B-A3B L16..L39.

Combines:
  - Direct-Gather Triton Flash-QSA (`flash_qsa`) for all 6 QSA layers (`T > 2051`; causal SDPA below)
  - FLA `chunk_gated_delta_rule` for all 18 GDN layers
  - GDN-only non-adjacent skip scheduling (`select_stored_layers_from_modules`)
  - Pre-allocated flat pinned host pool (`PreAllocatedPinnedPool`) with explicit slot ownership &
    CUDA `record_stream()` + true CUDA-event D2H/H2D copy & wait instrumentation
  - Memory-efficient dense/sparse chunked cross-entropy (`chunked_cross_entropy_and_dh`)
"""
from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from flash_qsa import triton_flash_qsa_autograd, triton_flash_qsa_fwd
from .loss import chunked_cross_entropy_and_dh, chunked_next_token_logprobs
from .model import MoERouteContext, apply_rope_single
from .offload import PreAllocatedPinnedPool, StreamTransferTimer, select_stored_layers_from_modules


def _align_replay_topg_to_seq_len(
    replay_topg: torch.Tensor,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Align a captured rollout `topg` (`[T - 1, K]` or `[T, K]`) to sequence length `T`.

    When serving captured `T - 1` rows (omitting the final sampled token `T - 1` which is never
    supervised in next-token prediction and cannot causally influence `0..T-2`), row `T - 1` is
    filled with `-1` padding so forward tensor shapes stay exact without leaking or shifting rows.
    """
    t_r, k = int(replay_topg.shape[0]), int(replay_topg.shape[1])
    if t_r == seq_len:
        return replay_topg.to(device=device, dtype=torch.int32).contiguous()
    if t_r == seq_len - 1:
        out = torch.full((seq_len, k), -1, device=device, dtype=torch.int32)
        out[:t_r].copy_(replay_topg.to(device=device, dtype=torch.int32))
        return out
    raise ValueError(
        f"Replay topg length {t_r} incompatible with seq_len={seq_len} (expected {seq_len - 1} or {seq_len})"
    )


@torch.no_grad()
def compute_qsa_top_groups_only(
    indexer: nn.Module,
    h_in: torch.Tensor,          # [1, T, 8192]
    attn_hc: nn.Module,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    proj_chunk: int = 32768,
    q_chunk: int = 512,
    use_tf32: bool = False,
) -> torch.Tensor:
    _, seq_len, _ = h_in.shape
    dev = h_in.device
    gs = int(indexer.compress_ratio)
    budget = int(indexer.token_budget)
    gb = budget // gs
    nh = int(indexer.index_n_heads)
    nkvh = int(indexer.index_kv_heads)
    hd = int(indexer.index_head_dim)
    scale = 1.0 / math.sqrt(hd)

    q_list, k_list = [], []
    for s in range(0, seq_len, proj_chunk):
        e = min(s + proj_chunk, seq_len)
        x_c, _, _ = attn_hc(h_in[:, s:e, :])
        qk = indexer.index_qk_proj(x_c)
        qc, kc = torch.split(qk, [nh * hd, nkvh * hd], dim=-1)
        qc = indexer.q_layernorm(qc.reshape(1, e - s, nh, hd))
        qc = apply_rope_single(qc, cos[:, s:e, :], sin[:, s:e, :], unsqueeze_dim=2)
        q_list.append(qc)
        k_list.append(kc.reshape(1, e - s, hd))
    q_all = torch.cat(q_list, dim=1)
    k_all = torch.cat(k_list, dim=1)
    del q_list, k_list

    num_g = seq_len // gs
    if num_g > 0:
        g_len = num_g * gs
        k_comp = indexer.k_layernorm(
            k_all[:, :g_len, :].reshape(1, num_g, gs, hd).float().mean(dim=2).to(k_all.dtype)
        )
        k_comp = apply_rope_single(
            k_comp.unsqueeze(2), cos[:, :g_len:gs, :], sin[:, :g_len:gs, :], unsqueeze_dim=2
        ).squeeze(2)[0].float()
    else:
        k_comp = None

    top_groups = torch.full((seq_len, gb), -1, dtype=torch.int32, device=dev)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = bool(use_tf32)
    try:
        for s in range(0, seq_len, q_chunk):
            e = min(s + q_chunk, seq_len)
            q_counts = torch.arange(s + 1, e + 1, device=dev, dtype=torch.int32)
            comp_g = q_counts // gs
            max_g = int(comp_g[-1].item())
            if max_g > 0 and k_comp is not None:
                qf = q_all[0, s:e, :, :].float()
                if use_tf32:
                    sc = torch.matmul(qf.reshape(-1, hd), k_comp[:max_g].t()).view(e - s, nh, max_g)
                else:
                    sc = torch.einsum("qhd,gd->qhg", qf, k_comp[:max_g])
                sc = sc.relu_().sum(dim=1) * scale
                cand = torch.arange(max_g, device=dev, dtype=torch.int32).unsqueeze(0)
                sc.masked_fill_(cand >= comp_g.unsqueeze(1), float("-inf"))
                kt = min(gb, max_g)
                ts, tg = sc.topk(kt, dim=-1)
                tg = tg.to(torch.int32).masked_fill(ts == float("-inf"), -1)
                top_groups[s:e, :kt] = tg
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    del q_all, k_all, k_comp
    return top_groups


def gdn_layer_step(
    layer: nn.Module,
    x_seg: torch.Tensor,
    S0: torch.Tensor,
    t0: torch.Tensor,
    has_init_S: bool,
    delta_fn: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gdn = layer.linear_attn
    bsz, seg_len, _ = x_seg.shape
    x_attn, hyper_in, inj_w = layer.attn_hyper_connection(x_seg)
    mixed_qkv = gdn.in_proj_qkv(x_attn).transpose(1, 2)
    k_ov = gdn.conv_kernel_size - 1
    conv_cat = torch.cat([t0, mixed_qkv], dim=-1)
    t1 = conv_cat[:, :, -k_ov:].contiguous()
    conv_out = F.silu(
        F.conv1d(conv_cat, gdn.conv1d.weight, gdn.conv1d.bias, padding=0, groups=gdn.conv_dim)
    ).transpose(1, 2).contiguous()

    q, k, v = torch.split(conv_out, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
    q = q.reshape(bsz, seg_len, -1, gdn.head_k_dim)
    k = k.reshape(bsz, seg_len, -1, gdn.head_k_dim)
    v = v.reshape(bsz, seg_len, -1, gdn.head_v_dim)

    z = gdn.in_proj_z(x_attn).reshape(bsz, seg_len, -1, gdn.head_v_dim)
    beta = gdn.in_proj_b(x_attn).sigmoid()
    a = gdn.in_proj_a(x_attn)
    g = -gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias)

    core_out, S1 = delta_fn(
        q, k, v, g=g, beta=beta,
        initial_state=S0 if has_init_S else None,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    core_out = gdn.norm(core_out.reshape(-1, gdn.head_v_dim), z.reshape(-1, gdn.head_v_dim)).reshape(bsz, seg_len, -1)
    attn_out = gdn.out_proj(core_out)

    h_mid = hyper_in + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
    x_mlp, hyper_mlp, inj_mlp = layer.mlp_hyper_connection(h_mid)
    mlp_out = layer.mlp(x_mlp)
    h_out = hyper_mlp + (mlp_out.unsqueeze(-2) * inj_mlp.unsqueeze(-1)).flatten(-2)
    return h_out, S1, t1


@torch.no_grad()
def gdn_layer_forward_segmented(
    layer: nn.Module,
    h_in: torch.Tensor,
    *,
    seg_size: int = 32768,
    delta_fn: Any,
    layer_idx: int | None = None,
    moe_route_ctx: MoERouteContext | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    bsz, T, _ = h_in.shape
    gdn = layer.linear_attn
    dev = h_in.device
    k_ov = gdn.conv_kernel_size - 1
    S = torch.zeros((bsz, gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim), device=dev, dtype=torch.float32)
    t_tail = torch.zeros((bsz, gdn.conv_dim, k_ov), device=dev, dtype=h_in.dtype)

    h_out = torch.empty_like(h_in)
    spans, S_saved, tail_saved = [], [], []
    for s in range(0, T, seg_size):
        e = min(s + seg_size, T)
        spans.append((s, e))
        S_saved.append(S.detach().clone())
        tail_saved.append(t_tail.detach().clone())
        if moe_route_ctx is not None and layer_idx is not None:
            moe_route_ctx.set_span(layer_idx, s, e)
        out_seg, S, t_tail = gdn_layer_step(layer, h_in[:, s:e, :], S, t_tail, s > 0, delta_fn)
        h_out[:, s:e, :].copy_(out_seg)
    return h_out, {"spans": spans, "S_saved": S_saved, "tail_saved": tail_saved}


def gdn_layer_backward_segmented(
    layer: nn.Module,
    h_in: torch.Tensor,
    dh: torch.Tensor,
    saved: dict[str, Any],
    *,
    delta_fn: Any,
    layer_idx: int | None = None,
    moe_route_ctx: MoERouteContext | None = None,
) -> None:
    spans = saved["spans"]
    S_saved = saved["S_saved"]
    tail_saved = saved["tail_saved"]
    dS = None
    dtail = None
    for i in reversed(range(len(spans))):
        s, e = spans[i]
        if moe_route_ctx is not None and layer_idx is not None:
            moe_route_ctx.set_span(layer_idx, s, e)
        x = h_in[:, s:e, :].detach().requires_grad_(True)
        S0 = S_saved[i].detach().requires_grad_(True)
        t0 = tail_saved[i].detach().requires_grad_(True)
        with torch.enable_grad():
            out, S1, t1 = gdn_layer_step(layer, x, S0, t0, i > 0, delta_fn)
        roots = [out]
        cots = [dh[:, s:e, :]]
        if dS is not None:
            roots.extend([S1, t1])
            cots.extend([dS, dtail])
        torch.autograd.backward(roots, cots)
        dh[:, s:e, :].copy_(x.grad)
        dS = S0.grad
        dtail = t0.grad


@torch.no_grad()
def qsa_layer_forward_segmented(
    layer: nn.Module,
    h_in: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    seg_size: int = 32768,
    indexer_tf32: bool = False,
    check_lse_finite: bool = False,
    cached_topg: torch.Tensor | None = None,
    layer_idx: int | None = None,
    moe_route_ctx: MoERouteContext | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    _, T, _ = h_in.shape
    attn = layer.self_attn
    hd = attn.head_dim
    dev = h_in.device
    budget_total = int(attn.indexer.token_budget) + int(attn.indexer.compress_ratio) - 1
    use_causal = T <= budget_total

    n_kv = attn.k_proj.out_features // hd
    K_all = torch.empty((n_kv, T, hd), device=dev, dtype=h_in.dtype)
    V_all = torch.empty_like(K_all)
    for s in range(0, T, seg_size):
        e = min(s + seg_size, T)
        x_c, _, _ = layer.attn_hyper_connection(h_in[:, s:e, :])
        kc = attn.k_norm(attn.k_proj(x_c).view(1, e - s, n_kv, hd)).transpose(1, 2)
        kc = apply_rope_single(kc, cos[:, s:e, :], sin[:, s:e, :], unsqueeze_dim=1)
        vc = attn.v_proj(x_c).view(1, e - s, n_kv, hd).transpose(1, 2)
        K_all[:, s:e, :].copy_(kc[0])
        V_all[:, s:e, :].copy_(vc[0])

    topg = None
    if not use_causal:
        topg = (
            cached_topg
            if cached_topg is not None
            else compute_qsa_top_groups_only(
                attn.indexer, h_in, layer.attn_hyper_connection, cos, sin, use_tf32=indexer_tf32
            )
        )

    h_out = torch.empty_like(h_in)
    if use_causal:
        if moe_route_ctx is not None and layer_idx is not None:
            moe_route_ctx.set_span(layer_idx, 0, T)
        x_c, hyper_in, inj_w = layer.attn_hyper_connection(h_in)
        qg = attn.q_proj(x_c).view(1, T, -1, hd * 2)
        q, g = torch.chunk(qg, 2, dim=-1)
        g = g.reshape(1, T, -1)
        q = apply_rope_single(attn.q_norm(q).transpose(1, 2), cos, sin, unsqueeze_dim=1)
        n_grp = q.shape[1] // n_kv
        o = F.scaled_dot_product_attention(
            q, K_all.unsqueeze(0).repeat_interleave(n_grp, dim=1), V_all.unsqueeze(0).repeat_interleave(n_grp, dim=1),
            is_causal=True,
        )
        attn_out = attn.o_proj(o.transpose(1, 2).contiguous().reshape(1, T, -1) * torch.sigmoid(g))
        h_mid = hyper_in + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
        x_m, hyp_m, inj_m = layer.mlp_hyper_connection(h_mid)
        h_out.copy_(hyp_m + (layer.mlp(x_m).unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2))
    else:
        for s in range(0, T, seg_size):
            e = min(s + seg_size, T)
            if moe_route_ctx is not None and layer_idx is not None:
                moe_route_ctx.set_span(layer_idx, s, e)
            x_c, hyper_in, inj_w = layer.attn_hyper_connection(h_in[:, s:e, :])
            qg = attn.q_proj(x_c).view(1, e - s, -1, hd * 2)
            q, g = torch.chunk(qg, 2, dim=-1)
            g = g.reshape(1, e - s, -1)
            q = apply_rope_single(attn.q_norm(q).transpose(1, 2), cos[:, s:e, :], sin[:, s:e, :], unsqueeze_dim=1)[0]
            q_t = q.view(2, 8, e - s, hd).permute(2, 0, 1, 3).contiguous()
            o_t, _ = triton_flash_qsa_fwd(
                q_t, K_all, V_all, topg[s:e].contiguous(),
                q_offset=s, g_blk=8, kv_layout="head_first", check_lse_finite=check_lse_finite,
            )
            attn_out = attn.o_proj(o_t.reshape(1, e - s, -1) * torch.sigmoid(g))
            h_mid = hyper_in + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            x_m, hyp_m, inj_m = layer.mlp_hyper_connection(h_mid)
            h_out[:, s:e, :].copy_(hyp_m + (layer.mlp(x_m).unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2))

    return h_out, {"topg": topg.cpu() if topg is not None else None, "use_causal": use_causal}


def qsa_layer_backward_segmented(
    layer: nn.Module,
    h_in: torch.Tensor,
    dh: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    saved: dict[str, Any],
    *,
    seg_size: int = 32768,
    check_lse_finite: bool = False,
    layer_idx: int | None = None,
    moe_route_ctx: MoERouteContext | None = None,
) -> None:
    _, T, _ = h_in.shape
    attn = layer.self_attn
    hd = attn.head_dim
    dev = h_in.device
    n_kv = attn.k_proj.out_features // hd
    use_causal = saved["use_causal"]

    if use_causal:
        if moe_route_ctx is not None and layer_idx is not None:
            moe_route_ctx.set_span(layer_idx, 0, T)
        x = h_in.detach().requires_grad_(True)
        with torch.enable_grad():
            x_c, hyper_in, inj_w = layer.attn_hyper_connection(x)
            qg = attn.q_proj(x_c).view(1, T, -1, hd * 2)
            q, g = torch.chunk(qg, 2, dim=-1)
            g = g.reshape(1, T, -1)
            q = apply_rope_single(attn.q_norm(q).transpose(1, 2), cos, sin, unsqueeze_dim=1)
            k = apply_rope_single(
                attn.k_norm(attn.k_proj(x_c).view(1, T, n_kv, hd)).transpose(1, 2), cos, sin, unsqueeze_dim=1
            )
            v = attn.v_proj(x_c).view(1, T, n_kv, hd).transpose(1, 2)
            n_grp = q.shape[1] // n_kv
            o = F.scaled_dot_product_attention(
                q, k.repeat_interleave(n_grp, dim=1), v.repeat_interleave(n_grp, dim=1), is_causal=True
            )
            attn_out = attn.o_proj(o.transpose(1, 2).contiguous().reshape(1, T, -1) * torch.sigmoid(g))
            h_mid = hyper_in + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            x_m, hyp_m, inj_m = layer.mlp_hyper_connection(h_mid)
            h_out = hyp_m + (layer.mlp(x_m).unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)
        h_out.backward(dh)
        dh.copy_(x.grad)
        return

    topg = saved["topg"].to(dev, non_blocking=True)
    with torch.no_grad():
        K_all = torch.empty((n_kv, T, hd), device=dev, dtype=h_in.dtype)
        V_all = torch.empty_like(K_all)
        for s in range(0, T, seg_size):
            e = min(s + seg_size, T)
            x_c, _, _ = layer.attn_hyper_connection(h_in[:, s:e, :])
            kc = apply_rope_single(
                attn.k_norm(attn.k_proj(x_c).view(1, e - s, n_kv, hd)).transpose(1, 2),
                cos[:, s:e, :], sin[:, s:e, :], unsqueeze_dim=1,
            )
            vc = attn.v_proj(x_c).view(1, e - s, n_kv, hd).transpose(1, 2)
            K_all[:, s:e, :].copy_(kc[0])
            V_all[:, s:e, :].copy_(vc[0])

    dK_fp32 = torch.zeros((n_kv, T, hd), device=dev, dtype=torch.float32)
    dV_fp32 = torch.zeros((n_kv, T, hd), device=dev, dtype=torch.float32)

    for s in range(0, T, seg_size):
        e = min(s + seg_size, T)
        if moe_route_ctx is not None and layer_idx is not None:
            moe_route_ctx.set_span(layer_idx, s, e)
        x = h_in[:, s:e, :].detach().requires_grad_(True)
        with torch.enable_grad():
            x_c, hyper_in, inj_w = layer.attn_hyper_connection(x)
            qg = attn.q_proj(x_c).view(1, e - s, -1, hd * 2)
            q, g = torch.chunk(qg, 2, dim=-1)
            g = g.reshape(1, e - s, -1)
            q = apply_rope_single(attn.q_norm(q).transpose(1, 2), cos[:, s:e, :], sin[:, s:e, :], unsqueeze_dim=1)[0]
            q_t = q.view(2, 8, e - s, hd).permute(2, 0, 1, 3).contiguous()
            o_t = triton_flash_qsa_autograd(
                q_t, K_all, V_all, topg[s:e].contiguous(), dK_fp32, dV_fp32, s, 8, check_lse_finite
            )
            attn_out = attn.o_proj(o_t.reshape(1, e - s, -1) * torch.sigmoid(g))
            h_mid = hyper_in + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            x_m, hyp_m, inj_m = layer.mlp_hyper_connection(h_mid)
            h_out = hyp_m + (layer.mlp(x_m).unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)
        h_out.backward(dh[:, s:e, :])
        dh[:, s:e, :].copy_(x.grad)
        del x, h_out

    del K_all, V_all, topg

    for s in range(0, T, seg_size):
        e = min(s + seg_size, T)
        x = h_in[:, s:e, :].detach().requires_grad_(True)
        with torch.enable_grad():
            x_c, _, _ = layer.attn_hyper_connection(x)
            kc = apply_rope_single(
                attn.k_norm(attn.k_proj(x_c).view(1, e - s, n_kv, hd)).transpose(1, 2),
                cos[:, s:e, :], sin[:, s:e, :], unsqueeze_dim=1,
            )[0]
            vc = attn.v_proj(x_c).view(1, e - s, n_kv, hd).transpose(1, 2)[0]
        torch.autograd.backward(
            [kc, vc],
            [dK_fp32[:, s:e, :].to(kc.dtype), dV_fp32[:, s:e, :].to(vc.dtype)],
        )
        dh[:, s:e, :].add_(x.grad)
    del dK_fp32, dV_fp32


def run_r9_stack_backward(
    layers: nn.ModuleList,
    layer_indices: list[int],
    hc_mixer: nn.Module,
    lm_head: nn.Module,
    h15_cpu: torch.Tensor,
    cos_gpu: torch.Tensor,
    sin_gpu: torch.Tensor,
    labels_gpu: torch.Tensor,
    *,
    pinned_pool: PreAllocatedPinnedPool | None,
    delta_fn: Any,
    loss_scale: float = 1.0,
    seg_size: int = 32768,
    ce_chunk_toks: int = 2048,
    gpu_budget_gib: float = 28.0,
    prefetch_max_layer_gib: float = 10.0,
    indexer_tf32: bool = False,
    check_lse_finite: bool = False,
    force_all_gpu: bool = False,
    enable_cuda_transfer_timing: bool = True,
    replay_topg: dict[int, torch.Tensor] | None = None,
    moe_route_ctx: MoERouteContext | None = None,
    capture_qsa_routes: bool = False,
) -> dict[str, Any]:
    """Execute full R9 forward + chunked CE + backward with honest CUDA-event transfer telemetry.

    When `h_gib > prefetch_max_layer_gib` (e.g., 12.86 GiB at T=842,635), async H2D prefetch is
    disabled to preserve VRAM and stream-serialized H2D copies are timed directly via CUDA events.
    """
    n_L = len(layer_indices)
    T = int(h15_cpu.shape[1])
    slot_bytes = h15_cpu.numel() * h15_cpu.element_size()
    h_gib = slot_bytes / (1024**3)

    if force_all_gpu:
        stored_set = set(range(n_L))
        gpu_stored = set(range(n_L))
        host_stored: set[int] = set()
        host_slot_map: dict[int, int] = {}
    else:
        n_gpu_slots = max(1, int(gpu_budget_gib // max(h_gib, 1e-6)))
        n_host_slots = pinned_pool.max_slots_for_bytes(slot_bytes) if pinned_pool is not None else 0
        n_store = min(n_L, n_gpu_slots + n_host_slots)
        min_needed = (n_L + 1) // 2
        if n_store < min_needed:
            raise MemoryError(
                f"Sequence T={T:,} ({h_gib:.2f} GiB/layer) needs >= {min_needed} stored layers, "
                f"but gpu_slots({n_gpu_slots}) + host_slots({n_host_slots}) = {n_store}!"
            )
        stored_set = select_stored_layers_from_modules(layers, layer_indices, n_store)
        stored_sorted = sorted(stored_set)
        gpu_stored = set(stored_sorted[-n_gpu_slots:]) if n_gpu_slots > 0 else set()
        host_stored = set(stored_sorted) - gpu_stored
        host_slot_map = {pos: idx for idx, pos in enumerate(sorted(host_stored))}

    prefetch_enabled = (len(host_stored) > 0) and (h_gib <= prefetch_max_layer_gib)
    copy_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.current_stream()
    xfer = StreamTransferTimer(enabled=enable_cuda_transfer_timing)

    gpu_store: dict[int, torch.Tensor] = {}
    pinned_store: dict[int, torch.Tensor] = {}
    copy_events: dict[int, torch.cuda.Event] = {}
    layer_saved: dict[int, dict[str, Any]] = {}

    if pinned_pool is not None:
        pinned_pool.release_all()
    if moe_route_ctx is not None:
        moe_route_ctx.reset_all()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # --- FORWARD ---
    h_cur = h15_cpu.to("cuda", non_blocking=True)
    captured_qsa: dict[int, torch.Tensor] = {}
    for pos, li in enumerate(layer_indices):
        layer = layers[li]
        if pos in gpu_stored:
            gpu_store[pos] = h_cur
        elif pos in host_stored:
            assert pinned_pool is not None
            slot_id = host_slot_map[pos]
            buf = pinned_pool.acquire_slot(slot_id, tuple(h_cur.shape), h_cur.dtype)
            ev_ready = torch.cuda.Event()
            ev_ready.record(compute_stream)
            h_cur.record_stream(copy_stream)
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(ev_ready)
                ev_s = xfer.record_copy_start(copy_stream)
                buf.copy_(h_cur, non_blocking=True)
                ev_done = xfer.record_copy_end("d2h", ev_s, copy_stream, slot_bytes)
                if ev_done is None:
                    ev_done = torch.cuda.Event()
                    ev_done.record(copy_stream)
            pinned_store[pos] = buf
            copy_events[pos] = ev_done

        if layer.layer_type == "linear_attention":
            h_next, meta = gdn_layer_forward_segmented(
                layer, h_cur, seg_size=seg_size, delta_fn=delta_fn,
                layer_idx=li, moe_route_ctx=moe_route_ctx,
            )
        else:
            injected_topg = (
                _align_replay_topg_to_seq_len(replay_topg[li], T, h_cur.device)
                if (replay_topg is not None and li in replay_topg)
                else None
            )
            h_next, meta = qsa_layer_forward_segmented(
                layer, h_cur, cos_gpu, sin_gpu,
                seg_size=seg_size, indexer_tf32=indexer_tf32, check_lse_finite=check_lse_finite,
                cached_topg=injected_topg, layer_idx=li, moe_route_ctx=moe_route_ctx,
            )
            if capture_qsa_routes and meta.get("topg") is not None:
                captured_qsa[li] = meta["topg"].clone()
        layer_saved[pos] = meta

        if pos in host_stored:
            # Ensure D2H copy finishes before the next loop overwrites/releases `h_cur`.
            xfer.wait_with_timing("d2h", compute_stream, copy_events[pos])
        h_cur = h_next

    # --- LOSS + CLOSED-FORM dh ---
    loss_val, dh, n_sup = chunked_cross_entropy_and_dh(
        h_cur, hc_mixer, lm_head, labels_gpu, loss_scale=loss_scale, chunk_toks=ce_chunk_toks
    )
    del h_cur

    # --- BACKWARD ---
    # Disable capture during backward recomputation while keeping span-addressed replay active.
    if moe_route_ctx is not None:
        prev_capture = moe_route_ctx.capture
        moe_route_ctx.capture = False
        moe_route_ctx.clear_spans()
    else:
        prev_capture = False
    prefetched: dict[int, tuple[torch.Tensor, torch.cuda.Event]] = {}
    cached_h_prev: tuple[int, torch.Tensor] | None = None

    def maybe_prefetch(target_pos: int) -> None:
        if not prefetch_enabled or target_pos < 0:
            return
        src = (
            target_pos
            if target_pos in pinned_store
            else (target_pos - 1 if (target_pos not in gpu_store and (target_pos - 1) in pinned_store) else -1)
        )
        if src >= 0 and src not in prefetched and src in pinned_store:
            if cached_h_prev is not None and cached_h_prev[0] == src:
                return
            with torch.cuda.stream(copy_stream):
                if src in copy_events:
                    copy_stream.wait_event(copy_events[src])
                ev_s = xfer.record_copy_start(copy_stream)
                g_buf = pinned_store[src].to("cuda", non_blocking=True)
                ev_done = xfer.record_copy_end("h2d", ev_s, copy_stream, slot_bytes)
                if ev_done is None:
                    ev_done = torch.cuda.Event()
                    ev_done.record(copy_stream)
            prefetched[src] = (g_buf, ev_done)

    def fetch_pinned_or_gpu(idx: int, *, pop_gpu: bool = True) -> torch.Tensor:
        nonlocal cached_h_prev
        if cached_h_prev is not None and cached_h_prev[0] == idx:
            t_ret = cached_h_prev[1]
            if pop_gpu:
                cached_h_prev = None
            return t_ret
        if idx in gpu_store:
            return gpu_store.pop(idx) if pop_gpu else gpu_store[idx]
        if idx in prefetched:
            g_buf, ev = prefetched.pop(idx)
            xfer.wait_with_timing("h2d", compute_stream, ev)
            g_buf.record_stream(compute_stream)
            if pop_gpu:
                pinned_store.pop(idx, None)
            return g_buf
        # Stream-serialized H2D path (used at 842K when prefetch_enabled=False)
        t_cpu = pinned_store.pop(idx) if pop_gpu else pinned_store[idx]
        if idx in copy_events:
            xfer.wait_with_timing("h2d", compute_stream, copy_events[idx])
        ev_s = xfer.record_copy_start(compute_stream)
        g_buf = t_cpu.to("cuda", non_blocking=True)
        xfer.record_copy_end("h2d", ev_s, compute_stream, slot_bytes)
        return g_buf

    maybe_prefetch(n_L - 1)
    for pos in reversed(range(n_L)):
        li = layer_indices[pos]
        layer = layers[li]
        meta = layer_saved[pos]

        if pos in stored_set:
            h_in = fetch_pinned_or_gpu(pos, pop_gpu=True)
            maybe_prefetch(pos - 1)
        else:
            prev = pos - 1
            h_prev = fetch_pinned_or_gpu(prev, pop_gpu=(prev not in gpu_store))
            if prev not in gpu_store:
                cached_h_prev = (prev, h_prev)
            maybe_prefetch(pos - 2)
            prev_li = layer_indices[prev]
            prev_layer = layers[prev_li]
            if prev_layer.layer_type == "linear_attention":
                h_in, _ = gdn_layer_forward_segmented(
                    prev_layer, h_prev, seg_size=seg_size, delta_fn=delta_fn,
                    layer_idx=prev_li, moe_route_ctx=moe_route_ctx,
                )
            else:
                h_in, _ = qsa_layer_forward_segmented(
                    prev_layer, h_prev, cos_gpu, sin_gpu,
                    seg_size=seg_size, indexer_tf32=indexer_tf32, check_lse_finite=check_lse_finite,
                    cached_topg=layer_saved[prev]["topg"].cuda() if layer_saved[prev]["topg"] is not None else None,
                    layer_idx=prev_li, moe_route_ctx=moe_route_ctx,
                )

        if layer.layer_type == "linear_attention":
            gdn_layer_backward_segmented(
                layer, h_in, dh, meta, delta_fn=delta_fn,
                layer_idx=li, moe_route_ctx=moe_route_ctx,
            )
        else:
            qsa_layer_backward_segmented(
                layer, h_in, dh, cos_gpu, sin_gpu, meta, seg_size=seg_size, check_lse_finite=check_lse_finite,
                layer_idx=li, moe_route_ctx=moe_route_ctx,
            )

        del h_in
        layer_saved[pos] = {}

    if cached_h_prev is not None:
        del cached_h_prev
    del dh, gpu_store, pinned_store, prefetched, copy_events, layer_saved
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    # Safe to release all manual pinned-pool slots ONLY after full device synchronize!
    if pinned_pool is not None:
        pinned_pool.release_all()

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    peak_reserved = round(torch.cuda.max_memory_reserved() / (1024**3), 2)
    transfer_stats = xfer.summarize_after_sync()

    if moe_route_ctx is not None:
        moe_route_ctx.capture = prev_capture

    result: dict[str, Any] = {
        "loss": round(loss_val, 6),
        "n_sup": n_sup,
        "T": T,
        "wall_s": round(wall_s, 3),
        "context_tok_s": round(T / max(wall_s, 1e-6), 1),
        "sup_tok_s": round(n_sup / max(wall_s, 1e-6), 1),
        "peak_vram_alloc_gib": peak_alloc,
        "peak_vram_reserved_gib": peak_reserved,
        "layer_boundary_gib": round(h_gib, 3),
        "pinned_host_gib": round(len(host_stored) * h_gib, 2),
        "gpu_slots": len(gpu_stored),
        "host_slots": len(host_stored),
        "skipped_layers": n_L - len(stored_set),
        "prefetch_enabled": prefetch_enabled,
        "transfers": transfer_stats,
    }
    if capture_qsa_routes:
        result["qsa_routes"] = captured_qsa
    if moe_route_ctx is not None and moe_route_ctx.capture:
        result["moe_routes"] = moe_route_ctx.get_captured_routes()
        result["moe_weights"] = moe_route_ctx.get_captured_weights()
    return result


@torch.no_grad()
def run_r9_stack_logprobs_and_routes(
    layers: nn.ModuleList,
    layer_indices: list[int],
    hc_mixer: nn.Module,
    lm_head: nn.Module,
    h15: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    delta_fn: Any,
    response_mask: torch.Tensor | None = None,
    seg_size: int = 32768,
    ce_chunk_toks: int = 2048,
    indexer_tf32: bool = False,
    check_lse_finite: bool = False,
    replay_topg: dict[int, torch.Tensor] | None = None,
    moe_route_ctx: MoERouteContext | None = None,
    capture_qsa_routes: bool = True,
    vocab_probe_positions: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Forward-only R9 suffix scoring for cross-engine logprob forensics, route capture, and E_update.

    Computes exact FP32 next-token log-probabilities without backward activation storage or
    materializing `[T, V]` FP32 logits. Works on CUDA (H200) or CPU (unit tests).
    """
    dev = lm_head.weight.device
    h_cur = h15.to(device=dev, non_blocking=(dev.type == "cuda"))
    T = int(h_cur.shape[1])
    cos_dev = cos.to(device=dev)
    sin_dev = sin.to(device=dev)

    if moe_route_ctx is not None:
        moe_route_ctx.reset_all()

    t0 = time.perf_counter()
    captured_qsa: dict[int, torch.Tensor] = {}
    for li in layer_indices:
        layer = layers[li]
        if layer.layer_type == "linear_attention":
            h_cur, _ = gdn_layer_forward_segmented(
                layer, h_cur, seg_size=seg_size, delta_fn=delta_fn,
                layer_idx=li, moe_route_ctx=moe_route_ctx,
            )
        else:
            injected_topg = (
                _align_replay_topg_to_seq_len(replay_topg[li], T, dev)
                if (replay_topg is not None and li in replay_topg)
                else None
            )
            h_cur, meta = qsa_layer_forward_segmented(
                layer,
                h_cur,
                cos_dev,
                sin_dev,
                seg_size=seg_size,
                indexer_tf32=indexer_tf32,
                check_lse_finite=check_lse_finite,
                cached_topg=injected_topg,
                layer_idx=li,
                moe_route_ctx=moe_route_ctx,
            )
            if capture_qsa_routes and meta.get("topg") is not None:
                captured_qsa[li] = meta["topg"].clone()

    logprobs, vocab_probes = chunked_next_token_logprobs(
        h_cur,
        hc_mixer,
        lm_head,
        token_ids,
        response_mask=response_mask,
        chunk_toks=ce_chunk_toks,
        seg_mixer=seg_size,
        vocab_probe_positions=vocab_probe_positions,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    out: dict[str, Any] = {
        "logprobs": logprobs,
        "vocab_probes": vocab_probes,
        "qsa_routes": captured_qsa,
        "T": T,
        "wall_s": round(wall_s, 4),
    }
    if moe_route_ctx is not None and moe_route_ctx.capture:
        out["moe_routes"] = moe_route_ctx.get_captured_routes()
        out["moe_weights"] = moe_route_ctx.get_captured_weights()
    return out
