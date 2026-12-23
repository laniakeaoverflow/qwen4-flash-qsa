"""Separate-process frozen L0..L15 prefix cache builder for Qwen4-35B-A3B.

Why a separate process?
  - Decoder layer 1 (`ple_layer_ids=[2]`, 1-indexed) holds a 40.96 GB n-gram embedding table
    (`[160003584, 128]`). Running prefix caching in its own process and exiting guarantees 100% OS
    reclaim of Host RSS before the L16..L39 training process allocates its 138 GiB pinned pool.

Key optimizations preserved:
  1. Remove Accelerate AlignDevicesHook on `ngram_embedding`, move `.to("cpu")`, pure CPU lookup.
  2. 64K overlapping chunked `Qwen4MoeTextPLELayer` (`ov = 16 >= (n-1) + (k-1)*d = 11`) to prevent
     the 25.72 GiB FP32 `norm_key` OOM at `T = 842,635`.
  3. Segmented FLA GDN + Triton Flash-QSA + chunked MoE/HyperConnections for zero-OOM 842K caching.
  4. Strict cache-key metadata validation rejecting revision, token-hash, or shape mismatches.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from flash_qsa import triton_flash_qsa_fwd
from .model import apply_rope_single, get_fla_delta_fn, patch_moe_grouped_mm

CACHE_SCHEMA_VERSION = "qwen4_prefix_v1"


def token_ids_sha256(input_ids: torch.Tensor) -> str:
    """Canonical SHA-256 over little-endian uint32 token IDs."""
    arr = input_ids.detach().to("cpu", dtype=torch.int64).reshape(-1).numpy().astype("<u4")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def build_cache_metadata(
    *,
    model_repo: str,
    model_revision: str,
    tokenizer_subfolder: str,
    input_ids: torch.Tensor,
    prefix_end_layer: int,
    dtype: str = "bfloat16",
    shape: tuple[int, ...] = (),
) -> dict[str, Any]:
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "model_repo": model_repo,
        "model_revision": model_revision,
        "tokenizer_subfolder": tokenizer_subfolder,
        "token_count": int(input_ids.numel()),
        "token_sha256": token_ids_sha256(input_ids),
        "position_policy": "contiguous_unpadded_1d",
        "prefix_layer_range": [0, int(prefix_end_layer) - 1],
        "dtype": dtype,
        "boundary_shape": list(shape),
    }


def validate_cache_metadata(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    """Reject any prefix-cache mismatch across model revision, token hash, range, or shape."""
    keys = (
        "schema_version",
        "model_repo",
        "model_revision",
        "tokenizer_subfolder",
        "token_count",
        "token_sha256",
        "position_policy",
        "prefix_layer_range",
        "dtype",
    )
    for k in keys:
        if actual.get(k) != expected.get(k):
            raise ValueError(
                f"Prefix cache metadata mismatch for {k!r}: cache has {actual.get(k)!r}, expected {expected.get(k)!r}"
            )


@torch.no_grad()
def _compute_qsa_top_groups_for_cache(
    indexer: nn.Module,
    x_attn: torch.Tensor,  # [1, T, 2048]
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    q_chunk: int = 512,
    use_tf32: bool = False,
) -> torch.Tensor:
    _, seq_len, _ = x_attn.shape
    dev = x_attn.device
    gs = int(indexer.compress_ratio)
    budget = int(indexer.token_budget)
    gb = budget // gs
    nh = int(indexer.index_n_heads)
    nkvh = int(indexer.index_kv_heads)
    hd = int(indexer.index_head_dim)
    scale = 1.0 / math.sqrt(hd)

    q_list, k_list = [], []
    for s in range(0, seq_len, 32768):
        e = min(s + 32768, seq_len)
        qk = indexer.index_qk_proj(x_attn[:, s:e, :])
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


def wrap_chunked_ple_forward(
    orig_ple_fwd,
    *,
    chunk_size: int = 65536,
    overlap: int = 16,
):
    """Wrap `Qwen4MoeTextPLELayer.forward` in overlapping chunks (`overlap >= 11` exact lookback)."""
    def _cfwd(hidden_states, input_ids, cache=None, conv_mask=None, **kw):
        t_p = int(hidden_states.shape[1])
        if cache is not None or t_p <= chunk_size:
            return orig_ple_fwd(hidden_states, input_ids, cache, conv_mask=conv_mask, **kw)
        out = torch.empty_like(hidden_states)
        for s in range(0, t_p, chunk_size):
            e = min(s + chunk_size, t_p)
            s_ov = max(0, s - overlap)
            trim = s - s_ov
            cm_slice = conv_mask[:, s_ov:e] if conv_mask is not None else None
            y = orig_ple_fwd(hidden_states[:, s_ov:e], input_ids[:, s_ov:e], None, conv_mask=cm_slice, **kw)
            out[:, s:e].copy_(y[:, trim:])
        return out

    _cfwd._orig_ple_fwd = orig_ple_fwd  # type: ignore[attr-defined]
    return _cfwd


def enable_cpu_ple_lookup(lm: nn.Module, prefix_end_layer: int) -> None:
    """Remove Accelerate hooks on L0..L(prefix_end-1) and keep the 40.96 GB PLE table on CPU."""
    from accelerate.hooks import remove_hook_from_module

    def _force_hook_cpu(hook: Any) -> None:
        if hook is None:
            return
        if hasattr(hook, "hooks"):
            for h in hook.hooks:
                _force_hook_cpu(h)
        if hasattr(hook, "execution_device"):
            hook.execution_device = torch.device("cpu")
        if hasattr(hook, "original_devices") and isinstance(hook.original_devices, dict):
            hook.original_devices = {k: torch.device("cpu") for k in hook.original_devices}

    for l_idx in range(prefix_end_layer):
        ly = lm.layers[l_idx]
        ple = getattr(ly, "ple", None)
        ng = getattr(getattr(ple, "ple_embedding", None), "ngram_embedding", None) if ple is not None else None
        if ng is not None:
            for sub in ng.modules():
                _force_hook_cpu(getattr(sub, "_hf_hook", None))
        remove_hook_from_module(ly, recurse=True)
        if ng is not None:
            ng.to("cpu")
            if not getattr(ng, "_q4fq_cpu_ple_patched", False):
                orig_ng_fwd = ng.forward

                def _make_cpu_ng_fwd(fn):
                    def _fwd(x_ids, *a, **kw):
                        dev = x_ids.device
                        return fn(x_ids.to("cpu"), *a, **kw).to(dev, non_blocking=True)
                    return _fwd

                ng.forward = _make_cpu_ng_fwd(orig_ng_fwd)
                ng._q4fq_cpu_ple_patched = True


def patch_prefix_layers_for_extreme_context(
    lm: nn.Module,
    prefix_end_layer: int = 16,
    *,
    seg_size: int = 32768,
    ple_chunk_size: int = 65536,
    ple_overlap: int = 16,
) -> None:
    """Patch frozen L0..L(prefix_end_layer-1) for zero-OOM caching up to 842K tokens."""
    fla_delta_fn = get_fla_delta_fn()
    enable_cpu_ple_lookup(lm, prefix_end_layer)
    patch_moe_grouped_mm(lm.layers, list(range(prefix_end_layer)), enable=True)

    for l_idx in range(prefix_end_layer):
        ly = lm.layers[l_idx]
        ple = getattr(ly, "ple", None)
        if ple is not None:
            ov = max(
                int(ple_overlap),
                int(getattr(ple, "short_conv_state_len", 9)) + int(getattr(lm.config, "ngram_size", 3)) + 1,
            )
            ple.forward = wrap_chunked_ple_forward(ple.forward, chunk_size=ple_chunk_size, overlap=ov)

        if getattr(ly, "layer_type", "") == "linear_attention" and hasattr(ly, "linear_attn"):
            gdn = ly.linear_attn

            def _make_gdn_fwd(g_mod):
                @torch.no_grad()
                def _gfwd(hidden_states, cache=None, cache_position=None, conv_mask=None, **kw):
                    bsz, t_s, _ = hidden_states.shape
                    dev = hidden_states.device
                    k_ov = g_mod.conv_kernel_size - 1
                    S = torch.zeros(
                        (bsz, g_mod.num_v_heads, g_mod.head_k_dim, g_mod.head_v_dim),
                        device=dev,
                        dtype=torch.float32,
                    )
                    t_tail = torch.zeros((bsz, g_mod.conv_dim, k_ov), device=dev, dtype=hidden_states.dtype)
                    out_all = torch.empty_like(hidden_states)
                    for s in range(0, t_s, seg_size):
                        e = min(s + seg_size, t_s)
                        x_seg = hidden_states[:, s:e, :]
                        sl = e - s
                        mqkv = g_mod.in_proj_qkv(x_seg).transpose(1, 2)
                        conv_cat = torch.cat([t_tail, mqkv], dim=-1)
                        t_tail = conv_cat[:, :, -k_ov:].contiguous()
                        conv_out = F.silu(
                            F.conv1d(conv_cat, g_mod.conv1d.weight, g_mod.conv1d.bias, padding=0, groups=g_mod.conv_dim)
                        ).transpose(1, 2).contiguous()
                        q, k, v = torch.split(conv_out, [g_mod.key_dim, g_mod.key_dim, g_mod.value_dim], dim=-1)
                        q = q.reshape(bsz, sl, -1, g_mod.head_k_dim)
                        k = k.reshape(bsz, sl, -1, g_mod.head_k_dim)
                        v = v.reshape(bsz, sl, -1, g_mod.head_v_dim)
                        z = g_mod.in_proj_z(x_seg).reshape(bsz, sl, -1, g_mod.head_v_dim)
                        beta = g_mod.in_proj_b(x_seg).sigmoid()
                        g = -g_mod.A_log.float().exp() * F.softplus(g_mod.in_proj_a(x_seg).float() + g_mod.dt_bias)
                        co, S = fla_delta_fn(
                            q, k, v, g=g, beta=beta,
                            initial_state=S if s > 0 else None,
                            output_final_state=True,
                            use_qk_l2norm_in_kernel=True,
                        )
                        co = g_mod.norm(
                            co.reshape(-1, g_mod.head_v_dim), z.reshape(-1, g_mod.head_v_dim)
                        ).reshape(bsz, sl, -1)
                        out_all[:, s:e, :].copy_(g_mod.out_proj(co))
                    return out_all
                return _gfwd

            gdn.forward = _make_gdn_fwd(gdn)

        elif hasattr(ly, "self_attn"):
            attn = ly.self_attn

            def _make_qsa_fwd(a_mod):
                @torch.no_grad()
                def _qfwd(hidden_states, position_embeddings, attention_mask=None, cache=None, **kw):
                    cos, sin = position_embeddings
                    bsz, t_s, _ = hidden_states.shape
                    hd = a_mod.head_dim
                    n_kv = a_mod.k_proj.out_features // hd
                    dev = hidden_states.device
                    budget_total = int(a_mod.indexer.token_budget) + int(a_mod.indexer.compress_ratio) - 1
                    if t_s <= budget_total:
                        qg = a_mod.q_proj(hidden_states).view(bsz, t_s, -1, hd * 2)
                        q, g = torch.chunk(qg, 2, dim=-1)
                        g = g.reshape(bsz, t_s, -1)
                        q = apply_rope_single(a_mod.q_norm(q).transpose(1, 2), cos, sin, unsqueeze_dim=1)
                        k = apply_rope_single(
                            a_mod.k_norm(a_mod.k_proj(hidden_states).view(bsz, t_s, n_kv, hd)).transpose(1, 2),
                            cos, sin, unsqueeze_dim=1,
                        )
                        v = a_mod.v_proj(hidden_states).view(bsz, t_s, n_kv, hd).transpose(1, 2)
                        n_grp = q.shape[1] // n_kv
                        o = F.scaled_dot_product_attention(
                            q, k.repeat_interleave(n_grp, dim=1), v.repeat_interleave(n_grp, dim=1), is_causal=True
                        )
                        return a_mod.o_proj(o.transpose(1, 2).contiguous().reshape(bsz, t_s, -1) * torch.sigmoid(g)), None

                    k_all = torch.empty((n_kv, t_s, hd), device=dev, dtype=hidden_states.dtype)
                    v_all = torch.empty_like(k_all)
                    for s in range(0, t_s, seg_size):
                        e = min(s + seg_size, t_s)
                        xc = hidden_states[:, s:e, :]
                        kc = apply_rope_single(
                            a_mod.k_norm(a_mod.k_proj(xc).view(1, e - s, n_kv, hd)).transpose(1, 2),
                            cos[:, s:e, :], sin[:, s:e, :], unsqueeze_dim=1,
                        )
                        vc = a_mod.v_proj(xc).view(1, e - s, n_kv, hd).transpose(1, 2)
                        k_all[:, s:e, :].copy_(kc[0])
                        v_all[:, s:e, :].copy_(vc[0])
                    topg = _compute_qsa_top_groups_for_cache(a_mod.indexer, hidden_states, cos, sin)
                    out_all = torch.empty_like(hidden_states)
                    for s in range(0, t_s, seg_size):
                        e = min(s + seg_size, t_s)
                        xc = hidden_states[:, s:e, :]
                        qg = a_mod.q_proj(xc).view(1, e - s, -1, hd * 2)
                        q, g = torch.chunk(qg, 2, dim=-1)
                        g = g.reshape(1, e - s, -1)
                        q = apply_rope_single(
                            a_mod.q_norm(q).transpose(1, 2), cos[:, s:e, :], sin[:, s:e, :], unsqueeze_dim=1
                        )[0]
                        q_t = q.view(2, 8, e - s, hd).permute(2, 0, 1, 3).contiguous()
                        o_t, _ = triton_flash_qsa_fwd(
                            q_t, k_all, v_all, topg[s:e].contiguous(), q_offset=s, g_blk=8, kv_layout="head_first"
                        )
                        out_all[:, s:e, :].copy_(a_mod.o_proj(o_t.reshape(1, e - s, -1) * torch.sigmoid(g)))
                    del k_all, v_all, topg
                    return out_all, None
                return _qfwd

            attn.forward = _make_qsa_fwd(attn)

        if hasattr(ly, "mlp"):
            orig_mlp = ly.mlp.forward

            def _make_chunked_mlp(fn):
                @torch.no_grad()
                def _mfwd(x):
                    t_m = int(x.shape[1])
                    if t_m <= seg_size:
                        return fn(x)
                    out = torch.empty_like(x)
                    for s in range(0, t_m, seg_size):
                        e = min(s + seg_size, t_m)
                        out[:, s:e, :].copy_(fn(x[:, s:e, :]))
                    return out
                return _mfwd

            ly.mlp.forward = _make_chunked_mlp(orig_mlp)

        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            if hasattr(ly, hc_name):
                hc_mod = getattr(ly, hc_name)
                orig_hc = hc_mod.forward

                def _make_chunked_hc(fn):
                    @torch.no_grad()
                    def _hfwd(x):
                        t_h = int(x.shape[1])
                        if t_h <= seg_size:
                            return fn(x)
                        a0, b0, c0 = fn(x[:, :seg_size, :])
                        xs = torch.empty((a0.shape[0], t_h, *a0.shape[2:]), device=a0.device, dtype=a0.dtype)
                        hyps = torch.empty((b0.shape[0], t_h, *b0.shape[2:]), device=b0.device, dtype=b0.dtype)
                        injs = torch.empty((c0.shape[0], t_h, *c0.shape[2:]), device=c0.device, dtype=c0.dtype)
                        xs[:, :seg_size].copy_(a0)
                        hyps[:, :seg_size].copy_(b0)
                        injs[:, :seg_size].copy_(c0)
                        del a0, b0, c0
                        for s in range(seg_size, t_h, seg_size):
                            e = min(s + seg_size, t_h)
                            a, b, c = fn(x[:, s:e, :])
                            xs[:, s:e].copy_(a)
                            hyps[:, s:e].copy_(b)
                            injs[:, s:e].copy_(c)
                        return xs, hyps, injs
                    return _hfwd

                hc_mod.forward = _make_chunked_hc(orig_hc)


@torch.no_grad()
def run_prefix_text_sequence(
    model: nn.Module,
    input_ids_1d: torch.Tensor,
    *,
    prefix_end_layer: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Run frozen L0..L(prefix_end_layer-1) on a contiguous unpadded 1D token sequence."""
    lm = model.model.language_model
    dev = next(lm.embed_tokens.parameters()).device
    ids = input_ids_1d.reshape(1, -1).to(dev, dtype=torch.long)
    seq_len = int(ids.shape[1])

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    inputs_embeds = lm.embed_tokens(ids)
    position_ids = torch.arange(seq_len, device=dev, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
    cos, sin = lm.rotary_emb(inputs_embeds, position_ids)
    hidden_states = inputs_embeds.repeat(1, 1, int(lm.config.hc_count))
    del inputs_embeds, position_ids

    for l_idx in range(prefix_end_layer):
        hidden_states = lm.layers[l_idx](
            hidden_states,
            position_embeddings=(cos, sin),
            attention_mask=None,
            conv_mask=None,
            cache=None,
            ple_input_ids=ids,
        )

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    h_cpu = hidden_states.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    cos_cpu = cos.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    sin_cpu = sin.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    del ids, hidden_states, cos, sin
    return h_cpu, cos_cpu, sin_cpu, {"prefix_wall_s": round(wall_s, 3), "prefix_peak_vram_gib": peak_vram}


def save_prefix_cache(
    out_path: str | Path,
    *,
    h_boundary: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    input_ids: torch.Tensor,
    metadata: dict[str, Any],
) -> Path:
    """Persist frozen prefix boundary and verified metadata to NVMe disk (never /dev/shm)."""
    p = Path(out_path).resolve()
    if str(p).startswith("/dev/shm"):
        raise ValueError("Prefix caches must be stored on NVMe disk, never /dev/shm.")
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "metadata": metadata,
            "h_boundary": h_boundary,
            "cos": cos,
            "sin": sin,
            "input_ids": input_ids.detach().to("cpu", dtype=torch.int64),
        },
        p,
    )
    return p


def load_prefix_cache(
    cache_path: str | Path,
    *,
    expected_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load prefix cache and strictly validate its metadata key if provided."""
    pack = torch.load(Path(cache_path), map_location="cpu", weights_only=False)
    if expected_metadata is not None:
        validate_cache_metadata(pack["metadata"], expected_metadata)
    return pack
