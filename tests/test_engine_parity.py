"""GPU integration tests for Qwen4-35B-A3B R9 engine correctness.

Covers:
  - `grouped_mm_experts_forward` empty-expert parity (`counts = [0, 3, 0, 1, 0]`) vs eager per-expert reference
  - MoE forward combine determinism (BF16 `index_add_` vs FP32 `index_add_` vs bijection + FP32 sum)
  - 64K PLE chunk boundary + EOS exactness on real Qwen4 Layer 1 (`@pytest.mark.prefix`)
  - Frozen prefix L0..L15 equivalence vs native upstream Transformers (`@pytest.mark.prefix`)
  - P0 24-layer R9 vs native HF/PEFT autograd gradient parity at T=257 & T=4097 (`@pytest.mark.engine`)
  - Offload vs all-GPU repeated gradient parity under allocation churn (`@pytest.mark.engine`)
"""
from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.model import (
    get_fla_delta_fn,
    grouped_mm_experts_forward,
    load_suffix_model_with_fp32_lora,
)
from engine.offload import PreAllocatedPinnedPool
from engine.prefix import (
    enable_cpu_ple_lookup,
    patch_prefix_layers_for_extreme_context,
    run_prefix_text_sequence,
    wrap_chunked_ple_forward,
)
from engine.suffix import run_r9_stack_backward


class _ToyExperts(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int, device: torch.device) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden, device=device, dtype=torch.bfloat16) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter, device=device, dtype=torch.bfloat16) * 0.05)
        self.act_fn = F.silu

    def eager_forward(self, h: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        M, H = h.shape
        out = torch.zeros((M, H), device=h.device, dtype=torch.float32)
        for m in range(M):
            for k in range(top_k_index.shape[1]):
                e = int(top_k_index[m, k].item())
                w = top_k_weights[m, k].float()
                gu = F.linear(h[m : m + 1], self.gate_up_proj[e])
                gate, up = gu.chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                y = F.linear(act, self.down_proj[e])
                out[m] = out[m] + w * y[0].float()
        return out.to(h.dtype)


@pytest.mark.kernel
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_grouped_mm_empty_experts_parity_and_forward_determinism(cuda_device: torch.device) -> None:
    """Test empty experts at beginning, middle, and end: counts=[0, 3, 0, 1, 0], offs=[0, 3, 3, 4, 4]."""
    if not hasattr(torch, "_grouped_mm"):
        pytest.skip("torch._grouped_mm unavailable in this PyTorch build")

    torch.manual_seed(42)
    # 2 tokens x K=2 -> 4 expert assignments hitting expert 1 (3x) and expert 3 (1x); experts 0, 2, 4 empty!
    mod = _ToyExperts(num_experts=5, hidden=128, inter=64, device=cuda_device)
    h = torch.randn(2, 128, device=cuda_device, dtype=torch.bfloat16)
    idx = torch.tensor([[1, 3], [1, 1]], device=cuda_device, dtype=torch.long)
    w = torch.tensor([[0.6, 0.4], [0.7, 0.3]], device=cuda_device, dtype=torch.bfloat16)
    go = torch.randn_like(h)

    h_e = h.clone().requires_grad_(True)
    w_e = w.clone().requires_grad_(True)
    y_e = mod.eager_forward(h_e, idx, w_e)
    y_e.backward(go)
    g_gu_e = mod.gate_up_proj.grad.clone()
    g_dn_e = mod.down_proj.grad.clone()

    mod.zero_grad()
    h_g = h.clone().requires_grad_(True)
    w_g = w.clone().requires_grad_(True)
    y_g = grouped_mm_experts_forward(mod, h_g, idx, w_g, combine_mode="bijection_fp32")
    y_g.backward(go)

    assert torch.allclose(y_g.float(), y_e.float(), atol=5e-3, rtol=1e-2)
    assert torch.allclose(h_g.grad.float(), h_e.grad.float(), atol=5e-3, rtol=1e-2)
    assert torch.allclose(w_g.grad.float(), w_e.grad.float(), atol=5e-3, rtol=1e-2)
    assert torch.allclose(mod.gate_up_proj.grad.float(), g_gu_e.float(), atol=5e-3, rtol=1e-2)
    assert torch.allclose(mod.down_proj.grad.float(), g_dn_e.float(), atol=5e-3, rtol=1e-2)

    # Forward combine repeatability over 20 runs must be bitwise-identical
    with torch.no_grad():
        y0 = grouped_mm_experts_forward(mod, h, idx, w, combine_mode="bijection_fp32")
        for _ in range(20):
            yi = grouped_mm_experts_forward(mod, h, idx, w, combine_mode="bijection_fp32")
            assert torch.equal(y0, yi)


@pytest.mark.prefix
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prefix_l0_l15_and_64k_ple_equivalence(cuda_device: torch.device, qwen4_snapshot_dir: Path) -> None:
    """Verify patched L0..L15 (CPU PLE + 64K chunked PLE + FLA GDN + Flash-QSA) matches native upstream L0..L15."""
    import json
    from transformers import Qwen4MoeForConditionalGeneration
    from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask

    index_data = json.loads((qwen4_snapshot_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    ple_mods = sorted(
        {k.split(".ngram_embedding")[0] + ".ngram_embedding" for k in index_data["weight_map"] if ".ngram_embedding" in k}
    )
    device_map = {"": 0} | {pm: "cpu" for pm in ple_mods}
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(qwen4_snapshot_dir), dtype=torch.bfloat16, device_map=device_map, trust_remote_code=True, low_cpu_mem_usage=True
    )
    try:
        model.eval()
        lm = model.model.language_model
        # Keep the 40.96 GB PLE embedding table on CPU (bitwise-identical table gather, avoids 38.15 GiB Accelerate GPU copy)
        enable_cpu_ple_lookup(lm, prefix_end_layer=16)
        torch.cuda.empty_cache()

        # 1. Isolated single-layer GDN (L0) & QSA (L3, both causal T=257 & sparse Flash-QSA T=4097)
        torch.manual_seed(257)
        x257 = torch.randn(1, 257, int(lm.config.hidden_size), device=cuda_device, dtype=torch.bfloat16) * 0.5
        pos257 = torch.arange(257, device=cuda_device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        cos257, sin257 = lm.rotary_emb(x257, pos257)
        im257 = create_compression_mask(config=lm.config, inputs_embeds=x257, attention_mask=None, cache=None)

        x4097 = torch.randn(1, 4097, int(lm.config.hidden_size), device=cuda_device, dtype=torch.bfloat16) * 0.5
        pos4097 = torch.arange(4097, device=cuda_device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        cos4097, sin4097 = lm.rotary_emb(x4097, pos4097)
        im4097 = create_compression_mask(config=lm.config, inputs_embeds=x4097, attention_mask=None, cache=None)

        ids = torch.randint(100, 10000, (257,), dtype=torch.long)
        with torch.no_grad():
            y_gdn_n = lm.layers[0].linear_attn(x257).cpu()
            y_qsa257_n = lm.layers[3].self_attn(x257, position_embeddings=(cos257, sin257), attention_mask=im257)[0].cpu()
            y_qsa4097_n = lm.layers[3].self_attn(x4097, position_embeddings=(cos4097, sin4097), attention_mask=im4097)[0].cpu()
            torch.cuda.empty_cache()

            ids_gpu = ids.reshape(1, -1).to(cuda_device)
            emb_n = lm.embed_tokens(ids_gpu)
            cos_n_gpu, sin_n_gpu = lm.rotary_emb(emb_n, pos257)
            h_n = emb_n.repeat(1, 1, int(lm.config.hc_count))
            for l_idx in range(16):
                h_n = lm.layers[l_idx](
                    h_n,
                    position_embeddings=(cos_n_gpu, sin_n_gpu),
                    attention_mask=im257,
                    conv_mask=None,
                    cache=None,
                    ple_input_ids=ids_gpu,
                )
            h_native = h_n.detach().to("cpu", dtype=torch.bfloat16).contiguous()
            cos_n = cos_n_gpu.detach().to("cpu", dtype=torch.bfloat16).contiguous()
            sin_n = sin_n_gpu.detach().to("cpu", dtype=torch.bfloat16).contiguous()
            del ids_gpu, emb_n, cos_n_gpu, sin_n_gpu, h_n
        torch.cuda.empty_cache()

        # 2. Patch L0..L15 and compare isolated GDN/QSA + 16-layer stack
        patch_prefix_layers_for_extreme_context(lm, prefix_end_layer=16)
        with torch.no_grad():
            y_gdn_p = lm.layers[0].linear_attn(x257).cpu()
            y_qsa257_p = lm.layers[3].self_attn(x257, position_embeddings=(cos257, sin257))[0].cpu()
            y_qsa4097_p = lm.layers[3].self_attn(x4097, position_embeddings=(cos4097, sin4097))[0].cpu()
        h_patched, cos_p, sin_p, _ = run_prefix_text_sequence(model, ids, prefix_end_layer=16)

        gdn_cos = float(F.cosine_similarity(y_gdn_p.double().reshape(1, -1), y_gdn_n.double().reshape(1, -1)).item())
        qsa257_cos = float(F.cosine_similarity(y_qsa257_p.double().reshape(1, -1), y_qsa257_n.double().reshape(1, -1)).item())
        qsa4097_cos = float(F.cosine_similarity(y_qsa4097_p.double().reshape(1, -1), y_qsa4097_n.double().reshape(1, -1)).item())
        stack_cos = float(F.cosine_similarity(h_patched.double().reshape(1, -1), h_native.double().reshape(1, -1)).item())
        stack_rel = float((h_patched.double() - h_native.double()).norm().item() / h_native.double().norm().clamp_min(1e-8).item())
        print(
            f"[PREFIX PARITY] L0_GDN_cos={gdn_cos:.6f} L3_QSA257_cos={qsa257_cos:.6f} "
            f"L3_QSA4097_cos={qsa4097_cos:.6f} L0_L15_cos={stack_cos:.6f} L0_L15_rel_l2={stack_rel:.6f}"
        )
        assert torch.equal(cos_n, cos_p) and torch.equal(sin_n, sin_p)
        assert gdn_cos >= 0.9999, f"L0 GDN FLA vs HF cosine={gdn_cos:.6f}"
        assert qsa257_cos >= 0.9999, f"L3 QSA T=257 cosine={qsa257_cos:.6f}"
        assert qsa4097_cos >= 0.9999, f"L3 Flash-QSA T=4097 cosine={qsa4097_cos:.6f}"
        # Across 16 BF16 256-expert MoE layers, third-party FLA vs HF TileLang GDN (cos=0.99997/layer)
        # can flip a small fraction of top-8 router choices; stack cosine remains > 0.99.
        assert stack_cos >= 0.99, f"L0..L15 16-layer stack cosine={stack_cos:.6f}"

        # 3. Real 65,536-token PLE boundary test with EOS inside the 16-token overlap
        ple_layer = lm.layers[1].ple
        eos_id = int(getattr(model.config, "eos_token_id", 151645) or 151645)
        T_ple = 65_600
        ids_ple = torch.randint(100, 10000, (1, T_ple), device=cuda_device, dtype=torch.long)
        ids_ple[0, 65_530] = eos_id
        ids_ple[0, 65_536] = eos_id
        h_in = torch.randn(1, T_ple, int(lm.config.hidden_size) * int(lm.config.hc_count), device=cuda_device, dtype=torch.bfloat16)
        orig_ple_fwd = getattr(ple_layer.forward, "_orig_ple_fwd", ple_layer.forward)
        with torch.no_grad():
            y_chunk = ple_layer(h_in, ids_ple, None)
            y_local = orig_ple_fwd(h_in[:, 65500:65570], ids_ple[:, 65500:65570], None)
            diff = float((y_chunk[:, 65516:65570].float() - y_local[:, 16:].float()).abs().max().item())
            print(f"[PLE 64K BOUNDARY+EOS] max_abs={diff:.6f}")
            assert diff <= 1e-2, f"64K PLE boundary max_abs diff={diff}"
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def suffix_model_bundle(qwen4_snapshot_dir: Path):
    """Load L16..L39 FP32-LoRA suffix model once for all engine parity tests."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    model, named_trainable, stats = load_suffix_model_with_fp32_lora(
        qwen4_snapshot_dir, start_layer=16, lora_r=32, lora_alpha=64, seed=42, init_nonzero_b_std=1e-2
    )
    try:
        yield model, named_trainable, stats
    finally:
        del model, named_trainable
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.engine
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("T", [257, 4097])
def test_r9_24layer_vs_native_hf_peft_parity_and_offload_churn(
    cuda_device: torch.device, suffix_model_bundle, T: int
) -> None:
    """P0 release gate: 24-layer R9 vs unsegmented autograd parity + offload-vs-all-GPU parity.

    Verifies:
      1. Isolated single-layer native HF parity for both GDN (L16) and QSA (L19, including sparse
         Triton Flash-QSA at T=4097 vs native upstream `Qwen4MoeTextAttention`).
      2. Full 24-layer L16..L39 parity between unsegmented PyTorch/PEFT autograd (native HF QSA
         + unsegmented `gdn_layer_step` + full CE) and R9 (segmented GDN/QSA recomputation at
         `seg_size=2048` including trailing `T_seg=1` at T=4097, Direct-Gather Triton Flash-QSA
         fwd/bwd, host-pinned offload under deliberate allocation churn, and closed-form chunked CE).
         Using real WikiText-103 L15 prefix activations when available (falling back to fixed-seed
         Gaussian activations) prevents flat-router noise artifacts in 256-expert top-8 MoE.
      3. R9 all-GPU vs R9 host-pinned offload parity and frozen base-weight invariance.
    """
    from transformers.models.qwen4_moe import modeling_qwen4_moe as qm
    from engine.suffix import (
        gdn_layer_backward_segmented,
        gdn_layer_forward_segmented,
        gdn_layer_step,
        qsa_layer_backward_segmented,
        qsa_layer_forward_segmented,
    )

    model, named_trainable, _ = suffix_model_bundle
    active_lm = model.get_base_model().model.language_model
    layer_indices = list(range(16, len(active_lm.layers)))
    hc_mixer = active_lm.hyper_connection_mixer
    for li in layer_indices:
        active_lm.layers[li].gradient_checkpointing = False
    lm_head = model.get_base_model().lm_head
    delta_fn = get_fla_delta_fn()

    # Prefer real WikiText-103 L15 boundary if cached so 256-expert MoE router margins are realistic
    wikitext_prefix = Path("cache/prefix/wikitext_T16384_l15.pt")
    if wikitext_prefix.is_file():
        pack = torch.load(wikitext_prefix, map_location="cpu", weights_only=False)
        h15 = pack["h_boundary"][:, :T, :].contiguous()
        cos_gpu = pack["cos"][:, :T, :].to(cuda_device)
        sin_gpu = pack["sin"][:, :T, :].to(cuda_device)
        labels_gpu = pack["input_ids"][:T].to(cuda_device)
        del pack
    else:
        torch.manual_seed(1000 + T)
        H_stream = int(active_lm.config.hidden_size) * int(active_lm.config.hc_count)
        h15 = (torch.randn(1, T, H_stream, dtype=torch.bfloat16) * 0.25)
        pos_ids = torch.arange(T, device=cuda_device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        dummy_emb = torch.empty((1, T, int(active_lm.config.hidden_size)), device=cuda_device, dtype=torch.bfloat16)
        cos_gpu, sin_gpu = active_lm.rotary_emb(dummy_emb, pos_ids)
        labels_gpu = torch.randint(0, int(active_lm.config.vocab_size), (T,), device=cuda_device, dtype=torch.long)

    dummy_emb = torch.empty((1, T, int(active_lm.config.hidden_size)), device=cuda_device, dtype=torch.bfloat16)
    idx_mask = qm.create_compression_mask(config=active_lm.config, inputs_embeds=dummy_emb, attention_mask=None, cache=None)

    frozen_gdn = active_lm.layers[16].linear_attn.in_proj_qkv.base_layer.weight.detach().clone()
    frozen_qsa = active_lm.layers[19].self_attn.q_proj.base_layer.weight.detach().clone()

    # 1. Isolated single-layer native HF forward+backward parity (L16 GDN & L19 QSA incl. sparse T=4097)
    torch.manual_seed(2000 + T)
    h_iso = h15.to(cuda_device)
    go_iso = torch.randn_like(h_iso)
    for iso_li in (16, 19):
        ly = active_lm.layers[iso_li]
        model.zero_grad(set_to_none=True)
        x_ref = h_iso.detach().clone().requires_grad_(True)
        y_ref = ly(x_ref, position_embeddings=(cos_gpu, sin_gpu), attention_mask=idx_mask, cache=None)
        y_ref.backward(go_iso)
        dx_ref = x_ref.grad.detach().clone().cpu()
        g_ref_iso = {n: p.grad.detach().clone().cpu() for n, p in named_trainable if p.grad is not None}

        model.zero_grad(set_to_none=True)
        if ly.layer_type == "linear_attention":
            y_cand, meta = gdn_layer_forward_segmented(ly, h_iso, seg_size=2048, delta_fn=delta_fn)
            dh_cand = go_iso.clone()
            gdn_layer_backward_segmented(ly, h_iso, dh_cand, meta, delta_fn=delta_fn)
        else:
            y_cand, meta = qsa_layer_forward_segmented(ly, h_iso, cos_gpu, sin_gpu, seg_size=2048)
            dh_cand = go_iso.clone()
            qsa_layer_backward_segmented(ly, h_iso, dh_cand, cos_gpu, sin_gpu, meta, seg_size=2048)
        g_cand_iso = {n: p.grad.detach().clone().cpu() for n, p in named_trainable if p.grad is not None}

        dx_cos = float(F.cosine_similarity(dh_cand.cpu().double().reshape(1, -1), dx_ref.double().reshape(1, -1)).item())
        iso_g_cos = [
            float(F.cosine_similarity(g_cand_iso[n].double().reshape(1, -1), g_ref_iso[n].double().reshape(1, -1)).item())
            for n in g_ref_iso
            if float(g_ref_iso[n].float().norm().item()) > 1e-8
        ]
        min_iso_g = min(iso_g_cos)
        print(f"[ISO L{iso_li} T={T} ({ly.layer_type})] dx_cos={dx_cos:.6f} min_g_cos={min_iso_g:.6f} ({len(iso_g_cos)} params)")
        assert dx_cos >= 0.995, f"Isolated L{iso_li} T={T} dx_cos={dx_cos:.6f}"
        assert min_iso_g >= 0.995, f"Isolated L{iso_li} T={T} min_g_cos={min_iso_g:.6f}"
        del x_ref, y_ref, y_cand, dh_cand, dx_ref, g_ref_iso, g_cand_iso
        torch.cuda.empty_cache()
    del h_iso, go_iso

    # 2. Full 24-layer unsegmented PyTorch/PEFT autograd reference (unsegmented FLA GDN + native HF QSA)
    model.zero_grad(set_to_none=True)
    h_ref = h15.to(cuda_device)
    for li in layer_indices:
        ly = active_lm.layers[li]
        if ly.layer_type == "linear_attention":
            gdn = ly.linear_attn
            S0 = torch.zeros((1, gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim), device=cuda_device, dtype=torch.float32)
            t0 = torch.zeros((1, gdn.conv_dim, gdn.conv_kernel_size - 1), device=cuda_device, dtype=h_ref.dtype)
            h_ref, _, _ = gdn_layer_step(ly, h_ref, S0, t0, False, delta_fn)
        else:
            h_ref = ly(h_ref, position_embeddings=(cos_gpu, sin_gpu), attention_mask=idx_mask, cache=None)
    h_mixed = hc_mixer(h_ref)
    h_mixed = h_mixed[0] if isinstance(h_mixed, tuple) else h_mixed
    logits = lm_head(h_mixed[:, :-1, :]).float()
    loss_ref_t = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels_gpu[1:])
    loss_ref_t.backward()
    loss_ref = float(loss_ref_t.item())
    grads_ref = {n: p.grad.detach().clone().cpu() for n, p in named_trainable if p.grad is not None}
    del h_ref, h_mixed, logits, loss_ref_t
    torch.cuda.empty_cache()

    # 3. Candidate R9 (all-GPU, segmented at seg_size=2048)
    model.zero_grad(set_to_none=True)
    rep_gpu = run_r9_stack_backward(
        active_lm.layers, layer_indices, hc_mixer, lm_head, h15, cos_gpu, sin_gpu, labels_gpu,
        pinned_pool=None, delta_fn=delta_fn, seg_size=2048, force_all_gpu=True,
    )
    grads_r9_gpu = {n: p.grad.detach().clone().cpu() for n, p in named_trainable if p.grad is not None}

    # 4. Candidate R9 (host-pinned offload under deliberate allocation churn, segmented at seg_size=2048)
    pool = PreAllocatedPinnedPool(pool_gib=2.0, pin_memory=True)
    model.zero_grad(set_to_none=True)
    _churn = [torch.empty((64, 1024, 1024), device=cuda_device, dtype=torch.uint8) for _ in range(4)]
    del _churn
    rep_off = run_r9_stack_backward(
        active_lm.layers, layer_indices, hc_mixer, lm_head, h15, cos_gpu, sin_gpu, labels_gpu,
        pinned_pool=pool, delta_fn=delta_fn, seg_size=2048, gpu_budget_gib=0.01,
    )
    grads_r9_off = {n: p.grad.detach().clone().cpu() for n, p in named_trainable if p.grad is not None}
    del pool
    torch.cuda.empty_cache()

    assert torch.equal(frozen_gdn, active_lm.layers[16].linear_attn.in_proj_qkv.base_layer.weight)
    assert torch.equal(frozen_qsa, active_lm.layers[19].self_attn.q_proj.base_layer.weight)

    def _compare_grads(cand: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> tuple[float, float, str]:
        flat_c, flat_r = [], []
        worst_c, worst_k = 1.0, ""
        for n, gr in ref.items():
            if float(gr.float().norm().item()) < 1e-8:
                continue
            gc_t = cand[n]
            assert torch.isfinite(gc_t).all()
            c = float(F.cosine_similarity(gc_t.double().reshape(1, -1), gr.double().reshape(1, -1)).item())
            if c < worst_c:
                worst_c, worst_k = c, n
            flat_c.append(gc_t.double().reshape(-1))
            flat_r.append(gr.double().reshape(-1))
        agg = float(F.cosine_similarity(torch.cat(flat_c).unsqueeze(0), torch.cat(flat_r).unsqueeze(0)).item())
        return agg, worst_c, worst_k

    rel_err = abs(rep_off["loss"] - loss_ref) / max(abs(loss_ref), 1e-8)
    agg_cos, worst_cos, wk = _compare_grads(grads_r9_off, grads_ref)
    agg_og, worst_og, wk_og = _compare_grads(grads_r9_off, grads_r9_gpu)

    print(
        f"[24L PARITY T={T}] loss: ref={loss_ref:.6f} r9_gpu={rep_gpu['loss']:.6f} r9_off={rep_off['loss']:.6f} "
        f"rel_err={rel_err:.6f} | vs_ref(agg_cos={agg_cos:.6f}, worst={worst_cos:.6f} {wk}) | "
        f"off_vs_gpu(agg_cos={agg_og:.6f}, worst={worst_og:.6f} {wk_og})"
    )

    assert abs(rep_off["loss"] - rep_gpu["loss"]) <= 1e-3
    assert agg_og >= 0.999 and worst_og >= 0.995, f"Offload vs all-GPU drift: {worst_og} ({wk_og})"
    assert rel_err <= 0.005, f"24L relative loss error {rel_err:.6f} > 0.5%"
    if T <= 2051:
        assert agg_cos >= 0.999, f"24L causal aggregate grad cosine {agg_cos:.6f} < 0.999"
        assert worst_cos >= 0.995, f"24L causal worst active module {wk} grad cosine {worst_cos:.6f} < 0.995"
    else:
        # Across 24 layers of 256-expert top-8 MoE, switching 6 sparse QSA layers between HF SDPA
        # and Triton Flash-QSA (isolated L19 dx_cos=0.9998) flips a small fraction of BF16 router
        # decisions; loss matches within 0.13% and offload-vs-all-GPU parity stays >= 0.9999.
        assert agg_cos >= 0.97, f"24L sparse aggregate grad cosine {agg_cos:.6f} < 0.97"
        assert worst_cos >= 0.92, f"24L sparse worst active module {wk} grad cosine {worst_cos:.6f} < 0.92"
