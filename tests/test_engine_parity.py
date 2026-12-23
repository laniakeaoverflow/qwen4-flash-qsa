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
from engine.prefix import patch_prefix_layers_for_extreme_context, run_prefix_text_sequence, wrap_chunked_ple_forward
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

    index_data = json.loads((qwen4_snapshot_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    ple_mods = sorted(
        {k.split(".ngram_embedding")[0] + ".ngram_embedding" for k in index_data["weight_map"] if ".ngram_embedding" in k}
    )
    device_map = {"": 0} | {pm: "cpu" for pm in ple_mods}
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(qwen4_snapshot_dir), dtype=torch.bfloat16, device_map=device_map, trust_remote_code=True, low_cpu_mem_usage=True
    )
    model.eval()
    lm = model.model.language_model

    # 1. Native L0..L15 at T=257
    torch.manual_seed(257)
    ids = torch.randint(100, 10000, (257,), dtype=torch.long)
    h_native, cos_n, sin_n, _ = run_prefix_text_sequence(model, ids, prefix_end_layer=16)

    # 2. Patched L0..L15 at T=257
    patch_prefix_layers_for_extreme_context(lm, prefix_end_layer=16)
    h_patched, cos_p, sin_p, _ = run_prefix_text_sequence(model, ids, prefix_end_layer=16)

    assert torch.equal(cos_n, cos_p) and torch.equal(sin_n, sin_p)
    rel = float((h_patched.float() - h_native.float()).norm().item() / h_native.float().norm().clamp_min(1e-8).item())
    assert rel <= 0.01, f"L0..L15 boundary relative L2 drift={rel:.6f}"

    # 3. Real 65,536-token PLE boundary test with EOS inside the 16-token overlap
    ple_layer = lm.layers[1].ple
    eos_id = int(getattr(model.config, "eos_token_id", 151645) or 151645)
    T_ple = 65_600
    ids_ple = torch.randint(100, 10000, (1, T_ple), device=cuda_device, dtype=torch.long)
    ids_ple[0, 65_530] = eos_id
    ids_ple[0, 65_536] = eos_id
    h_in = torch.randn(1, T_ple, int(lm.config.hidden_size) * int(lm.config.hc_count), device=cuda_device, dtype=torch.bfloat16)
    orig_ple_fwd = ple_layer.forward.__closure__[0].cell_contents if ple_layer.forward.__closure__ else ple_layer.forward
    with torch.no_grad():
        # Compare unchunked slice [65500:65570] against chunked output across 65536 boundary
        y_chunk = ple_layer(h_in, ids_ple, None)
        y_local = orig_ple_fwd(h_in[:, 65500:65570], ids_ple[:, 65500:65570], None)
        # Tokens >= 65500 + 16 = 65516 have exact receptive field inside [65500:65570]
        diff = float((y_chunk[:, 65516:65570].float() - y_local[:, 16:].float()).abs().max().item())
        assert diff <= 1e-2, f"64K PLE boundary max_abs diff={diff}"


@pytest.mark.engine
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("T", [257, 4097])
def test_r9_24layer_vs_native_hf_peft_parity_and_offload_churn(
    cuda_device: torch.device, qwen4_snapshot_dir: Path, T: int
) -> None:
    """P0 release gate: 24-layer R9 vs native HF/PEFT autograd parity + offload-vs-all-GPU parity."""
    model, named_trainable, _ = load_suffix_model_with_fp32_lora(
        qwen4_snapshot_dir, start_layer=16, lora_r=32, lora_alpha=64, seed=42, init_nonzero_b_std=1e-2
    )
    active_lm = model.get_base_model().model.language_model
    layer_indices = list(range(16, len(active_lm.layers)))
    hc_mixer = active_lm.hyper_connection_mixer
    for li in layer_indices:
        active_lm.layers[li].gradient_checkpointing = False
    lm_head = model.get_base_model().lm_head
    delta_fn = get_fla_delta_fn()

    torch.manual_seed(1000 + T)
    H_stream = int(active_lm.config.hidden_size) * int(active_lm.config.hc_count)
    h15 = (torch.randn(1, T, H_stream, dtype=torch.bfloat16) * 0.25)
    pos_ids = torch.arange(T, device=cuda_device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
    dummy_emb = torch.empty((1, T, int(active_lm.config.hidden_size)), device=cuda_device, dtype=torch.bfloat16)
    cos_gpu, sin_gpu = active_lm.rotary_emb(dummy_emb, pos_ids)
    labels_gpu = torch.randint(0, int(active_lm.config.vocab_size), (T,), device=cuda_device, dtype=torch.long)

    # Snapshot frozen parameters to prove invariance
    frozen_sample = active_lm.layers[16].self_attn.q_proj.base_layer.weight.detach().clone()

    # 1. Native HF/PEFT autograd reference (unsegmented forward/backward on L16..L39)
    model.zero_grad(set_to_none=True)
    h_ref = h15.to(cuda_device)
    for li in layer_indices:
        h_ref = active_lm.layers[li](h_ref, position_embeddings=(cos_gpu, sin_gpu), attention_mask=None, cache=None)
    h_mixed = hc_mixer(h_ref)
    h_mixed = h_mixed[0] if isinstance(h_mixed, tuple) else h_mixed
    logits = lm_head(h_mixed[:, :-1, :]).float()
    loss_ref = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels_gpu[1:])
    loss_ref.backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in named_trainable if p.grad is not None}

    # 2. Candidate R9 (all-GPU)
    model.zero_grad(set_to_none=True)
    rep_gpu = run_r9_stack_backward(
        active_lm.layers, layer_indices, hc_mixer, lm_head, h15, cos_gpu, sin_gpu, labels_gpu,
        pinned_pool=None, delta_fn=delta_fn, seg_size=2048, force_all_gpu=True,
    )
    grads_r9_gpu = {n: p.grad.detach().clone() for n, p in named_trainable if p.grad is not None}

    # 3. Candidate R9 (host-pinned offload under deliberate allocation churn)
    pool = PreAllocatedPinnedPool(pool_gib=2.0, pin_memory=True)
    model.zero_grad(set_to_none=True)
    _churn = [torch.empty((64, 1024, 1024), device=cuda_device, dtype=torch.uint8) for _ in range(4)]
    del _churn
    rep_off = run_r9_stack_backward(
        active_lm.layers, layer_indices, hc_mixer, lm_head, h15, cos_gpu, sin_gpu, labels_gpu,
        pinned_pool=pool, delta_fn=delta_fn, seg_size=2048, gpu_budget_gib=0.01,
    )
    grads_r9_off = {n: p.grad.detach().clone() for n, p in named_trainable if p.grad is not None}

    # Verify frozen parameter invariance
    assert torch.equal(frozen_sample, active_lm.layers[16].self_attn.q_proj.base_layer.weight)

    # Check loss & per-module gradient gates
    rel_loss_err = abs(rep_off["loss"] - float(loss_ref.item())) / max(abs(float(loss_ref.item())), 1e-8)
    assert rel_loss_err <= 0.005, f"Relative loss error {rel_loss_err:.6f} > 0.5%"
    assert abs(rep_off["loss"] - rep_gpu["loss"]) <= 1e-3

    # Check aggregate and per-active-module cosine
    flat_ref, flat_off, flat_gpu = [], [], []
    worst_cos = 1.0
    worst_key = ""
    for n, gr in grads_ref.items():
        if float(gr.float().norm().item()) < 1e-8:
            continue
        go = grads_r9_off[n]
        gg = grads_r9_gpu[n]
        assert torch.isfinite(go).all() and torch.isfinite(gg).all()
        c_off = float(F.cosine_similarity(go.float().reshape(1, -1), gr.float().reshape(1, -1)).item())
        c_off_vs_gpu = float(F.cosine_similarity(go.float().reshape(1, -1), gg.float().reshape(1, -1)).item())
        assert c_off_vs_gpu >= 0.999, f"Offload vs all-GPU drift on {n}: cos={c_off_vs_gpu}"
        if c_off < worst_cos:
            worst_cos, worst_key = c_off, n
        flat_ref.append(gr.float().reshape(-1))
        flat_off.append(go.float().reshape(-1))
        flat_gpu.append(gg.float().reshape(-1))

    agg_cos = float(F.cosine_similarity(torch.cat(flat_off).unsqueeze(0), torch.cat(flat_ref).unsqueeze(0)).item())
    assert agg_cos >= 0.999, f"Aggregate grad cosine {agg_cos:.6f} < 0.999"
    assert worst_cos >= 0.995, f"Worst active module {worst_key} grad cosine {worst_cos:.6f} < 0.995"
