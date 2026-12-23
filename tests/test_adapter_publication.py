"""Pure-CPU tests for LoRA inventory, frozen-prefix compatibility, diagnostic adapters, and merge fidelity."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from forensics.adapter import (
    QSA_ONLY_TARGET_SUFFIXES,
    PublicationManifest,
    build_diagnostic_lora_weights,
    check_frozen_prefix_compatibility,
    compute_adapter_fingerprint,
    inspect_adapter_targets,
    merge_lora_into_bf16_base,
)
from forensics.replay import BoundaryProvenance, QWEN4_QSA_LAYERS, QWEN4_SUFFIX_QSA_LAYERS


def _qsa_module_names(layer_ids: tuple[int, ...]) -> list[str]:
    names: list[str] = []
    for li in layer_ids:
        for sfx in QSA_ONLY_TARGET_SUFFIXES:
            names.append(f"model.language_model.layers.{li}{sfx}.lora_A.default.weight")
            names.append(f"model.language_model.layers.{li}{sfx}.lora_B.default.weight")
    return names


@pytest.mark.cpu
def test_inventory_and_frozen_prefix_rejects_all_depth_hf_pi_adapter() -> None:
    base_h15 = BoundaryProvenance(
        model_revision="c93e56b8",
        adapter_hash="base",
        source_engine="vllm",
    )

    # Suffix QSA-only adapter (6 layers x 4 projs = 24 modules) is strictly compatible with base h15
    suffix_inv = inspect_adapter_targets(_qsa_module_names(QWEN4_SUFFIX_QSA_LAYERS))
    assert suffix_inv.total_modules == 24
    assert suffix_inv.is_suffix_only is True
    assert suffix_inv.prefix_modified_layers == ()
    assert suffix_inv.suffix_modified_layers == QWEN4_SUFFIX_QSA_LAYERS
    assert suffix_inv.routed_expert_or_gate_modules == ()
    check_frozen_prefix_compatibility(
        suffix_inv,
        base_h15,
        adapter_base_revision="c93e56b8",
        adapter_fingerprint="suffix_fp_001",
    )

    # All-depth HF Pi QSA adapter (10 layers including L3, L7, L11, L15) MUST reject base h15!
    hf_pi_inv = inspect_adapter_targets(_qsa_module_names(QWEN4_QSA_LAYERS))
    assert hf_pi_inv.total_modules == 40
    assert hf_pi_inv.is_suffix_only is False
    assert hf_pi_inv.prefix_modified_layers == (3, 7, 11, 15)
    with pytest.raises(ValueError, match="Cannot reuse cached prefix boundary"):
        check_frozen_prefix_compatibility(
            hf_pi_inv,
            base_h15,
            adapter_base_revision="c93e56b8",
            adapter_fingerprint="hf_pi_fp_001",
        )

    # Re-capturing h15 using the exact HF Pi adapter fingerprint IS allowed
    hf_pi_h15 = BoundaryProvenance(
        model_revision="c93e56b8",
        adapter_hash="hf_pi_fp_001",
        source_engine="vllm",
    )
    check_frozen_prefix_compatibility(
        hf_pi_inv,
        hf_pi_h15,
        adapter_base_revision="c93e56b8",
        adapter_fingerprint="hf_pi_fp_001",
    )

    # Revision mismatch is always rejected
    with pytest.raises(ValueError, match="boundary revision"):
        check_frozen_prefix_compatibility(
            suffix_inv,
            base_h15,
            adapter_base_revision="different_rev",
            adapter_fingerprint="suffix_fp_001",
        )


@pytest.mark.cpu
def test_zero_adapter_equivalence_repeated_merge_stability_and_bf16_rounding_loss(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(99)
    w0 = torch.randn((128, 64), dtype=torch.bfloat16, generator=gen)
    w0_snapshot = w0.clone()
    base_weights = {"model.language_model.layers.19.self_attn.q_proj": w0}

    # 1. Zero-delta diagnostic adapter produces bitwise-identical merged weight
    zero_lora = build_diagnostic_lora_weights(base_weights, r=32, alpha=64.0, mode="zero", seed=42)
    la0, lb0 = zero_lora["model.language_model.layers.19.self_attn.q_proj"]
    w_zero, stats_zero = merge_lora_into_bf16_base(
        w0, la0, lb0, r=32, alpha=64.0, module_name="L19.q_proj"
    )
    assert torch.equal(w_zero, w0_snapshot)
    assert torch.equal(w0, w0_snapshot)  # immutable base never mutated
    assert stats_zero.intended_delta_frob == 0.0
    assert stats_zero.realized_delta_frob == 0.0
    assert stats_zero.retained_energy_ratio == 1.0

    # 2. Controlled moderate update (rel_delta = 1e-2): repeated merges from immutable base are bitwise identical
    med_lora = build_diagnostic_lora_weights(
        base_weights, r=32, alpha=64.0, mode="controlled_nonzero", target_rel_delta=1e-2, seed=42
    )
    la_m, lb_m = med_lora["model.language_model.layers.19.self_attn.q_proj"]
    w_m1, stats_m1 = merge_lora_into_bf16_base(w0, la_m, lb_m, r=32, alpha=64.0, module_name="L19.q_proj")
    w_m2, stats_m2 = merge_lora_into_bf16_base(w0, la_m, lb_m, r=32, alpha=64.0, module_name="L19.q_proj")
    assert torch.equal(w_m1, w_m2)
    assert stats_m1 == stats_m2
    assert stats_m1.delta_cosine > 0.90
    assert 0.85 <= stats_m1.retained_energy_ratio <= 1.15

    # 3. Tiny update (rel_delta = 1e-4, well below BF16 half-ULP ~ 3.9e-3): measurable BF16 rounding erasure!
    tiny_lora = build_diagnostic_lora_weights(
        base_weights, r=32, alpha=64.0, mode="controlled_nonzero", target_rel_delta=1e-4, seed=42
    )
    la_t, lb_t = tiny_lora["model.language_model.layers.19.self_attn.q_proj"]
    _, stats_tiny = merge_lora_into_bf16_base(w0, la_t, lb_t, r=32, alpha=64.0, module_name="L19.q_proj")
    assert stats_tiny.zeroed_element_fraction > 0.90
    assert stats_tiny.delta_cosine < 0.50

    # 4. Deterministic fingerprinting & PublicationManifest save
    sd = {"L19.q_proj.lora_A": la_m, "L19.q_proj.lora_B": lb_m}
    fp1 = compute_adapter_fingerprint(sd, r=32, alpha=64.0, base_model_revision="c93e56b8")
    fp2 = compute_adapter_fingerprint(sd, r=32, alpha=64.0, base_model_revision="c93e56b8")
    assert fp1 == fp2
    sd_mut = {"L19.q_proj.lora_A": la_m, "L19.q_proj.lora_B": lb_m + 1e-6}
    assert compute_adapter_fingerprint(sd_mut, r=32, alpha=64.0, base_model_revision="c93e56b8") != fp1

    manifest = PublicationManifest(
        base_model_repo="Qwen/Qwen4-35B-A3B",
        base_model_revision="c93e56b8",
        adapter_fingerprint=fp1,
        publication_mode="merged_bf16",
        lora_r=32,
        lora_alpha=64.0,
        policy_step=1,
        inventory=inspect_adapter_targets(list(base_weights.keys())),
        merge_stats=(stats_m1,),
    )
    out_file = manifest.save(tmp_path / "pub_manifest.json")
    assert out_file.is_file()
