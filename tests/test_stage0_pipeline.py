"""Pure-CPU end-to-end pipeline tests for Stage-0 engine extensions, vLLM probes, and Gate evaluator."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.loss import chunked_next_token_logprobs
from engine.model import (
    MoERouteContext,
    build_suffix_shard_plan,
    recompute_replayed_gate_weights,
)
from forensics.h200_stage0_pilot import (
    export_diagnostic_peft_adapters,
    parse_replay_label,
    run_preflight_audit,
)
from forensics.replay import BoundaryProvenance, BoundaryState, QWEN4_SUFFIX_QSA_LAYERS
from forensics.stage0_gate import (
    Stage0Telemetry,
    compute_affordable_steps,
    evaluate_stage0_gates,
    format_stage0_report_md,
)
from forensics.stage0_runner import compare_saved_trajectories, prepare_stage0_fixtures
from forensics.trajectory import CrossEngineTrajectory, PolicyIdentity, save_trajectory
from forensics.vllm_probe import (
    VLLML16BoundaryCapture,
    VLLMQSARouteCapture,
    align_vllm_routed_experts,
    build_vllm_stage0_command,
    get_five_level_lora_probe_specs,
    validate_h15_against_reference,
)


class _TinyMixer(nn.Module):
    def __init__(self, h_dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(4 * h_dim, h_dim, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (self.proj(x),)


@pytest.mark.cpu
def test_chunked_next_token_logprobs_and_vocab_probes_match_dense_reference() -> None:
    torch.manual_seed(11)
    T, H, V = 19, 8, 37
    h_pre = torch.randn((1, T, 4 * H), dtype=torch.float32)
    mixer = _TinyMixer(H)
    lm_head = nn.Linear(H, V, bias=False)
    toks = torch.randint(0, V, (T,), dtype=torch.int64)
    resp_mask = torch.zeros(T, dtype=torch.bool)
    resp_mask[7:] = True

    with torch.no_grad():
        dense_logits = lm_head(mixer(h_pre)[0])[0]  # [T, V]
        dense_lsm = F.log_softmax(dense_logits[:-1].float(), dim=-1)  # [T-1, V]
        dense_tok_lp = dense_lsm.gather(-1, toks[1:].unsqueeze(-1)).squeeze(-1)

    lp, probes = chunked_next_token_logprobs(
        h_pre,
        mixer,
        lm_head,
        toks,
        response_mask=resp_mask,
        chunk_toks=4,
        seg_mixer=6,
        vocab_probe_positions=[7, 12, 18],
    )
    assert torch.isnan(lp[0])
    assert torch.all(torch.isnan(lp[:7]))
    assert torch.allclose(lp[7:], dense_tok_lp[6:], atol=1e-6)
    assert set(probes.keys()) == {7, 12, 18}
    for pos in (7, 12, 18):
        assert torch.allclose(probes[pos], dense_lsm[pos - 1], atol=1e-6)


@pytest.mark.cpu
def test_suffix_shard_plan_skips_ple_visual_embed_and_l0_l15(tmp_path: Path) -> None:
    index = {
        "weight_map": {
            "model.visual.patch_embed.weight": "shard-001.safetensors",
            "model.language_model.embed_tokens.weight": "shard-001.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight": "shard-ple.safetensors",
            "model.language_model.layers.3.self_attn.q_proj.weight": "shard-002.safetensors",
            "model.language_model.layers.15.mlp.experts.down_proj": "shard-003.safetensors",
            "model.language_model.layers.16.linear_attn.out_proj.weight": "shard-004.safetensors",
            "model.language_model.layers.19.self_attn.q_proj.weight": "shard-005.safetensors",
            "lm_head.weight": "shard-006.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    plan = build_suffix_shard_plan(tmp_path, start_layer=16)
    assert plan.required_shards == ("shard-004.safetensors", "shard-005.safetensors", "shard-006.safetensors")
    assert plan.skipped_shards == ("shard-001.safetensors", "shard-002.safetensors", "shard-003.safetensors", "shard-ple.safetensors")
    assert len(plan.skipped_ple_keys) == 1


@pytest.mark.cpu
def test_moe_route_context_reverse_segment_span_replay_and_gate_recompute() -> None:
    T, K = 11, 8
    gen = torch.Generator().manual_seed(5)
    rollout_routes = torch.stack([torch.randperm(256, generator=gen)[:K] for _ in range(T - 1)], dim=0)
    natural_routes = torch.stack([torch.randperm(256, generator=gen)[:K] for _ in range(T)], dim=0)
    hidden = torch.randn((T, 16), dtype=torch.float32, generator=gen, requires_grad=True)
    gate = nn.Linear(16, 256, bias=False)
    with torch.no_grad():
        logits_all = gate(hidden)
        probs_all = torch.softmax(logits_all.float(), dim=-1)
        nat_w_raw = probs_all.gather(-1, natural_routes)
        natural_weights = nat_w_raw / nat_w_raw.sum(dim=-1, keepdim=True)

    ctx = MoERouteContext(capture=True, replay_routes={16: rollout_routes})
    # Fail-fast guard: replay_routes without replay_weights AND without router_logits/gate_mod MUST raise
    ctx.set_span(16, 0, 4)
    with pytest.raises(ValueError, match="never paired with mismatched native"):
        ctx.step_layer(16, natural_routes[:4], natural_weights[:4])
    ctx.clear_captures()

    # Forward order spans: [0:4], [4:8], [8:11] (row 10 is trailing T-1 without rollout route)
    spans = [(0, 4), (4, 8), (8, 11)]
    fwd_idx, fwd_w = [], []
    for s, e in spans:
        ctx.set_span(16, s, e)
        idx, w = ctx.step_layer(
            16,
            natural_routes[s:e],
            natural_weights[s:e],
            hidden_states=hidden[s:e],
            gate_mod=gate,
            norm_topk_prob=True,
        )
        fwd_idx.append(idx)
        fwd_w.append(w)
    fwd_all_idx = torch.cat(fwd_idx, dim=0)
    fwd_all_w = torch.cat(fwd_w, dim=0)
    assert torch.equal(fwd_all_idx[: T - 1], rollout_routes)
    assert torch.equal(fwd_all_idx[T - 1], natural_routes[T - 1])
    # Captured routes record the trainer's pre-replay natural routing cleanly sorted by span start
    assert torch.equal(ctx.get_captured_routes()[16], natural_routes)

    # Verify recomputed weights match manual dense softmax gather+renorm on changed/disjoint sets!
    expected_rep_w = recompute_replayed_gate_weights(gate(hidden[: T - 1]), rollout_routes, norm_topk_prob=True)
    assert torch.allclose(fwd_all_w[: T - 1], expected_rep_w, atol=1e-6)
    assert torch.allclose(fwd_all_w[T - 1], natural_weights[T - 1], atol=1e-6)
    assert torch.allclose(fwd_all_w.sum(dim=-1), torch.ones(T), atol=1e-6)

    # Identical set & permuted set invariance + gradient flow through recomputed router weights
    perm = torch.tensor([7, 3, 1, 5, 0, 6, 2, 4], dtype=torch.int64)
    ctx_id = MoERouteContext(capture=False, replay_routes={16: natural_routes})
    ctx_perm = MoERouteContext(capture=False, replay_routes={16: natural_routes[:, perm]})
    ctx_id.set_span(16, 0, T)
    ctx_perm.set_span(16, 0, T)
    _, w_id = ctx_id.step_layer(16, natural_routes, natural_weights, hidden_states=hidden, gate_mod=gate, norm_topk_prob=True)
    _, w_perm = ctx_perm.step_layer(16, natural_routes, natural_weights, hidden_states=hidden, gate_mod=gate, norm_topk_prob=True)
    assert torch.allclose(w_id, natural_weights, atol=1e-6)
    assert torch.allclose(w_perm, natural_weights[:, perm], atol=1e-6)

    # Reverse-segment backward order (matching `gdn_layer_backward_segmented`!) must replay identical
    # slices and propagate exact gradients into both `hidden` and `gate.weight`.
    ctx.capture = False
    bwd_loss = torch.zeros((), dtype=torch.float32)
    for s, e in reversed(spans):
        ctx.set_span(16, s, e)
        idx_bwd, w_bwd = ctx.step_layer(
            16,
            natural_routes[s:e],
            natural_weights[s:e],
            hidden_states=hidden[s:e],
            gate_mod=gate,
            norm_topk_prob=True,
        )
        assert torch.equal(idx_bwd, fwd_all_idx[s:e])
        assert torch.allclose(w_bwd, fwd_all_w[s:e], atol=1e-6)
        bwd_loss = bwd_loss + (w_bwd * torch.arange(1, K + 1, dtype=torch.float32)).sum()
    bwd_loss.backward()
    assert hidden.grad is not None and float(hidden.grad[: T - 1].abs().sum().item()) > 0.0
    assert gate.weight.grad is not None and float(gate.weight.grad.abs().sum().item()) > 0.0


@pytest.mark.cpu
def test_vllm_l16_boundary_capture_qsa_capture_and_routed_experts_alignment() -> None:
    class _MockL16Combine(nn.Module):
        """Simulates vLLM L16 combine_and_mix materializing `h_prev + pending_l15_residual`."""

        def forward(self, h_prev: torch.Tensor, pending_res: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            materialized = h_prev + pending_res
            x_attn = materialized.mean(dim=1)
            inj = torch.ones((materialized.shape[0], 4), dtype=materialized.dtype)
            return x_attn, materialized, inj

    mod = _MockL16Combine()
    cap = VLLML16BoundaryCapture(model_revision="c93e56b8", adapter_hash="base").attach(mod)
    gen = torch.Generator().manual_seed(17)
    # Prefill 10 tokens + 3 autoregressive decode steps = 13 captured rows (T=14 total sequence)
    h_prefill = torch.randn((10, 4, 2048), dtype=torch.bfloat16, generator=gen)
    r_prefill = torch.randn((10, 4, 2048), dtype=torch.bfloat16, generator=gen) * 0.5
    mod(h_prefill, r_prefill)
    h_dec_list, r_dec_list = [], []
    for _ in range(3):
        hd = torch.randn((1, 4, 2048), dtype=torch.bfloat16, generator=gen)
        rd = torch.randn((1, 4, 2048), dtype=torch.bfloat16, generator=gen) * 0.5
        h_dec_list.append(hd)
        r_dec_list.append(rd)
        mod(hd, rd)
    cap.remove()

    h15_serve = cap.build_boundary_state(expected_seq_lens=(13, 14))
    h_full = torch.cat([h_prefill, *h_dec_list], dim=0)
    r_full = torch.cat([r_prefill, *r_dec_list], dim=0)
    prov = BoundaryProvenance(model_revision="c93e56b8", adapter_hash="base", source_engine="hf_reference")

    # Exact materialized residual passes with cosine == 1.0
    m_ok, passed_ok = validate_h15_against_reference(h15_serve, BoundaryState(tensor=h_full + r_full, provenance=prov))
    assert passed_ok is True and m_ok.cosine_similarity > 0.9999

    # Omitting pending L15 residual (simulating naive L15 output hook bug!) MUST FAIL validation!
    m_bad, passed_bad = validate_h15_against_reference(h15_serve, BoundaryState(tensor=h_full, provenance=prov))
    assert passed_bad is False and m_bad.cosine_similarity < 0.95

    # QSA route capture across prefill (10) + decode (3) -> 13 rows for T=14
    class _MockIndexer(nn.Module):
        def forward(self, routes: torch.Tensor) -> torch.Tensor:
            return routes

    idx_mod = _MockIndexer()
    q_cap = VLLMQSARouteCapture(layer_indices=(19,)).attach({19: idx_mod})
    all_routes = torch.full((13, 4), -1, dtype=torch.int32)
    for q in range(13):
        cg = (q + 1) // 4
        if cg > 0:
            all_routes[q, :cg] = torch.arange(cg, dtype=torch.int32)
    idx_mod(all_routes[:10])
    for step in range(10, 13):
        idx_mod(all_routes[step : step + 1])
    q_cap.remove()
    collected = q_cap.collect_validated(t_total=14)
    assert torch.equal(collected[19], all_routes)

    # vLLM routed experts alignment: T-1=13 valid, T-2=12 rejected
    raw_exp = torch.stack(
        [torch.stack([torch.randperm(256, generator=gen)[:8] for _ in range(40)], dim=0) for _ in range(13)],
        dim=0,
    )
    aligned = align_vllm_routed_experts(raw_exp, seq_len=14, target_layer_indices=(16, 19, 39))
    assert set(aligned.keys()) == {16, 19, 39}
    assert aligned[19].shape == (13, 8) and aligned[19].dtype == torch.uint8
    with pytest.raises(ValueError, match="incompatible with seq_len=15"):
        align_vllm_routed_experts(raw_exp, seq_len=15, target_layer_indices=(16,))

    specs = get_five_level_lora_probe_specs()
    assert len(specs) == 5
    assert specs[0].expected_fuse_indexer_projection is True
    assert specs[1].expected_fuse_indexer_projection is False
    cmd = build_vllm_stage0_command(enable_lora=True)
    assert "--enable-lora" in cmd and "--enable-return-routed-experts" in cmd


@pytest.mark.cpu
def test_stage0_runner_gates_and_diagnostic_adapter_export(tmp_path: Path) -> None:
    # 1. Fixture generation
    plan = prepare_stage0_fixtures(tmp_path / "fixtures", lengths=(257, 2051, 2052))
    assert plan["fixtures"]["2051"]["uses_sparse_qsa"] is False
    assert plan["fixtures"]["2052"]["uses_sparse_qsa"] is True
    assert len(plan["factorial_replay_grid"]) == 16
    assert parse_replay_label("G0_Q1_M1_H1").qsa_route_replay is True

    # 2. Cross-engine trace comparison including before/after E_update
    def _mk_trace(engine: str, step: int, lp_shift: float) -> CrossEngineTrajectory:
        T = 20
        toks = torch.arange(100, 100 + T, dtype=torch.int64)
        mask = torch.zeros(T, dtype=torch.bool)
        mask[8:] = True
        lp = torch.full((T,), float("nan"), dtype=torch.float32)
        lp[mask] = torch.linspace(-2.0, -0.5, int(mask.sum().item())) + lp_shift
        return CrossEngineTrajectory(
            trajectory_id=f"{engine}-s{step}",
            prompt_id="p1",
            policy=PolicyIdentity(
                model_repo="Qwen/Qwen4-35B-A3B",
                model_revision="c93e56b8",
                adapter_hash=f"ad_{step}",
                engine_name=engine,
                engine_version="0.1",
                policy_step=step,
            ),
            token_ids=toks,
            positions=torch.arange(T, dtype=torch.int64),
            response_mask=mask,
            behavior_logprobs=lp,
        )

    s0 = _mk_trace("vllm", 0, 0.0)
    t0 = _mk_trace("trainer_r9", 0, 0.05)
    s1 = _mk_trace("vllm", 1, 0.15)
    t1 = _mk_trace("trainer_r9", 1, 0.25)
    save_trajectory(s0, tmp_path / "s0")
    cmp_res = compare_saved_trajectories(s0, t0, serve_after=s1, train_after=t1)
    assert cmp_res["policy_update_fidelity"] is not None
    # u_train = +0.20 everywhere, u_serve = +0.15 everywhere -> E_update = 0.05 / 0.20 = 0.25
    assert cmp_res["policy_update_fidelity"]["e_update"] == pytest.approx(0.25, rel=1e-4)

    # 3. Diagnostic PEFT adapter export (suffix QSA-only) + preflight
    tiny_base = {
        f"model.language_model.layers.{li}.self_attn.q_proj": torch.randn((32, 32), dtype=torch.bfloat16)
        for li in QWEN4_SUFFIX_QSA_LAYERS
    }
    ad_sum = export_diagnostic_peft_adapters(tiny_base, tmp_path / "diag_loras", r=8, alpha=16.0)
    assert set(ad_sum["adapters"].keys()) == {"zero", "controlled_nonzero"}
    assert ad_sum["adapters"]["zero"]["mean_retained_energy_ratio"] == pytest.approx(1.0)
    preflight = run_preflight_audit()
    assert preflight["packages"]["torch"] is not None

    # 4. Stage-0 8-gate evaluation (both GO and HOLD verdicts)
    good_telem = Stage0Telemetry(
        vllm_bf16_4k_ok=True,
        vllm_bf16_16k_ok=True,
        dynamic_lora_verified=True,
        merged_bf16_verified=True,
        token_alignment_ok=True,
        qsa_route_contract_ok=True,
        h15_boundary_cosine=0.9997,
        h15_recompute_fallback_verified=True,
        same_engine_repeat_max_abs_delta=1e-5,
        cross_engine_mean_abs_delta=0.012,
        cross_engine_max_abs_delta=0.45,
        qsa_changed_attn_mass_mean=0.02,
        moe_flip_rate=0.04,
        e_update_observed=0.18,
        cycle_wall_s=160.0,
    )
    rep_go = evaluate_stage0_gates(good_telem)
    assert rep_go.decision == "GO_STAGE1_200"
    assert rep_go.passed_count == 8
    assert rep_go.affordable_steps_500_2gpu == compute_affordable_steps(
        rl_budget_usd=190.0, cycle_wall_s=160.0, hourly_rate_usd=3.55, num_gpus=2
    )
    md = format_stage0_report_md(rep_go)
    assert "GO_STAGE1_200" in md

    # Tiny discrepancy below floor AND slow cycle must trigger HOLD_OR_STOP
    bad_telem = Stage0Telemetry(
        vllm_bf16_4k_ok=True,
        vllm_bf16_16k_ok=True,
        dynamic_lora_verified=True,
        merged_bf16_verified=False,
        token_alignment_ok=True,
        qsa_route_contract_ok=True,
        h15_boundary_cosine=0.92,
        h15_recompute_fallback_verified=False,
        same_engine_repeat_max_abs_delta=1e-4,
        cross_engine_mean_abs_delta=1e-5,
        cross_engine_max_abs_delta=5e-5,
        qsa_changed_attn_mass_mean=0.0,
        moe_flip_rate=0.0,
        e_update_observed=0.001,
        cycle_wall_s=900.0,
    )
    rep_hold = evaluate_stage0_gates(bad_telem)
    assert rep_hold.decision == "HOLD_OR_STOP"
    assert rep_hold.passed_count == 4
