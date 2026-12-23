"""Pure-CPU contract tests for cross-engine trajectory serialization and alignment."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from forensics.replay import BoundaryProvenance, BoundaryState
from forensics.trajectory import (
    SCHEMA_VERSION,
    CrossEngineTrajectory,
    PolicyIdentity,
    assert_trajectories_aligned,
    load_trajectory,
    save_trajectory,
)


def _make_policy(
    *,
    engine_name: str = "vllm",
    adapter_hash: str = "base",
    model_revision: str = "c93e56b8",
    policy_step: int = 0,
) -> PolicyIdentity:
    return PolicyIdentity(
        model_repo="Qwen/Qwen4-35B-A3B",
        model_revision=model_revision,
        adapter_hash=adapter_hash,
        engine_name=engine_name,
        engine_version="0.14.0",
        policy_step=policy_step,
        quant_config={"weights": "bfloat16", "kv_cache": "bfloat16", "indexer": "bfloat16"},
        sampling_config={"temperature": 1.0, "top_p": 1.0, "logprobs_mode": "raw"},
    )


def _make_valid_qsa_routes(seq_len: int, route_len: int, k: int = 8) -> torch.Tensor:
    topg = torch.full((route_len, k), -1, dtype=torch.int32)
    max_g_in_kv = seq_len // 4
    for q in range(route_len):
        cg = min((q + 1) // 4, max_g_in_kv)
        take = min(k, cg)
        if take > 0:
            # Select latest `take` valid groups in descending order
            topg[q, :take] = torch.arange(cg - 1, cg - 1 - take, -1, dtype=torch.int32)
    return topg


def _make_valid_moe_routes(route_len: int, top_k: int = 8, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    rows = [torch.randperm(256, generator=gen)[:top_k] for _ in range(route_len)]
    return torch.stack(rows, dim=0).to(torch.int64)


def _make_trajectory(
    seq_len: int = 32,
    *,
    route_len: int | None = None,
    engine_name: str = "vllm",
    adapter_hash: str = "base",
    policy_step: int = 0,
    with_boundary: bool = True,
) -> CrossEngineTrajectory:
    rlen = seq_len - 1 if route_len is None else route_len
    gen = torch.Generator().manual_seed(123)
    token_ids = torch.randint(0, 50000, (seq_len,), dtype=torch.int64, generator=gen)
    positions = torch.arange(seq_len, dtype=torch.int64)
    response_mask = torch.zeros(seq_len, dtype=torch.bool)
    response_mask[10:] = True
    behavior_logprobs = torch.full((seq_len,), float("nan"), dtype=torch.float32)
    behavior_logprobs[response_mask] = -torch.rand(int(response_mask.sum().item()), generator=gen) * 4.0

    boundary = None
    if with_boundary:
        prov = BoundaryProvenance(
            model_revision="c93e56b8",
            adapter_hash=adapter_hash,
            source_engine=engine_name,
        )
        h15 = torch.randn((rlen, 4, 2048), dtype=torch.bfloat16, generator=gen)
        boundary = BoundaryState(tensor=h15, provenance=prov)

    return CrossEngineTrajectory(
        trajectory_id="traj-001",
        prompt_id="codecontests-42",
        policy=_make_policy(engine_name=engine_name, adapter_hash=adapter_hash, policy_step=policy_step),
        token_ids=token_ids,
        positions=positions,
        response_mask=response_mask,
        behavior_logprobs=behavior_logprobs,
        qsa_routes={19: _make_valid_qsa_routes(seq_len, rlen, k=8)},
        moe_routes={16: _make_valid_moe_routes(rlen, top_k=8)},
        boundary_h15=boundary,
        metadata={"task_family": "code_repair"},
    )


@pytest.mark.cpu
def test_trajectory_lossless_roundtrip_and_checksum(tmp_path: Path) -> None:
    traj = _make_trajectory(seq_len=36, route_len=35, with_boundary=True)
    manifest_path = save_trajectory(traj, tmp_path / "trace_01", compact_routes=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["qsa_dtypes"]["19"] == "torch.uint16"

    loaded = load_trajectory(tmp_path / "trace_01", decode_routes=True, verify_checksum=True)
    assert loaded.trajectory_id == traj.trajectory_id
    assert loaded.policy == traj.policy
    assert torch.equal(loaded.token_ids, traj.token_ids)
    assert torch.equal(loaded.positions, traj.positions)
    assert torch.equal(loaded.response_mask, traj.response_mask)
    # Bitwise FP32 identity on supervised response positions
    orig_lp = traj.response_logprobs().view(torch.int32)
    load_lp = loaded.response_logprobs().view(torch.int32)
    assert torch.equal(orig_lp, load_lp)
    assert loaded.qsa_routes is not None and torch.equal(loaded.qsa_routes[19], traj.qsa_routes[19])
    assert loaded.moe_routes is not None and torch.equal(loaded.moe_routes[16], traj.moe_routes[16])
    assert loaded.boundary_h15 is not None and torch.equal(loaded.boundary_h15.tensor, traj.boundary_h15.tensor)

    # Tampering with tensors.pt must be caught by SHA-256 check
    tensor_file = tmp_path / "trace_01" / "tensors.pt"
    raw = bytearray(tensor_file.read_bytes())
    raw[-1] ^= 0xFF
    tensor_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_trajectory(tmp_path / "trace_01", verify_checksum=True)


@pytest.mark.cpu
def test_next_token_alignment_and_label_shift() -> None:
    traj = _make_trajectory(seq_len=20, route_len=19, with_boundary=False)
    labels = traj.build_shifted_labels()
    assert int(labels[0].item()) == -100
    assert torch.equal(labels != -100, traj.response_mask)
    # Next-token shift: shift_y[p] == token_ids[p + 1] at prediction position p
    pred_pos = traj.response_prediction_positions()
    shift_y = labels[1:]
    assert torch.equal(shift_y[pred_pos], traj.token_ids[traj.response_mask])
    assert int((shift_y != -100).sum().item()) == traj.n_response_tokens


@pytest.mark.cpu
def test_rejects_malformed_shapes_masks_and_logprobs() -> None:
    base = _make_trajectory(seq_len=16, route_len=15, with_boundary=False)

    # response_mask[0] == True is forbidden (no causal prefix for token 0)
    bad_mask = base.response_mask.clone()
    bad_mask[0] = True
    bad_lp = base.behavior_logprobs.clone()
    bad_lp[0] = -1.0
    with pytest.raises(ValueError, match="response_mask\\[0\\]"):
        CrossEngineTrajectory(
            trajectory_id="bad",
            prompt_id="p",
            policy=base.policy,
            token_ids=base.token_ids,
            positions=base.positions,
            response_mask=bad_mask,
            behavior_logprobs=bad_lp,
        )

    # Positive logprob on response position
    pos_lp = base.behavior_logprobs.clone()
    pos_lp[12] = 0.05
    with pytest.raises(ValueError, match="<= 0"):
        CrossEngineTrajectory(
            trajectory_id="bad",
            prompt_id="p",
            policy=base.policy,
            token_ids=base.token_ids,
            positions=base.positions,
            response_mask=base.response_mask,
            behavior_logprobs=pos_lp,
        )

    # Route length T - 2 (off by 2) must be rejected
    with pytest.raises(ValueError, match="must be T-1"):
        _make_trajectory(seq_len=16, route_len=14, with_boundary=False)


@pytest.mark.cpu
def test_assert_trajectories_aligned_catches_policy_and_token_mismatch() -> None:
    t_vllm = _make_trajectory(seq_len=24, engine_name="vllm", adapter_hash="abc123", policy_step=5)
    t_trainer = _make_trajectory(seq_len=24, engine_name="trainer_r9", adapter_hash="abc123", policy_step=5)
    assert_trajectories_aligned(t_vllm, t_trainer, require_same_weights=True)

    # Different adapter hash must fail when require_same_weights=True, pass when False
    t_other_adapter = _make_trajectory(seq_len=24, engine_name="trainer_r9", adapter_hash="def456", policy_step=5)
    with pytest.raises(ValueError, match="Policy weight identity mismatch"):
        assert_trajectories_aligned(t_vllm, t_other_adapter, require_same_weights=True)
    assert_trajectories_aligned(t_vllm, t_other_adapter, require_same_weights=False)

    # Single token flip must always fail
    bad_tokens = t_trainer.token_ids.clone()
    bad_tokens[7] += 1
    t_bad_tok = CrossEngineTrajectory(
        trajectory_id=t_trainer.trajectory_id,
        prompt_id=t_trainer.prompt_id,
        policy=t_trainer.policy,
        token_ids=bad_tokens,
        positions=t_trainer.positions,
        response_mask=t_trainer.response_mask,
        behavior_logprobs=t_trainer.behavior_logprobs,
    )
    with pytest.raises(ValueError, match="token_ids mismatch at index 7"):
        assert_trajectories_aligned(t_vllm, t_bad_tok, require_same_weights=True)
