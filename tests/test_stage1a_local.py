"""Pure-CPU tests for Stage-1A components: repair bank, sync-free canonical sort, factorial helpers, and state cloning."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from forensics.stage1a_factorial import (
    ARM_STORAGE_BYTES_PER_TOKEN,
    FACTORIAL_ARMS,
    aggregate_prompt_metrics,
    compute_one_sided_tis_clip,
)
from forensics.stage1a_kernel_suite import sync_free_canonical_sort_block_indices
from forensics.stage1a_paired_rloo import clone_trainable_state, restore_trainable_state
from rlvr.repair_problems import build_long_context_repair_prompt, get_repair_problems
from rlvr.sandbox import verify_python_completion


@pytest.mark.cpu
def test_all_12_repair_problems_fail_buggy_and_pass_reference() -> None:
    specs = get_repair_problems()
    train = get_repair_problems("train")
    probe = get_repair_problems("probe")
    assert len(specs) == 18
    assert len(train) == 14 and len(probe) == 4
    # Strictly disjoint problem IDs
    assert set(s.problem.problem_id for s in train).isdisjoint(s.problem.problem_id for s in probe)

    for spec in specs:
        res_bug = verify_python_completion(spec.problem, f"```python\n{spec.problem.buggy_starter}```", timeout_s=2.0)
        assert res_bug.passed is False and res_bug.reward == 0.0, (
            f"Buggy starter unexpectedly passed on {spec.problem.problem_id}"
        )
        res_ref = verify_python_completion(spec.problem, f"```python\n{spec.reference_solution}```", timeout_s=2.0)
        assert res_ref.passed is True and res_ref.reward == 1.0, (
            f"Reference solution failed on {spec.problem.problem_id}: {res_ref}"
        )
        long_prompt = build_long_context_repair_prompt(spec, context_blocks=18)
        assert len(long_prompt) > 10000 and spec.problem.problem_id in long_prompt


@pytest.mark.cpu
def test_sync_free_canonical_sort_preserves_minus_one_tail_and_sorts_valid_ids() -> None:
    # Row 0: dense with -1 padding; Row 1: sparse scrambled; Row 2: all -1
    raw = torch.tensor(
        [
            [2, 0, 1, -1, -1],
            [900, 12, 512, 4, 333],
            [-1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    got = sync_free_canonical_sort_block_indices(raw)
    exp = torch.tensor(
        [
            [0, 1, 2, -1, -1],
            [4, 12, 333, 512, 900],
            [-1, -1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    assert torch.equal(got, exp)
    # Idempotence & permutation invariance
    assert torch.equal(sync_free_canonical_sort_block_indices(got), exp)


@pytest.mark.cpu
def test_factorial_storage_accounting_one_sided_tis_and_state_clone_restore() -> None:
    assert len(FACTORIAL_ARMS) == 8
    assert ARM_STORAGE_BYTES_PER_TOKEN["M"] == 192
    assert ARM_STORAGE_BYTES_PER_TOKEN["H"] == 16384
    assert ARM_STORAGE_BYTES_PER_TOKEN["HM"] == 16576
    assert ARM_STORAGE_BYTES_PER_TOKEN["HMQ"] == 22720

    # One-sided TIS clip only flags ratio > cap (NOT ratio < 1/cap!)
    lp_s = torch.tensor([0.0, 0.0, 0.0, 0.0])
    lp_t = torch.tensor([-2.0, 0.0, 0.5, 1.0])  # exp = [0.135, 1.0, 1.65, 2.718] -> only 1/4 > 2.0
    assert abs(compute_one_sided_tis_clip(lp_s, lp_t, cap=2.0) - 0.25) < 1e-6

    agg = aggregate_prompt_metrics([{"a": 1.0}, {"a": 3.0}])
    assert agg["a"]["mean"] == 2.0 and agg["a"]["max"] == 3.0

    lin = nn.Linear(4, 3, bias=False)
    named = [("w", lin.weight)]
    snap = clone_trainable_state(named)
    with torch.no_grad():
        lin.weight.add_(5.0)
    assert not torch.allclose(lin.weight, snap["w"])
    restore_trainable_state(named, snap)
    assert torch.equal(lin.weight, snap["w"])
