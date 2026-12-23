"""Pure-CPU mathematical reference tests for RLOO, TIS, and `engine.loss.chunked_cross_entropy_and_dh`."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from engine.loss import chunked_cross_entropy_and_dh
from rlvr.rloo import (
    compute_rloo_advantages,
    rloo_loss_scale_for_chunked_ce,
    rloo_policy_gradient_reference,
    tis_policy_gradient_reference,
)


class _TinyHCMixer(nn.Module):
    """Minimal deterministic 4-stream mixer `[1, T, 4*H] -> [1, T, H]` matching Qwen4 interface."""

    def __init__(self, hidden_dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(4 * hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (self.proj(x),)


@pytest.mark.cpu
def test_rloo_advantages_exact_loo_and_group_stats() -> None:
    # 3 prompts x K=4 rollouts: all-fail, mixed (1 pass), all-pass
    rewards = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    adv, stats = compute_rloo_advantages(rewards, group_size=4)
    assert stats.n_prompts == 3
    assert stats.all_fail_groups == 1
    assert stats.mixed_groups == 1
    assert stats.all_pass_groups == 1
    assert stats.mixed_group_fraction == pytest.approx(1.0 / 3.0)
    assert stats.zero_advantage_fraction == pytest.approx(8.0 / 12.0)

    # All-fail and all-pass groups have strictly zero advantage
    assert torch.all(adv[:4] == 0.0)
    assert torch.all(adv[8:] == 0.0)
    # Mixed group [1, 0, 0, 0]: LOO baselines are [0, 1/3, 1/3, 1/3] -> A = [+1, -1/3, -1/3, -1/3]
    expected_mixed = torch.tensor([1.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], dtype=torch.float32)
    assert torch.allclose(adv[4:8], expected_mixed, atol=1e-6)
    assert float(adv[4:8].sum().item()) == pytest.approx(0.0, abs=1e-6)
    assert not adv.requires_grad


@pytest.mark.cpu
@pytest.mark.parametrize("length_norm", ["sequence_sum", "token_mean"])
def test_rloo_chunked_ce_bridge_matches_autograd_oracle_across_signs_and_lengths(length_norm: str) -> None:
    """Verify exact gradient equivalence between `chunked_cross_entropy_and_dh(loss_scale=...)` and autograd.

    Tests:
      - Variable-length trajectories (different T and different prompt/response splits)
      - Positive, negative, AND strictly zero advantages (uniform-reward group)
      - Zero gradient on all prompt positions AND final token `T - 1`
      - Exact equivalence of microbatch accumulation across sequences
    """
    torch.manual_seed(2026)
    H, V = 8, 29
    mixer = _TinyHCMixer(hidden_dim=H).double()
    lm_head = nn.Linear(H, V, bias=False).double()

    # 4 variable-length sequences in one microbatch (advantages: +1.0, -0.5, 0.0, -0.5)
    seq_specs = [
        (11, 4, +1.0),   # T=11, prompt=[0..3], response=[4..10] (7 resp tokens)
        (15, 6, -0.5),   # T=15, prompt=[0..5], response=[6..14] (9 resp tokens)
        (9, 3, 0.0),     # T=9, zero advantage (uniform group) -> zero grad!
        (13, 8, -0.5),   # T=13, prompt=[0..7], response=[8..12] (5 resp tokens)
    ]
    batch_size = len(seq_specs)

    h_inputs: list[torch.Tensor] = []
    token_seqs: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    advs: list[float] = []

    for T, prompt_len, adv in seq_specs:
        h = torch.randn((1, T, 4 * H), dtype=torch.float64)
        toks = torch.randint(0, V, (T,), dtype=torch.int64)
        mask = torch.zeros(T, dtype=torch.bool)
        mask[prompt_len:] = True
        h_inputs.append(h)
        token_seqs.append(toks)
        masks.append(mask)
        advs.append(adv)

    # 1. Independent pure-PyTorch autograd reference (accumulated across variable-length sequences)
    ref_dhs: list[torch.Tensor] = []
    mixer_ref = _TinyHCMixer(hidden_dim=H).double()
    mixer_ref.load_state_dict(mixer.state_dict())
    mixer_ref.zero_grad()
    for h, toks, mask, adv in zip(h_inputs, token_seqs, masks, advs):
        h_var = h.detach().clone().requires_grad_(True)
        h_mix = mixer_ref(h_var)[0]
        logits = lm_head(h_mix)  # [1, T, V]
        loss_i = rloo_policy_gradient_reference(
            logits,
            toks.unsqueeze(0),
            mask.unsqueeze(0),
            torch.tensor([adv], dtype=torch.float64),
            length_norm=length_norm,
        ) / float(batch_size)
        loss_i.backward()
        ref_dhs.append(h_var.grad.detach().clone())
    ref_mixer_w_grad = mixer_ref.proj.weight.grad.detach().clone()

    # 2. `chunked_cross_entropy_and_dh` using `rloo_loss_scale_for_chunked_ce` with microbatch accumulation
    mixer_f32 = _TinyHCMixer(hidden_dim=H).float()
    mixer_f32.load_state_dict({k: v.float() for k, v in mixer.state_dict().items()})
    mixer_f32.zero_grad()
    lm_f32 = nn.Linear(H, V, bias=False).float()
    lm_f32.load_state_dict({k: v.float() for k, v in lm_head.state_dict().items()})

    for idx, (h, toks, mask, adv) in enumerate(zip(h_inputs, token_seqs, masks, advs)):
        labels = torch.full_like(toks, -100)
        labels[mask] = toks[mask]
        n_resp = int(mask.sum().item())
        scale = rloo_loss_scale_for_chunked_ce(
            adv, n_resp, batch_size, length_norm=length_norm
        )

        _, dh_ce, n_sup = chunked_cross_entropy_and_dh(
            h.float(),
            mixer_f32,
            lm_f32,
            labels,
            loss_scale=scale,
            chunk_toks=3,  # deliberately trigger partial trailing chunks!
            seg_mixer=5,
        )
        assert n_sup == n_resp
        # Exact match with independent FP64 autograd oracle (including sign flip for negative advantage!)
        assert torch.allclose(dh_ce.double(), ref_dhs[idx], atol=1e-5, rtol=1e-5), (
            f"Seq {idx} (adv={adv}, norm={length_norm}) max_diff="
            f"{(dh_ce.double() - ref_dhs[idx]).abs().max().item()}"
        )

        # Prompt positions strictly before the first response prediction position have ZERO gradient
        first_resp = int(mask.nonzero(as_tuple=False)[0].item())
        assert torch.all(dh_ce[:, : first_resp - 1, :] == 0.0)
        # Final token position T - 1 has ZERO gradient
        assert torch.all(dh_ce[:, -1, :] == 0.0)
        # Zero-advantage trajectory produces strictly ZERO gradient everywhere
        if adv == 0.0:
            assert torch.all(dh_ce == 0.0)

    # Accumulated microbatch weight gradient on hc_mixer matches exact autograd sum across all 4 sequences!
    assert mixer_f32.proj.weight.grad is not None
    assert torch.allclose(mixer_f32.proj.weight.grad.double(), ref_mixer_w_grad, atol=1e-5, rtol=1e-5)


@pytest.mark.cpu
def test_tis_reference_on_policy_equivalence_and_detached_clipping() -> None:
    torch.manual_seed(7)
    B, T, V = 2, 10, 17
    logits = torch.randn((B, T, V), dtype=torch.float32, requires_grad=True)
    toks = torch.randint(0, V, (B, T), dtype=torch.int64)
    mask = torch.zeros((B, T), dtype=torch.bool)
    mask[:, 4:] = True
    adv = torch.tensor([1.0, -1.0], dtype=torch.float32)

    # Exact on-policy behavior_logprobs -> TIS gradient == vanilla RLOO gradient
    with torch.no_grad():
        lp_all = torch.log_softmax(logits[:, :-1, :], dim=-1)
        exact_mu = torch.full((B, T), float("nan"), dtype=torch.float32)
        exact_mu[:, 1:] = lp_all.gather(-1, toks[:, 1:].unsqueeze(-1)).squeeze(-1)

    l_rloo = rloo_policy_gradient_reference(logits, toks, mask, adv)
    g_rloo = torch.autograd.grad(l_rloo, logits)[0]

    l_tis, stats_on = tis_policy_gradient_reference(logits, toks, mask, adv, exact_mu, tis_cap=2.0)
    g_tis = torch.autograd.grad(l_tis, logits)[0]
    assert torch.allclose(g_tis, g_rloo, atol=1e-6)
    assert stats_on["tis_clipped_fraction"] == pytest.approx(0.0)

    # Off-policy behavior_logprobs shifted by -3.0 (ratio = e^3 ~ 20.1 > cap=2.0)
    # Since every response token hits tis_cap=2.0 and weight is detached, grad must be EXACTLY 2.0 * g_rloo!
    stale_mu = exact_mu - 3.0
    l_tis_clip, stats_clip = tis_policy_gradient_reference(logits, toks, mask, adv, stale_mu, tis_cap=2.0)
    g_tis_clip = torch.autograd.grad(l_tis_clip, logits)[0]
    assert stats_clip["tis_clipped_fraction"] == pytest.approx(1.0)
    assert torch.allclose(g_tis_clip, 2.0 * g_rloo, atol=1e-5)
