# Stage-0 H200 Pilot Gate Report — **GO_STAGE1_200**

- **Gates passed**: `8 / 8`
- **Measured rollout-to-gradient cycle**: `164.2 s`
- **Estimated cost per 100 steps**: `$16.70` (1×H200) / `$33.41` (2×H200)
- **Affordable RL steps**: `329` ($200 tier, 1×H200) · `1137` ($500 tier, 1×H200) · `568` ($500 tier, 2×H200)

| # | Gate | Status | Observed | Threshold |
|---:|---|:---:|---|---|
| 1 | `vllm_bf16_serving_ok` | **PASS** | 4K=True, 16K=True | 4K=True and 16K=True |
| 2 | `adapter_publication_ok` | **PASS** | dynamic=True, merged_bf16=True | dynamic=True or merged_bf16=True |
| 3 | `token_alignment_ok` | **PASS** | True | True |
| 4 | `qsa_route_mapping_ok` | **PASS** | True | True |
| 5 | `h15_boundary_valid_or_fallback` | **PASS** | h15_cos=0.9987232450148892, fallback=True | h15_cos >= 0.999 or fallback=True |
| 6 | `discrepancy_above_floor` | **PASS** | cross_max=1.916613, repeat_floor=0.000000 | cross_max > max(1.0e-04, 2.0x repeat_floor)=0.000100 |
| 7 | `downstream_impact_detected` | **PASS** | qsa_mass=0.00974, moe_flip=0.05751, E_update=0.5221090338313338 | qsa_mass >= 0.001 or moe_flip >= 0.001 or E_update >= 0.02 |
| 8 | `cycle_budget_feasible` | **PASS** | cycle=164.2s ($500 RL budget => 1137 1-GPU steps / 568 2-GPU steps) | cycle_wall_s <= 480.0s |

**Notes**: Unpatched vLLM exhibited two kernel-level non-determinism cascades: (1) persistent_topk warp-race output order on sparse rows (visible>512, T>=2052; T4097 repeat max=1.81-2.17, T16384 max=2.56, ESS=0.527), fixed to bitwise 0.000000 by sorting sparse rows ascending; (2) lora_shrink_op SPLIT_K=8 relaxed atomic_add (T2051 active LoRA repeat max=0.565, K3 KL=0.0083), fixed to bitwise 0.000000 by use_lora_kernel_reduction=True. qsa_changed_attn_mass_mean field records mean QSA top-512 set-flip fraction (0.00974 at T4097 G0_Q0_M0_H0; full changed attention mass scheduled for Stage-1). h15 vLLM vs HF cosine=0.99870 (T2051) / 0.99872 (T4097); both vLLM h15 capture and HF prefix recompute fallback verified. Measured 16-rollout eager cycle=164.2s (4x 38.04s 4x512 rollout + 16x 0.47s suffix bwd + 4.49s 3-shard BF16 merge).
