#!/usr/bin/env bash
set -euo pipefail

# Stage-1A end-to-end single-H200 runner (strictly separated subprocesses per vLLM engine)
# Expected total runtime: ~2.5-3.2 hours (~$9-$12 at $3.66/hr; well inside $15.50 cap).

SNAP="${1:?Usage: bash scripts/run_stage1a_h200.sh <hf_snapshot_dir>}"
ROOT="${2:-/workspace/qwen4-flash-qsa}"
OUT="${ROOT}/results/stage1a_h200"
FIX="${ROOT}/cache/stage1a/text"
DIAG="${ROOT}/cache/stage1a/diag_loras"

mkdir -p "${OUT}/exp0_kernel" "${OUT}/exp1_factorial" "${OUT}/exp2_paired_rloo" "${FIX}" "${DIAG}"
cd "${ROOT}"

export VLLM_ENABLE_V1_MULTIPROCESSING=0
export HF_HUB_ENABLE_HF_TRANSFER=1

echo "=== [0/4] Prepare WikiText-103 fixtures (16K, 32K, 131K) + Diagnostic LoRAs ==="
python3 benchmarks/run.py prepare-text --model-dir "${SNAP}" --cache-dir "${ROOT}/cache/stage1a" --lengths 16384 32768 131072
python3 -m forensics.h200_stage0_pilot make-diag-loras --snapshot-dir "${SNAP}" --out-dir "${DIAG}"

ZERO_LORA="${DIAG}/qsa_suffix_zero_r32"
NZ_LORA="${DIAG}/qsa_suffix_controlled_nonzero_r32"

echo "=== [1/4] EXP 0: Kernel microbench, E2E overhead (unpatched vs sort), and 3x3 LoRA matrix ==="
python3 -m forensics.stage1a_kernel_suite microbench \
  --out-json "${OUT}/exp0_kernel/microbench.json"

python3 -m forensics.stage1a_kernel_suite e2e-overhead \
  --model-path "${SNAP}" --fixtures-dir "${FIX}" \
  --out-json "${OUT}/exp0_kernel/e2e_unpatched.json"

python3 -m forensics.stage1a_kernel_suite e2e-overhead \
  --model-path "${SNAP}" --fixtures-dir "${FIX}" --canonical-sort \
  --out-json "${OUT}/exp0_kernel/e2e_canonical_sort.json"

for RED in atomic split_k_1 kernel; do
  python3 -m forensics.stage1a_kernel_suite lora-cell \
    --model-path "${SNAP}" --fixtures-dir "${FIX}" \
    --zero-lora "${ZERO_LORA}" --nonzero-lora "${NZ_LORA}" \
    --reduction-mode "${RED}" \
    --out-json "${OUT}/exp0_kernel/lora_${RED}_sortOFF.json"

  python3 -m forensics.stage1a_kernel_suite lora-cell \
    --model-path "${SNAP}" --fixtures-dir "${FIX}" \
    --zero-lora "${ZERO_LORA}" --nonzero-lora "${NZ_LORA}" \
    --reduction-mode "${RED}" --canonical-sort \
    --out-json "${OUT}/exp0_kernel/lora_${RED}_sortON.json"
done

echo "=== [2/4] EXP 1: 8-prompt x {4097, 16384} rollout+prefill capture & corrected 8-arm factorial ==="
python3 -m forensics.stage1a_factorial capture \
  --model-path "${SNAP}" --fixtures-dir "${FIX}" \
  --out-dir "${OUT}/exp1_factorial" --n-prompts 8 --max-new-tokens 128

python3 -m forensics.stage1a_factorial hf-h15 \
  --snapshot-dir "${SNAP}" --out-dir "${OUT}/exp1_factorial" --n-prompts 8

python3 -m forensics.stage1a_factorial replay \
  --snapshot-dir "${SNAP}" --out-dir "${OUT}/exp1_factorial" --n-prompts 8

echo "=== [3/4] EXP 2: Verifiable code-repair cohort rollout + paired RLOO arms (lr=0, 2e-5, 5e-5) ==="
python3 -m forensics.stage1a_paired_rloo rollout-cohort \
  --model-path "${SNAP}" --zero-lora "${ZERO_LORA}" \
  --out-dir "${OUT}/exp2_paired_rloo" --completions-per-problem 4 --max-new-tokens 512 --target-mixed-problems 4

python3 -m forensics.stage1a_paired_rloo hf-h15 \
  --snapshot-dir "${SNAP}" --out-dir "${OUT}/exp2_paired_rloo"

python3 -m forensics.stage1a_paired_rloo train-paired \
  --snapshot-dir "${SNAP}" --out-dir "${OUT}/exp2_paired_rloo" --lr 2e-5 --steps 1

python3 -m forensics.stage1a_paired_rloo train-paired \
  --snapshot-dir "${SNAP}" --out-dir "${OUT}/exp2_paired_rloo" --lr 5e-5 --steps 3

python3 -m forensics.stage1a_paired_rloo eval-vllm \
  --model-path "${SNAP}" --zero-lora "${ZERO_LORA}" \
  --out-dir "${OUT}/exp2_paired_rloo" --tag lr2em05_s1

python3 -m forensics.stage1a_paired_rloo eval-vllm \
  --model-path "${SNAP}" --zero-lora "${ZERO_LORA}" \
  --out-dir "${OUT}/exp2_paired_rloo" --tag lr5em05_s3

echo "=== [4/4] STAGE-1A COMPLETE ==="
ls -lh "${OUT}/exp0_kernel/" "${OUT}/exp1_factorial/factorial_8arm_report.json" "${OUT}/exp2_paired_rloo/"
