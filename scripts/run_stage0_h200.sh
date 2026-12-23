#!/usr/bin/env bash
# Single-H200 Stage-0 Feasibility Pilot Runner (5-hour / $17.75 hard budget cap)
# Runs inside the vLLM Qwen4 H200 container with separate subprocesses per phase so VRAM/RSS stays clean.
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_DIR="${OUT_DIR:-results/stage0_h200}"
CACHE_DIR="${CACHE_DIR:-cache/stage0}"
mkdir -p "$OUT_DIR" "$CACHE_DIR"

echo "=== [Phase 0] Preflight + CPU contract sanity ==="
"$PYTHON_BIN" -m pytest tests/ -m cpu -q
"$PYTHON_BIN" -m forensics.h200_stage0_pilot preflight --out-json "$OUT_DIR/preflight.json"

echo "=== [Phase 1] Fetch pinned Qwen4-35B-A3B & WikiText-103 fixtures ==="
"$PYTHON_BIN" -m benchmarks.run fetch --sources configs/sources.toml --out-dir "$OUT_DIR"
SNAPSHOT_DIR="$("$PYTHON_BIN" -c '
import tomllib, pathlib
from huggingface_hub import snapshot_download
s = tomllib.loads(pathlib.Path("configs/sources.toml").read_text())["model"]
print(snapshot_download(s["repo"], revision=s["revision"], local_files_only=True))
')"
echo "Resolved snapshot: $SNAPSHOT_DIR"
"$PYTHON_BIN" -m forensics.h200_stage0_pilot preflight --snapshot-dir "$SNAPSHOT_DIR" --out-json "$OUT_DIR/preflight_with_shards.json"

"$PYTHON_BIN" -m benchmarks.run prepare-text \
  --sources configs/sources.toml \
  --cache-dir "$CACHE_DIR/wikitext" \
  --lengths 2051 2052 4097 16384
"$PYTHON_BIN" -m forensics.stage0_runner prepare-fixtures --out-dir "$CACHE_DIR/fixtures"

echo "=== [Phase 2] Build QSA-only diagnostic LoRAs (zero & controlled nonzero) ==="
"$PYTHON_BIN" -m forensics.h200_stage0_pilot build-diagnostic-loras \
  --snapshot-dir "$SNAPSHOT_DIR" \
  --out-dir "$CACHE_DIR/diag_loras"

echo "=== [Phase 3] vLLM TP1 BF16 base capture (2051/2052/4097/16384 + repeatability floor) ==="
"$PYTHON_BIN" -m forensics.vllm_h200_capture \
  --model-path "$SNAPSHOT_DIR" \
  --fixtures-dir "$CACHE_DIR/wikitext/text" \
  --out-dir "$OUT_DIR/vllm_base" \
  --mode base_capture

echo "=== [Phase 4] vLLM 5-level LoRA probe on T=4097 (non-fatal if dynamic LoRA unsupported) ==="
"$PYTHON_BIN" -m forensics.vllm_h200_capture \
  --model-path "$SNAPSHOT_DIR" \
  --fixtures-dir "$CACHE_DIR/wikitext/text" \
  --out-dir "$OUT_DIR/vllm_lora_inactive" \
  --mode lora_probe --enable-lora \
  --adapter-hash base \
  --trace-dir-to-rescore "$OUT_DIR/vllm_base/vllm_base_T4097" || echo "[WARN] lora_inactive probe failed"

"$PYTHON_BIN" -m forensics.vllm_h200_capture \
  --model-path "$SNAPSHOT_DIR" \
  --fixtures-dir "$CACHE_DIR/wikitext/text" \
  --out-dir "$OUT_DIR/vllm_lora_zero" \
  --mode lora_probe --enable-lora \
  --adapter-dir "$CACHE_DIR/diag_loras/qsa_suffix_zero_r32" \
  --adapter-hash diag_zero \
  --trace-dir-to-rescore "$OUT_DIR/vllm_base/vllm_base_T4097" || echo "[WARN] lora_zero probe failed"

"$PYTHON_BIN" -m forensics.vllm_h200_capture \
  --model-path "$SNAPSHOT_DIR" \
  --fixtures-dir "$CACHE_DIR/wikitext/text" \
  --out-dir "$OUT_DIR/vllm_lora_nonzero" \
  --mode lora_probe --enable-lora \
  --adapter-dir "$CACHE_DIR/diag_loras/qsa_suffix_controlled_nonzero_r32" \
  --adapter-hash diag_nonzero \
  --trace-dir-to-rescore "$OUT_DIR/vllm_base/vllm_base_T4097" || echo "[WARN] lora_nonzero probe failed"

echo "=== [Phase 5] Independent HF L0..L15 h15 reference validation (separate subprocess) ==="
"$PYTHON_BIN" -m forensics.trainer_h200_replay \
  --snapshot-dir "$SNAPSHOT_DIR" \
  --vllm-trace-dir "$OUT_DIR/vllm_base/vllm_base_T4097" \
  --out-dir "$OUT_DIR/trainer_T4097" \
  --build-hf-h15-only

echo "=== [Phase 6] qwen4-flash-qsa suffix replay matrix + 1 real RLOO step (theta -> theta+) ==="
"$PYTHON_BIN" -m forensics.trainer_h200_replay \
  --snapshot-dir "$SNAPSHOT_DIR" \
  --vllm-trace-dir "$OUT_DIR/vllm_base/vllm_base_T4097" \
  --hf-h15-pt "$OUT_DIR/trainer_T4097/hf_h15_ref.pt" \
  --out-dir "$OUT_DIR/trainer_T4097" \
  --run-rloo-step

echo "=== [Phase 7] Re-score deployed theta+ in vLLM (natural routing) & compute E_update ==="
ADAPTER_FP="$("$PYTHON_BIN" -c 'import json, pathlib; print(json.loads(pathlib.Path("'"$OUT_DIR"'/trainer_T4097/adapter_step1/publication_manifest.json").read_text())["adapter_fingerprint"])')"
"$PYTHON_BIN" -m forensics.vllm_h200_capture \
  --model-path "$SNAPSHOT_DIR" \
  --fixtures-dir "$CACHE_DIR/wikitext/text" \
  --out-dir "$OUT_DIR/vllm_step1" \
  --mode score_adapter --enable-lora \
  --adapter-dir "$OUT_DIR/trainer_T4097/adapter_step1" \
  --adapter-hash "$ADAPTER_FP" \
  --policy-step 1 \
  --trace-dir-to-rescore "$OUT_DIR/vllm_base/vllm_base_T4097" || echo "[WARN] score_adapter dynamic LoRA failed; fallback to merged BF16"

"$PYTHON_BIN" -m forensics.stage0_runner compare-traces \
  --serve-before "$OUT_DIR/vllm_base/vllm_base_T4097" \
  --train-before "$OUT_DIR/trainer_T4097/trainer_G0_Q0_M0_H0" \
  --serve-after "$OUT_DIR/vllm_step1/vllm_score_adapter_step1" \
  --train-after "$OUT_DIR/trainer_T4097/trainer_step1" \
  --out-json "$OUT_DIR/e_update_report_T4097.json"

echo "=== Stage-0 H200 Pilot Complete! Artifacts in $OUT_DIR ==="
