#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-cpu}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_DIR="${OUT_DIR:-results/h200}"
CACHE_DIR="${CACHE_DIR:-cache}"

case "$MODE" in
  cpu)
    echo "=== Running pure-CPU contract, FP64 oracle, scheduler, and dense-CE tests ==="
    "$PYTHON_BIN" -m pytest tests/ -m cpu -v
    ;;

  kernel)
    echo "=== Running CUDA/Triton Flash-QSA kernel verification & synthetic benchmarks ==="
    "$PYTHON_BIN" -m pytest tests/ -m "cpu or kernel" -v
    "$PYTHON_BIN" -m benchmarks.run synthetic --config configs/h200.toml --out-dir "$OUT_DIR"
    "$PYTHON_BIN" -m benchmarks.run forensics --out-dir "$OUT_DIR"
    ;;

  h200)
    echo "=== Running full single-H200 public reproduction (Qwen4-35B-A3B + WikiText-103) ==="
    rm -f "$OUT_DIR/metrics.jsonl"
    "$PYTHON_BIN" -m benchmarks.run preflight --out-dir "$OUT_DIR"

    # Fetch 114 GB weights + WikiText parquet in background while CPU/kernel tests & synthetic suite run
    "$PYTHON_BIN" -m benchmarks.run fetch --sources configs/sources.toml --out-dir "$OUT_DIR" &
    FETCH_PID=$!

    "$PYTHON_BIN" -m pytest tests/ -m "cpu or kernel" -q
    "$PYTHON_BIN" -m benchmarks.run synthetic --config configs/h200.toml --out-dir "$OUT_DIR"
    "$PYTHON_BIN" -m benchmarks.run forensics --out-dir "$OUT_DIR"

    wait "$FETCH_PID"

    # Resolve local HF snapshot path for weight-backed parity tests
    QWEN4_SNAPSHOT_DIR="$("$PYTHON_BIN" -c '
import tomllib, pathlib
from huggingface_hub import snapshot_download
s = tomllib.loads(pathlib.Path("configs/sources.toml").read_text())["model"]
print(snapshot_download(s["repo"], revision=s["revision"], local_files_only=True))
')"
    export QWEN4_SNAPSHOT_DIR
    echo "Resolved pinned snapshot: $QWEN4_SNAPSHOT_DIR"

    "$PYTHON_BIN" -m benchmarks.run prepare-text --sources configs/sources.toml --cache-dir "$CACHE_DIR"

    # P0 engine correctness gates (separate subprocesses to avoid PLE RAM lingering)
    "$PYTHON_BIN" -m pytest tests/ -m prefix -v
    "$PYTHON_BIN" -m pytest tests/ -m engine -v

    # Separate subprocess for L0..L15 prefix caching -> OS reclaims 41 GB PLE Host RAM cleanly on exit
    "$PYTHON_BIN" -m benchmarks.run prefix \
      --sources configs/sources.toml --config configs/h200.toml \
      --cache-dir "$CACHE_DIR" --out-dir "$OUT_DIR"

    # Separate subprocess for L16..L39 FP32-LoRA training with 138 GiB pre-allocated pinned pool
    "$PYTHON_BIN" -m benchmarks.run train \
      --sources configs/sources.toml --config configs/h200.toml \
      --cache-dir "$CACHE_DIR" --out-dir "$OUT_DIR"

    "$PYTHON_BIN" -m benchmarks.report --input "$OUT_DIR" --output "$OUT_DIR/summary.md" --fig-dir docs/figures
    echo "=== H200 verification complete! Inspect $OUT_DIR/summary.md ==="
    ;;

  report)
    "$PYTHON_BIN" -m benchmarks.report --input "$OUT_DIR" --output "$OUT_DIR/summary.md" --fig-dir docs/figures
    ;;

  *)
    echo "Usage: bash repro.sh {cpu|kernel|h200|report}" >&2
    exit 2
    ;;
esac
