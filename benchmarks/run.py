"""Unified CLI orchestrator for reproducible Project A verification on a single H200.

Subcommands:
  preflight     - Check GPU, Host RAM, NVMe disk, PyTorch/Triton/FLA/Transformers versions; emit manifest.json + env.freeze.txt
  fetch         - Download pinned Qwen/Qwen4-35B-A3B checkpoint + WikiText-103 parquet
  prepare-text  - Deterministically tokenize & hash WikiText-103 sequences (16K, 131K, 432K, 842K)
  synthetic     - Run operator scaling, rho_64 sweep, layout comparison, and 30-repeat atomic spread
  prefix        - Separate-process frozen L0..L15 cache construction (exits cleanly to reclaim 41 GB PLE RAM)
  train         - Separate-process L16..L39 FP32-LoRA steady-state training benchmark (warmup + measured steps)
  forensics     - Run all 3 standalone GPU forensic probes (IndexBackward0, MoE determinism, pinned alloc)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:  # Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

import torch


def _load_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _git_info(repo_root: Path) -> dict[str, Any]:
    def _run(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=repo_root, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return "unknown"

    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "dirty": bool(_run(["git", "status", "--porcelain"])),
    }


def cmd_preflight(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]

    # Capture environment snapshot cleanly
    try:
        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
        # Sanitize editable local paths
        clean_lines = [ln for ln in freeze.splitlines() if not ln.startswith("-e ")]
        (out_dir / "env.freeze.txt").write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
    except Exception:
        pass

    gpu_info: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "name": props.name,
                "vram_gib": round(props.total_memory / (1024**3), 2),
                "sm": f"{props.major}.{props.minor}",
                "cuda_version": torch.version.cuda,
            }
        )

    mem_gib = -1.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    mem_gib = round(int(ln.split()[1]) / (1024**2), 2)
                    break
    except Exception:
        pass

    disk_free_gib = round(shutil.disk_usage(out_dir).free / (1024**3), 2)
    pkgs: dict[str, str] = {"torch": torch.__version__}
    for mod_name in ("triton", "transformers", "peft", "accelerate", "fla"):
        try:
            m = __import__(mod_name)
            pkgs[mod_name] = str(getattr(m, "__version__", "installed"))
        except Exception:
            pkgs[mod_name] = "not_installed"

    manifest = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": _git_info(repo_root),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": gpu_info,
        "host_ram_gib": mem_gib,
        "disk_free_gib": disk_free_gib,
        "packages": pkgs,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    from huggingface_hub import hf_hub_download, snapshot_download

    src = _load_toml(Path(args.sources))
    t0 = time.perf_counter()
    snap = snapshot_download(
        repo_id=src["model"]["repo"],
        revision=src["model"]["revision"],
    )
    pq = hf_hub_download(
        repo_id=src["dataset"]["repo"],
        filename=src["dataset"]["file"],
        repo_type="dataset",
        revision=src["dataset"]["revision"],
    )
    elapsed = round(time.perf_counter() - t0, 2)
    rec = {"kind": "fetch", "snapshot_dir": snap, "parquet_path": pq, "elapsed_s": elapsed}
    print(json.dumps(rec, indent=2))
    if args.out_dir:
        _append_jsonl(Path(args.out_dir) / "metrics.jsonl", rec)
    return 0


def cmd_prepare_text(args: argparse.Namespace) -> int:
    from .inputs import prepare_wikitext_sequences

    src = _load_toml(Path(args.sources))
    lengths = [int(x) for x in (args.lengths or src["benchmark"]["lengths"])]
    man = prepare_wikitext_sequences(
        model_repo=src["model"]["repo"],
        model_revision=src["model"]["revision"],
        tokenizer_subfolder=src["model"]["tokenizer_subfolder"],
        dataset_repo=src["dataset"]["repo"],
        dataset_revision=src["dataset"]["revision"],
        dataset_file=src["dataset"]["file"],
        dataset_sha256=src["dataset"]["sha256"],
        lengths=lengths,
        out_dir=Path(args.cache_dir) / "text",
    )
    print(json.dumps(man, indent=2))
    return 0


def cmd_synthetic(args: argparse.Namespace) -> int:
    from .kernel import run_synthetic_kernel_benchmarks

    cfg = _load_toml(Path(args.config))
    b = cfg["benchmarks"]
    recs = run_synthetic_kernel_benchmarks(
        lengths=[16384, 131072, 432821],
        rho_banks_list=b["synthetic_rho_banks"],
        short_repeats=int(b["kernel_short_repeats"]),
        long_repeats=int(b["kernel_long_repeats"]),
        cudnn_432k_repeats=int(b["cudnn_432k_repeats"]),
        relaxed_repeats=int(b["relaxed_atomic_repeats"]),
    )
    metrics_path = Path(args.out_dir) / "metrics.jsonl"
    for r in recs:
        _append_jsonl(metrics_path, r)
    print(f"Wrote {len(recs)} synthetic kernel records to {metrics_path}")
    return 0


def cmd_prefix(args: argparse.Namespace) -> int:
    """Separate-process L0..L15 frozen prefix cache builder (reclaims 41 GB PLE RAM on exit)."""
    from huggingface_hub import snapshot_download
    from transformers import Qwen4MoeForConditionalGeneration

    from engine.prefix import (
        build_cache_metadata,
        patch_prefix_layers_for_extreme_context,
        run_prefix_text_sequence,
        save_prefix_cache,
    )

    src = _load_toml(Path(args.sources))
    cfg = _load_toml(Path(args.config))
    cache_dir = Path(args.cache_dir).resolve()
    text_man = json.loads((cache_dir / "text" / "text_manifest.json").read_text(encoding="utf-8"))
    lengths = [int(x) for x in (args.lengths or cfg["benchmarks"]["lengths"])]

    snap = Path(snapshot_download(src["model"]["repo"], revision=src["model"]["revision"], local_files_only=True))
    index_data = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    ple_mods = sorted(
        {k.split(".ngram_embedding")[0] + ".ngram_embedding" for k in index_data["weight_map"] if ".ngram_embedding" in k}
    )
    device_map = {"": 0} | {pm: "cpu" for pm in ple_mods}

    t_ld = time.perf_counter()
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(snap), dtype=torch.bfloat16, device_map=device_map, trust_remote_code=True, low_cpu_mem_usage=True
    )
    model.eval()
    prefix_end = int(cfg["architecture"]["prefix_end_layer"])
    # Free unused L16..L39, visual encoder, and lm_head (~40 GiB VRAM headroom for 842K caching)
    lm = model.model.language_model
    for li in range(prefix_end, len(lm.layers)):
        lm.layers[li] = torch.nn.Identity()
    if hasattr(model.model, "visual"):
        model.model.visual = torch.nn.Identity()
    if hasattr(model, "lm_head"):
        model.lm_head = torch.nn.Identity()
    gc.collect()
    torch.cuda.empty_cache()

    patch_prefix_layers_for_extreme_context(
        lm,
        prefix_end_layer=prefix_end,
        seg_size=int(cfg["engine"]["seg_size"]),
        ple_chunk_size=int(cfg["architecture"]["ple_chunk_size"]),
        ple_overlap=int(cfg["architecture"]["ple_overlap"]),
    )
    load_s = round(time.perf_counter() - t_ld, 2)

    metrics_path = Path(args.out_dir) / "metrics.jsonl"
    for L in lengths:
        seq_pack = torch.load(text_man["sequences"][str(L)]["path"], map_location="cpu", weights_only=True)
        ids = seq_pack["input_ids"]
        h_cpu, cos_cpu, sin_cpu, stats = run_prefix_text_sequence(model, ids, prefix_end_layer=prefix_end)
        meta = build_cache_metadata(
            model_repo=src["model"]["repo"],
            model_revision=src["model"]["revision"],
            tokenizer_subfolder=src["model"]["tokenizer_subfolder"],
            input_ids=ids,
            prefix_end_layer=prefix_end,
            shape=tuple(h_cpu.shape),
        )
        out_pt = save_prefix_cache(
            cache_dir / "prefix" / f"wikitext_T{L}_l15.pt",
            h_boundary=h_cpu,
            cos=cos_cpu,
            sin=sin_cpu,
            input_ids=ids,
            metadata=meta,
        )
        rec = {
            "kind": "prefix_build",
            "T": L,
            "prefix_load_s": load_s,
            "cache_path": str(out_pt),
            "cache_file_gib": round(out_pt.stat().st_size / (1024**3), 3),
            **stats,
        }
        _append_jsonl(metrics_path, rec)
        print(json.dumps(rec))
        del h_cpu, cos_cpu, sin_cpu
        gc.collect()
        torch.cuda.empty_cache()
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Separate-process L16..L39 steady-state FP32-LoRA training benchmark."""
    from huggingface_hub import snapshot_download

    from engine.model import get_fla_delta_fn, load_suffix_model_with_fp32_lora
    from engine.offload import PreAllocatedPinnedPool
    from engine.prefix import build_cache_metadata, load_prefix_cache, validate_cache_metadata
    from engine.suffix import compute_qsa_top_groups_only, gdn_layer_forward_segmented, run_r9_stack_backward
    from .inputs import measure_rho_64

    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    src = _load_toml(Path(args.sources))
    cfg = _load_toml(Path(args.config))
    cache_dir = Path(args.cache_dir).resolve()
    lengths = [int(x) for x in (args.lengths or cfg["benchmarks"]["lengths"])]
    warmup = int(args.warmup if args.warmup is not None else cfg["benchmarks"]["train_warmup_steps"])
    steps = int(args.steps if args.steps is not None else cfg["benchmarks"]["train_measured_steps"])

    snap = Path(snapshot_download(src["model"]["repo"], revision=src["model"]["revision"], local_files_only=True))
    model, named_trainable, load_stats = load_suffix_model_with_fp32_lora(
        snap,
        start_layer=int(cfg["architecture"]["suffix_start_layer"]),
        lora_r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["alpha"]),
        seed=int(src["benchmark"]["seed"]),
    )
    trainable = [p for _, p in named_trainable]
    optimizer = torch.optim.AdamW(
        trainable, lr=float(cfg["engine"]["lr"]), weight_decay=float(cfg["engine"]["weight_decay"])
    )
    active_lm = model.get_base_model().model.language_model
    layer_indices = list(range(int(cfg["architecture"]["suffix_start_layer"]), len(active_lm.layers)))
    for li in layer_indices:
        active_lm.layers[li].gradient_checkpointing = False
    hc_mixer = active_lm.hyper_connection_mixer
    lm_head = model.get_base_model().lm_head
    delta_fn = get_fla_delta_fn()

    pool = PreAllocatedPinnedPool(float(cfg["engine"]["pinned_pool_gib"]), pin_memory=True)
    metrics_path = Path(args.out_dir) / "metrics.jsonl"
    _append_jsonl(
        metrics_path,
        {"kind": "engine_setup", **load_stats, "pinned_pool_gib": pool.pool_gib, "pinned_pool_init_s": round(pool.init_s, 2)},
    )

    for L in lengths:
        pack_path = cache_dir / "prefix" / f"wikitext_T{L}_l15.pt"
        pack = load_prefix_cache(pack_path)
        expected = build_cache_metadata(
            model_repo=src["model"]["repo"],
            model_revision=src["model"]["revision"],
            tokenizer_subfolder=src["model"]["tokenizer_subfolder"],
            input_ids=pack["input_ids"],
            prefix_end_layer=int(cfg["architecture"]["prefix_end_layer"]),
            shape=tuple(pack["h_boundary"].shape),
        )
        validate_cache_metadata(pack["metadata"], expected)

        h_cpu = pack["h_boundary"]
        cos_gpu = pack["cos"].cuda(non_blocking=True)
        sin_gpu = pack["sin"].cuda(non_blocking=True)
        labels_gpu = pack["input_ids"].cuda(non_blocking=True)

        # Measure real learned QSA route expansion rho_64 on L19's true post-L18 input at 432K!
        if L == 432821:
            qsa_l = active_lm.layers[19]
            if hasattr(qsa_l, "self_attn"):
                with torch.no_grad():
                    h_tmp = h_cpu.cuda()
                    for gdn_li in (16, 17, 18):
                        h_next, _ = gdn_layer_forward_segmented(
                            active_lm.layers[gdn_li], h_tmp, seg_size=int(cfg["engine"]["seg_size"]), delta_fn=delta_fn
                        )
                        del h_tmp
                        h_tmp = h_next
                    topg_real = compute_qsa_top_groups_only(
                        qsa_l.self_attn.indexer, h_tmp, qsa_l.attn_hyper_connection, cos_gpu, sin_gpu
                    )
                    rho_real = measure_rho_64(topg_real)
                    _append_jsonl(metrics_path, {"kind": "public_route_rho", "T": L, "layer": 19, **rho_real})
                    del h_tmp, topg_real
                torch.cuda.empty_cache()

        step_records: list[dict[str, Any]] = []
        for it in range(warmup + steps):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            rep = run_r9_stack_backward(
                active_lm.layers,
                layer_indices,
                hc_mixer,
                lm_head,
                h_cpu,
                cos_gpu,
                sin_gpu,
                labels_gpu,
                pinned_pool=pool,
                delta_fn=delta_fn,
                seg_size=int(cfg["engine"]["seg_size"]),
                ce_chunk_toks=int(cfg["engine"]["ce_chunk_toks"]),
                gpu_budget_gib=float(cfg["engine"]["gpu_budget_gib"]),
                prefetch_max_layer_gib=float(cfg["engine"]["prefetch_max_layer_gib"]),
                indexer_tf32=bool(cfg["engine"]["indexer_tf32"]),
                check_lse_finite=bool(cfg["engine"]["check_lse_finite"]),
            )
            grad_finite = all(bool(torch.isfinite(p.grad).all().item()) for p in trainable if p.grad is not None)
            if not grad_finite:
                raise FloatingPointError(f"Non-finite LoRA gradient detected at T={L}, step={it}")
            optimizer.step()
            torch.cuda.synchronize()
            full_update_s = round(time.perf_counter() - ts, 3)
            rep["full_update_s"] = full_update_s
            rep["full_update_context_tok_s"] = round(L / max(full_update_s, 1e-6), 1)
            rep["grad_finite"] = grad_finite
            rep["is_warmup"] = it < warmup
            if it >= warmup:
                step_records.append(rep)

        upd_times = [r["full_update_s"] for r in step_records]
        med_s = round(statistics.median(upd_times), 3)
        summary = {
            "kind": "train_benchmark",
            "T": L,
            "n_sup": step_records[0]["n_sup"],
            "measured_steps": len(step_records),
            "label": "feasibility_n1" if len(step_records) == 1 else "steady_state",
            "median_update_s": med_s,
            "min_update_s": min(upd_times),
            "max_update_s": max(upd_times),
            "context_tok_s": round(L / max(med_s, 1e-6), 1),
            "sup_tok_s": round(step_records[0]["n_sup"] / max(med_s, 1e-6), 1),
            "peak_vram_alloc_gib": max(r["peak_vram_alloc_gib"] for r in step_records),
            "peak_vram_reserved_gib": max(r["peak_vram_reserved_gib"] for r in step_records),
            "gpu_slots": step_records[0]["gpu_slots"],
            "host_slots": step_records[0]["host_slots"],
            "skipped_layers": step_records[0]["skipped_layers"],
            "prefetch_enabled": step_records[0]["prefetch_enabled"],
            "transfers": step_records[-1]["transfers"],
            "loss_first": step_records[0]["loss"],
            "loss_last": step_records[-1]["loss"],
            "all_grads_finite": all(r["grad_finite"] for r in step_records),
        }
        _append_jsonl(metrics_path, summary)
        print(json.dumps(summary, indent=2))
        del h_cpu, cos_gpu, sin_gpu, labels_gpu, pack
        gc.collect()
        torch.cuda.empty_cache()

    return 0


def cmd_forensics(args: argparse.Namespace) -> int:
    from .forensics import (
        probe_index_backward_contention,
        probe_moe_combine_determinism,
        probe_pinned_allocation_overhead,
    )

    metrics_path = Path(args.out_dir) / "metrics.jsonl"
    for fn in (probe_index_backward_contention, probe_moe_combine_determinism, probe_pinned_allocation_overhead):
        rec = fn()
        _append_jsonl(metrics_path, rec)
        print(json.dumps(rec, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="qwen4-flash-qsa benchmark orchestrator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--out-dir", default="results/h200")

    p_f = sub.add_parser("fetch")
    p_f.add_argument("--sources", default="configs/sources.toml")
    p_f.add_argument("--out-dir", default="results/h200")

    p_pt = sub.add_parser("prepare-text")
    p_pt.add_argument("--sources", default="configs/sources.toml")
    p_pt.add_argument("--cache-dir", default="cache")
    p_pt.add_argument("--lengths", nargs="*", type=int, default=None)

    p_syn = sub.add_parser("synthetic")
    p_syn.add_argument("--config", default="configs/h200.toml")
    p_syn.add_argument("--out-dir", default="results/h200")

    p_px = sub.add_parser("prefix")
    p_px.add_argument("--sources", default="configs/sources.toml")
    p_px.add_argument("--config", default="configs/h200.toml")
    p_px.add_argument("--cache-dir", default="cache")
    p_px.add_argument("--out-dir", default="results/h200")
    p_px.add_argument("--lengths", nargs="*", type=int, default=None)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--sources", default="configs/sources.toml")
    p_tr.add_argument("--config", default="configs/h200.toml")
    p_tr.add_argument("--cache-dir", default="cache")
    p_tr.add_argument("--out-dir", default="results/h200")
    p_tr.add_argument("--lengths", nargs="*", type=int, default=None)
    p_tr.add_argument("--warmup", type=int, default=None)
    p_tr.add_argument("--steps", type=int, default=None)

    p_fo = sub.add_parser("forensics")
    p_fo.add_argument("--out-dir", default="results/h200")

    args = ap.parse_args()
    dispatch = {
        "preflight": cmd_preflight,
        "fetch": cmd_fetch,
        "prepare-text": cmd_prepare_text,
        "synthetic": cmd_synthetic,
        "prefix": cmd_prefix,
        "train": cmd_train,
        "forensics": cmd_forensics,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
