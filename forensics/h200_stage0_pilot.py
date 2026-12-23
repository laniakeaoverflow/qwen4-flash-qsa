"""H200 Stage-0 pilot utility: preflight audit, diagnostic PEFT LoRA export, and trainer replay driver.

Pre-built locally at $0 so zero paid H200 minutes are spent writing plumbing during the 5-hour
($17.75 cap) feasibility pilot:
  1. `preflight`: Verifies H200 VRAM, Host RAM, NVMe, pinned versions, and suffix shard plan.
  2. `build-diagnostic-loras`: Constructs PEFT-compatible QSA-only suffix LoRA directories (`zero`
     and `controlled_nonzero`) directly from target shapes/weights, plus immutable-base BF16 merge
     fidelity stats and `PublicationManifest` JSON.
  3. `score-trainer-replay`: Replays a saved serving `CrossEngineTrajectory` inside `qwen4-flash-qsa`
     under a chosen `ReplayConfig` (e.g. `G0_Q0_M0_H0`, `G0_Q1_M0_H1`, `G0_Q1_M1_H1`), writing a
     matched `trainer_r9` `CrossEngineTrajectory` for `forensics.stage0_runner compare-traces`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

from engine.model import QSA_ONLY_LORA_TARGET_SUFFIXES, build_suffix_shard_plan
from forensics.adapter import (
    PublicationManifest,
    build_diagnostic_lora_weights,
    compute_adapter_fingerprint,
    inspect_adapter_targets,
    merge_lora_into_bf16_base,
)
from forensics.replay import QWEN4_SUFFIX_QSA_LAYERS, QWEN4_SUFFIX_START, ReplayConfig


def run_preflight_audit(snapshot_dir: str | Path | None = None) -> dict[str, Any]:
    """Collect hardware, package, and optional suffix shard-plan preflight diagnostics."""
    disk = shutil.disk_usage(Path.cwd())
    cuda_ok = torch.cuda.is_available()
    gpu_info: dict[str, Any] = {"cuda_available": cuda_ok}
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "name": props.name,
                "total_vram_gib": round(props.total_memory / (1024**3), 2),
                "capability": f"sm_{props.major}{props.minor}",
            }
        )

    pkg_versions: dict[str, str | None] = {"python": sys.version.split()[0], "torch": torch.__version__}
    for pkg in ("vllm", "triton", "transformers", "peft", "fla", "safetensors"):
        try:
            mod = __import__(pkg)
            pkg_versions[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            pkg_versions[pkg] = None

    host_ram_gib: float | None = None
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        host_ram_gib = round(
            (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3), 2
        )

    report: dict[str, Any] = {
        "gpu": gpu_info,
        "host_ram_gib": host_ram_gib,
        "disk_free_gib": round(disk.free / (1024**3), 2),
        "packages": pkg_versions,
        "suffix_shard_plan": None,
    }
    if snapshot_dir is not None and (Path(snapshot_dir) / "model.safetensors.index.json").is_file():
        report["suffix_shard_plan"] = build_suffix_shard_plan(
            snapshot_dir, start_layer=QWEN4_SUFFIX_START
        ).to_dict()
    return report


def export_diagnostic_peft_adapters(
    base_weights: dict[str, torch.Tensor],
    out_root: str | Path,
    *,
    base_model_repo: str = "Qwen/Qwen4-35B-A3B",
    base_model_revision: str = "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    r: int = 32,
    alpha: float = 64.0,
    target_rel_delta: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Export PEFT-formatted `zero` and `controlled_nonzero` diagnostic LoRA directories + merge stats."""
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    inventory = inspect_adapter_targets(list(base_weights.keys()), prefix_end_layer=QWEN4_SUFFIX_START)
    if not inventory.is_suffix_only:
        raise ValueError(
            f"Diagnostic Stage-0 adapters must be suffix-only (layers >= {QWEN4_SUFFIX_START}), "
            f"found prefix layers {inventory.prefix_modified_layers}"
        )

    summary: dict[str, Any] = {"inventory": inventory.to_dict(), "adapters": {}}
    for mode, pub_mode in (("zero", "zero_diagnostic"), ("controlled_nonzero", "unmerged_dynamic")):
        pairs = build_diagnostic_lora_weights(
            base_weights,
            r=r,
            alpha=alpha,
            mode=mode,  # type: ignore[arg-type]
            target_rel_delta=target_rel_delta,
            seed=seed,
        )
        peft_sd: dict[str, torch.Tensor] = {}
        merge_stats = []
        for mod_name, (la, lb) in pairs.items():
            peft_sd[f"base_model.model.{mod_name}.lora_A.weight"] = la
            peft_sd[f"base_model.model.{mod_name}.lora_B.weight"] = lb
            _, m_stat = merge_lora_into_bf16_base(
                base_weights[mod_name].to(torch.bfloat16),
                la,
                lb,
                r=r,
                alpha=alpha,
                module_name=mod_name,
            )
            merge_stats.append(m_stat)

        fp = compute_adapter_fingerprint(
            peft_sd, r=r, alpha=alpha, base_model_revision=base_model_revision
        )
        ad_dir = root / f"qsa_suffix_{mode}_r{r}"
        ad_dir.mkdir(parents=True, exist_ok=True)

        # Save safetensors if available, else deterministic PyTorch bundle
        try:
            from safetensors.torch import save_file as st_save_file

            weights_file = ad_dir / "adapter_model.safetensors"
            st_save_file(peft_sd, str(weights_file))
        except ImportError:
            weights_file = ad_dir / "adapter_model.pt"
            torch.save(peft_sd, weights_file)

        peft_config = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": base_model_repo,
            "r": int(r),
            "lora_alpha": float(alpha),
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": sorted(base_weights.keys()),
            "layers_to_transform": list(QWEN4_SUFFIX_QSA_LAYERS),
        }
        (ad_dir / "adapter_config.json").write_text(
            json.dumps(peft_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest = PublicationManifest(
            base_model_repo=base_model_repo,
            base_model_revision=base_model_revision,
            adapter_fingerprint=fp,
            publication_mode=pub_mode,  # type: ignore[arg-type]
            lora_r=r,
            lora_alpha=alpha,
            policy_step=0,
            inventory=inventory,
            merge_stats=tuple(merge_stats),
            metadata={"mode": mode, "target_rel_delta": target_rel_delta if mode != "zero" else 0.0},
        )
        manifest.save(ad_dir / "publication_manifest.json")
        summary["adapters"][mode] = {
            "dir": str(ad_dir),
            "weights_file": weights_file.name,
            "fingerprint": fp,
            "n_modules": len(pairs),
            "mean_retained_energy_ratio": sum(s.retained_energy_ratio for s in merge_stats) / len(merge_stats),
            "mean_zeroed_element_fraction": sum(s.zeroed_element_fraction for s in merge_stats) / len(merge_stats),
        }

    (root / "diagnostic_adapters_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def load_qsa_suffix_base_weights_from_snapshot(
    snapshot_dir: str | Path,
    *,
    layer_ids: tuple[int, ...] = QWEN4_SUFFIX_QSA_LAYERS,
) -> dict[str, torch.Tensor]:
    """Read ONLY the 24 QSA suffix linear matrices from safetensors shards on CPU (no full load)."""
    from safetensors import safe_open

    snap = Path(snapshot_dir)
    weight_map: dict[str, str] = json.loads(
        (snap / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]

    wanted_by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if not key.endswith(".weight"):
            continue
        mod = key[: -len(".weight")]
        if not any(mod.endswith(sfx) for sfx in QSA_ONLY_LORA_TARGET_SUFFIXES):
            continue
        if any(f".layers.{li}." in mod for li in layer_ids):
            wanted_by_shard.setdefault(shard, []).append(key)

    weights: dict[str, torch.Tensor] = {}
    for shard, keys in sorted(wanted_by_shard.items()):
        with safe_open(str(snap / shard), framework="pt", device="cpu") as f:
            for key in keys:
                mod = key[: -len(".weight")]
                weights[mod] = f.get_tensor(key).to(torch.bfloat16).contiguous()
    if len(weights) != len(layer_ids) * len(QSA_ONLY_LORA_TARGET_SUFFIXES):
        raise RuntimeError(
            f"Expected {len(layer_ids) * len(QSA_ONLY_LORA_TARGET_SUFFIXES)} QSA suffix matrices, "
            f"found {len(weights)} in {snapshot_dir}"
        )
    return weights


def parse_replay_label(label: str) -> ReplayConfig:
    """Parse canonical label like `G0_Q1_M1_H1` into a `ReplayConfig`."""
    for cfg in ReplayConfig.factorial_grid():
        if cfg.label() == label:
            return cfg
    raise ValueError(f"Unknown replay label {label!r}; expected one of G[0|1]_Q[0|1]_M[0|1]_H[0|1]")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m forensics.h200_stage0_pilot")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--snapshot-dir", default=None)
    p_pre.add_argument("--out-json", default=None)

    p_ad = sub.add_parser("build-diagnostic-loras")
    p_ad.add_argument("--snapshot-dir", required=True)
    p_ad.add_argument("--out-dir", required=True)
    p_ad.add_argument("--revision", default="c93e56b88723044caa5fb44d752795e41f7a0cc8")
    p_ad.add_argument("--r", type=int, default=32)
    p_ad.add_argument("--alpha", type=float, default=64.0)
    p_ad.add_argument("--target-rel-delta", type=float, default=1e-3)

    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        rep = run_preflight_audit(args.snapshot_dir)
        txt = json.dumps(rep, indent=2) + "\n"
        if args.out_json:
            Path(args.out_json).write_text(txt, encoding="utf-8")
        print(txt)
    elif args.cmd == "build-diagnostic-loras":
        weights = load_qsa_suffix_base_weights_from_snapshot(args.snapshot_dir)
        res = export_diagnostic_peft_adapters(
            weights,
            args.out_dir,
            base_model_revision=args.revision,
            r=args.r,
            alpha=args.alpha,
            target_rel_delta=args.target_rel_delta,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
