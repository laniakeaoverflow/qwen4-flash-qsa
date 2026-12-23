"""Generate Markdown summary tables and publication-quality SVG figures from results/h200/metrics.jsonl."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DIRECT_COLOR = "#0B6E4F"
ACCENT_COLOR = "#D95D39"
NEUTRAL_GRAY = "#6C757D"
LIGHT_GRAY = "#ADB5BD"


def _load_records(metrics_path: Path) -> list[dict[str, Any]]:
    if not metrics_path.is_file():
        return []
    return [json.loads(ln) for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def generate_figures(records: list[dict[str, Any]], fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    # Figure 1: Extreme-context scaling (tok/s and Peak GPU GiB vs sequence length)
    trains = sorted([r for r in records if r.get("kind") == "train_benchmark"], key=lambda r: r["T"])
    if trains:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True)
        xs = [r["T"] / 1000.0 for r in trains]
        tok_s = [r["context_tok_s"] for r in trains]
        vram = [r["peak_vram_alloc_gib"] for r in trains]

        ax1.plot(xs, tok_s, marker="o", color=DIRECT_COLOR, linewidth=2.2, label="Cached-prefix 24L FP32-LoRA")
        for x, y, r in zip(xs, tok_s, trains):
            ax1.annotate(f"{y:,.0f}\n(n={r['measured_steps']})", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
        ax1.set_ylabel("Context tokens / s")
        ax1.set_title("Single-H200 Extreme-Context Scaling (Qwen4-35B-A3B, Upper 24 Layers)")
        ax1.legend(loc="lower left", frameon=False)

        ax2.bar(xs, vram, width=max(18.0, (max(xs) - min(xs)) * 0.06), color=DIRECT_COLOR, alpha=0.85, label="Peak allocated VRAM")
        ax2.axhline(139.8, color=ACCENT_COLOR, linestyle="--", linewidth=1.2, label="H200 NVL usable HBM3e (~139.8 GiB)")
        for x, y in zip(xs, vram):
            ax2.annotate(f"{y:.1f} GiB", (x, y), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8.5)
        ax2.set_xlabel("Sequence length T (thousands of tokens)")
        ax2.set_ylabel("Peak GPU VRAM (GiB)")
        ax2.set_ylim(0, 155)
        ax2.legend(loc="upper left", frameon=False)

        fig.tight_layout()
        p1 = fig_dir / "fig1_extreme_context_scaling.svg"
        fig.savefig(p1, format="svg")
        plt.close(fig)
        written.append(str(p1))

    # Figure 2: Sparse-route expansion (ECDF + latency vs controlled rho_64)
    sweeps = [r for r in records if r.get("kind") == "rho_sweep" and "total" in r]
    pub_rho = [r for r in records if r.get("kind") == "public_route_rho"]
    if sweeps:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.0))
        if pub_rho and pub_rho[0].get("ecdf_quantiles"):
            qs = sorted((int(k), float(v)) for k, v in pub_rho[0]["ecdf_quantiles"].items())
            ax1.plot([v for _, v in qs], [k / 100.0 for k, _ in qs], marker="o", color=DIRECT_COLOR, linewidth=2.0)
            ax1.set_title(f"Public-Weight L19 Route Expansion (T={pub_rho[0]['T']:,})")
        else:
            ax1.text(0.5, 0.5, "Public route ECDF\n(populated on H200 run)", ha="center", va="center", transform=ax1.transAxes)
            ax1.set_title("Public-Weight Route Expansion ECDF")
        ax1.set_xlabel(r"64-query union expansion $\rho_{64}$")
        ax1.set_ylabel("Empirical CDF")

        for op, color, label in [
            ("direct_qsa_relaxed", DIRECT_COLOR, "Direct-Gather Triton QSA (relaxed)"),
            ("union_sdpa_efficient", NEUTRAL_GRAY, "Union-SDPA (EFFICIENT_ATTENTION)"),
            ("union_sdpa_cudnn", ACCENT_COLOR, "Union-SDPA (CUDNN_ATTENTION)"),
        ]:
            pts = sorted([r for r in sweeps if r["op"] == op], key=lambda r: r["target_rho"])
            if pts:
                ax2.plot(
                    [p["target_rho"] for p in pts],
                    [p["total"]["median_ms"] for p in pts],
                    marker="o",
                    color=color,
                    linewidth=2.0,
                    label=label,
                )
        ax2.set_xlabel(r"Controlled 64-query union expansion $\rho_{64}$")
        ax2.set_ylabel("Fwd + Bwd latency (ms, log scale)")
        ax2.set_yscale("log")
        ax2.set_title("Operator Latency vs Tile-Level Union Expansion")
        ax2.legend(frameon=False, fontsize=8.5)

        fig.tight_layout()
        p2 = fig_dir / "fig2_sparse_route_expansion.svg"
        fig.savefig(p2, format="svg")
        plt.close(fig)
        written.append(str(p2))

    # Figure 3: Backward bottlenecks (IndexBackward0 contention + acq_rel vs relaxed + MoE determinism)
    idx_f = [r for r in records if r.get("kind") == "forensic_index_backward"]
    sem_f = [r for r in records if r.get("kind") == "atomic_ordering_spread"]
    moe_f = [r for r in records if r.get("kind") == "forensic_moe_determinism"]
    if idx_f or sem_f or moe_f:
        fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6))
        if idx_f:
            st = idx_f[0]["strategies"]
            names = list(st.keys())
            vals = [st[n]["bwd_median_ms"] for n in names]
            colors = [NEUTRAL_GRAY, ACCENT_COLOR, DIRECT_COLOR][: len(names)]
            axes[0].bar(names, vals, color=colors)
            axes[0].set_title("IndexBackward0 Contention")
            axes[0].set_ylabel("Backward latency (ms)")
            axes[0].tick_params(axis="x", rotation=15)
        if sem_f:
            names = [r["atomic_sem"] for r in sem_f]
            vals = [r["bwd_median_ms"] for r in sem_f]
            axes[1].bar(names, vals, color=[NEUTRAL_GRAY, DIRECT_COLOR][: len(names)])
            axes[1].set_title("QSA Atomic Ordering (T=4,097)")
            axes[1].set_ylabel("Backward latency (ms)")
        if moe_f:
            modes = moe_f[0]["modes"]
            names = list(modes.keys())
            vals = [modes[m]["fwd_max_diff_element_pct"] for m in names]
            axes[2].bar(names, vals, color=[ACCENT_COLOR, NEUTRAL_GRAY, DIRECT_COLOR][: len(names)])
            axes[2].set_title("MoE Combine Drift (20 repeats)")
            axes[2].set_ylabel("Run-to-run differing elements (%)")
            axes[2].tick_params(axis="x", rotation=15)
        fig.tight_layout()
        p3 = fig_dir / "fig3_backward_bottlenecks.svg"
        fig.savefig(p3, format="svg")
        plt.close(fig)
        written.append(str(p3))

    # Figure 4: Memory & time accounting (prefix build vs steady-state update + transfer times)
    prefixes = {r["T"]: r for r in records if r.get("kind") == "prefix_build"}
    if trains:
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        labels = [f"{r['T'] // 1000}K" for r in trains]
        x = np.arange(len(trains))
        w = 0.36
        pref_s = [prefixes.get(r["T"], {}).get("prefix_wall_s", 0.0) for r in trains]
        step_s = [r["median_update_s"] for r in trains]
        xfer_s = [r["transfers"]["d2h_wait_s"] + r["transfers"]["h2d_copy_s"] for r in trains]

        ax.bar(x - w / 2, pref_s, width=w, color=LIGHT_GRAY, label="Cold L0-L15 prefix build (once)")
        ax.bar(x + w / 2, step_s, width=w, color=DIRECT_COLOR, label="Steady-state 24L update")
        ax.bar(x + w / 2, xfer_s, width=w, color=ACCENT_COLOR, alpha=0.85, label="Measured D2H wait + H2D copy")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Wall-clock time (seconds)")
        ax.set_title("Cold Prefix Cost vs Steady-State 24L Update & Exposed Transfers")
        ax.legend(frameon=False, fontsize=8.5)

        fig.tight_layout()
        p4 = fig_dir / "fig4_memory_and_time_accounting.svg"
        fig.savefig(p4, format="svg")
        plt.close(fig)
        written.append(str(p4))

    return written


def build_markdown_summary(records: list[dict[str, Any]], manifest: dict[str, Any] | None) -> str:
    lines: list[str] = ["# Verified Public Benchmark Summary", ""]
    if manifest:
        gpu = manifest.get("gpu", {})
        lines.append(
            f"- **Host**: `{gpu.get('name', 'unknown')}` ({gpu.get('vram_gib', '?')} GiB VRAM), "
            f"Host RAM `{manifest.get('host_ram_gib', '?')} GiB`, CUDA `{gpu.get('cuda_version', '?')}`"
        )
        lines.append(
            f"- **Commit**: `{manifest.get('git', {}).get('commit', 'unknown')}` "
            f"(dirty={manifest.get('git', {}).get('dirty')}) | PyTorch `{manifest.get('packages', {}).get('torch')}` "
            f"| Triton `{manifest.get('packages', {}).get('triton')}` | FLA `{manifest.get('packages', {}).get('fla')}`"
        )
        lines.append("")

    prefixes = {r["T"]: r for r in records if r.get("kind") == "prefix_build"}
    setup = next((r for r in records if r.get("kind") == "engine_setup"), {})
    trains = sorted([r for r in records if r.get("kind") == "train_benchmark"], key=lambda r: r["T"])
    if trains:
        lines.extend(
            [
                "## Single-H200 Public Training Benchmark (WikiText-103, Upper 24 Layers L16-L39)",
                "",
                "| Context tokens | Supervised targets | Prefix build | Median update | Context tok/s | Peak GPU GiB | Prefetch | D2H wait / H2D copy | Label |",
                "|---:|---:|---:|---:|---:|---:|:---:|---:|---|",
            ]
        )
        for r in trains:
            pf = prefixes.get(r["T"], {}).get("prefix_wall_s", None)
            pf_s = f"{pf:.1f} s" if isinstance(pf, (int, float)) else "—"
            xf = r.get("transfers", {})
            xf_s = f"{xf.get('d2h_wait_s', 0):.2f}s / {xf.get('h2d_copy_s', 0):.2f}s"
            lines.append(
                f"| {r['T']:,} | {r['n_sup']:,} | {pf_s} | {r['median_update_s']:.2f} s | "
                f"{r['context_tok_s']:,.1f} | {r['peak_vram_alloc_gib']:.2f} | "
                f"{'on' if r['prefetch_enabled'] else 'off'} | {xf_s} | `{r['label']}` |"
            )
        if setup:
            lines.append("")
            lines.append(
                f"*One-time setup*: L16-L39 load `{setup.get('load_s', '?')} s`, "
                f"pinned pool ({setup.get('pinned_pool_gib', '?')} GiB) init `{setup.get('pinned_pool_init_s', '?')} s`."
            )
        lines.append("")

    moes = [r for r in records if r.get("kind") == "forensic_moe_determinism"]
    if moes:
        lines.extend(
            [
                "## MoE Expert Combine Repeatability (20 Repeats)",
                "",
                "| Combine mode | Fwd median (ms) | Fwd differing elems (%) | Fwd max abs drift | Rel L2 vs FP64 | Bwd dH differing elems (%) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for mode, d in moes[0]["modes"].items():
            lines.append(
                f"| `{mode}` | {d['fwd_median_ms']:.3f} | {d['fwd_max_diff_element_pct']:.4f}% | "
                f"{d['fwd_max_abs_run_to_run']:.6f} | {d['fwd_rel_l2_vs_fp64']:.6f} | {d['bwd_dh_max_diff_element_pct']:.4f}% |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Markdown summary and SVG figures from benchmark metrics")
    ap.add_argument("--input", type=Path, required=True, help="Directory containing metrics.jsonl and optional manifest.json")
    ap.add_argument("--output", type=Path, required=True, help="Output summary Markdown path")
    ap.add_argument("--fig-dir", type=Path, default=Path("docs/figures"))
    args = ap.parse_args()

    records = _load_records(args.input / "metrics.jsonl")
    manifest_p = args.input / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else None

    figs = generate_figures(records, args.fig_dir)
    md = build_markdown_summary(records, manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")
    print(f"Wrote {args.output} and {len(figs)} SVG figure(s): {figs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
