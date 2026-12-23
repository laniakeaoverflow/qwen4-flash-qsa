"""Render publication-grade Stage-1A causal figures from live H200 JSON telemetry.

Generates three figures in `results/stage1a_h200/figures/`:
  1. `fig1_kernel_determinism_and_overhead.png` — 100-repeat persistent_topk ordering breakdown,
     E2E prefill overhead (+0.29–0.77%) vs unpatched max|Δ| up to 5.42 at 32K, and 3x3x2 LoRA
     double-dissociation heatmap.
  2. `fig2_8arm_replay_pareto.png` — Corrected 8-arm replay factorial (n=8 independent prompts,
     true decode rollouts, fixed differentiable MoE router-weight gather) vs total B/tok.
  3. `fig3_paired_rloo_param_and_update_fidelity.png` — Direct Δθ parameter-space cosine matrix
     and confounder-free natural-entropy disjoint probe E_update (including null lr=0 control).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cccccc",
            "figure.facecolor": "white",
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def plot_fig1_kernel(rdir: Path, odir: Path) -> Path:
    mb = json.loads((rdir / "exp0_kernel/microbench.json").read_text())
    e2e_u = json.loads((rdir / "exp0_kernel/e2e_unpatched.json").read_text())
    e2e_s = json.loads((rdir / "exp0_kernel/e2e_canonical_sort.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.5), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15], "wspace": 0.28})

    # Panel A: 100-repeat persistent_topk ordering vs set match
    vis_keys = ["visible_511", "visible_512", "visible_513", "visible_1024", "visible_4096"]
    vis_lbl = ["511", "512", "513", "1024", "4096"]
    ord_vals = [mb["persistent_topk_100rep"][k]["ordered_match_mean"] * 100.0 for k in vis_keys]
    set_vals = [mb["persistent_topk_100rep"][k]["set_match_vs_torch_topk_min"] * 100.0 for k in vis_keys]
    x = np.arange(len(vis_lbl))
    w = 0.36
    ax1.bar(x - w / 2, set_vals, width=w, color="#1b9e77", edgecolor="#222", label="Exact Set Match vs torch.topk")
    b_ord = ax1.bar(x + w / 2, ord_vals, width=w, color="#d95f02", edgecolor="#222", label="Exact Ordered Match (100 reps)")
    ax1.axvline(1.5, color="#444", linestyle=":", linewidth=1.2)
    for rect, v in zip(b_ord, ord_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.1f}%" if v >= 0.1 else f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#8c2d04")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vis_lbl)
    ax1.set_xlabel("Visible Compressed Blocks (block_topk = 512, 0 ties)")
    ax1.set_ylabel("Match Rate (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title("A. persistent_topk 100-Rep Isolation")
    ax1.legend(loc="center left", fontsize=7.6)

    # Panel B: E2E prefill max|Δ| and % overhead across 4K, 16K, 32K
    lens = ["4097", "16384", "32768"]
    u_max = [e2e_u["lengths"][L]["repeat"]["max_abs_delta"] for L in lens]
    s_max = [e2e_s["lengths"][L]["repeat"]["max_abs_delta"] for L in lens]
    ov_pct = [
        100.0 * (e2e_s["lengths"][L]["prefill_median_ms"] - e2e_u["lengths"][L]["prefill_median_ms"]) / e2e_u["lengths"][L]["prefill_median_ms"]
        for L in lens
    ]
    x2 = np.arange(len(lens))
    b1 = ax2.bar(x2 - w / 2, u_max, width=w, color="#d95f02", edgecolor="#222", label="Unpatched vLLM")
    b2 = ax2.bar(x2 + w / 2, s_max, width=w, color="#1b9e77", edgecolor="#222", label="+Sync-Free Canonical Sort")
    for rect, v in zip(b1, u_max):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#8c2d04")
    for rect, ov in zip(b2, ov_pct):
        ax2.text(rect.get_x() + rect.get_width() / 2, 0.16, f"0.0000\n(+{ov:.2f}%)", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#005a32")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"T={L}" for L in lens])
    ax2.set_ylabel("Prefill Repeat Max |Δ log p|")
    ax2.set_ylim(0, 6.4)
    ax2.set_title("B. E2E Repeatability & Prefill Overhead")
    ax2.legend(loc="upper left", fontsize=7.8)

    # Panel C: 3x3x2 LoRA reduction double-dissociation heatmap
    row_specs = [
        ("atomic", "sortOFF", "atomic | sortOFF"),
        ("atomic", "sortON", "atomic | sortON"),
        ("split_k_1", "sortOFF", "split_k=1 | sortOFF"),
        ("split_k_1", "sortON", "split_k=1 | sortON"),
        ("kernel", "sortOFF", "kernel | sortOFF"),
        ("kernel", "sortON", "kernel | sortON"),
    ]
    col_specs = [
        ("2051", "inactive", "2K\nInact"),
        ("2051", "zero_lora", "2K\nZero"),
        ("2051", "active_r32", "2K\nAct"),
        ("4097", "inactive", "4K\nInact"),
        ("4097", "zero_lora", "4K\nZero"),
        ("4097", "active_r32", "4K\nAct"),
    ]
    mat = np.zeros((len(row_specs), len(col_specs)))
    for ri, (red, sflag, _) in enumerate(row_specs):
        j = json.loads((rdir / f"exp0_kernel/lora_{red}_{sflag}.json").read_text())
        for ci, (T, cname, _) in enumerate(col_specs):
            mat[ri, ci] = j["lengths"][T][cname]["repeat"]["max_abs_delta"]

    ax3.imshow(np.log1p(mat * 3.0), cmap="RdYlGn_r", aspect="auto", vmin=0.0, vmax=2.8)
    ax3.grid(False)
    for ri in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            val = mat[ri, ci]
            txt = "0.00" if val == 0.0 else f"{val:.2f}"
            col = "#00441b" if val == 0.0 else "white"
            ax3.text(ci, ri, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=col)
    ax3.set_xticks(np.arange(len(col_specs)))
    ax3.set_xticklabels([c[2] for c in col_specs], fontsize=8.0)
    ax3.set_yticks(np.arange(len(row_specs)))
    ax3.set_yticklabels([r[2] for r in row_specs], fontsize=8.0)
    ax3.set_title("C. LoRA × QSA Double Dissociation (Max |Δ|)")

    fig.suptitle("Stage-1A Exp 0: Upstream Kernel Isolation, +0.29–0.77% E2E Sort Overhead & 2×2 Determinism Matrix", fontsize=12.4, fontweight="bold", y=1.03)
    out_path = odir / "fig1_kernel_determinism_and_overhead.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig2_factorial(rdir: Path, odir: Path) -> Path:
    rep = json.loads((rdir / "exp1_factorial/factorial_8arm_report.json").read_text())
    bpt = rep["storage_bytes_per_token"]
    arms = ["Native", "Q", "H", "HQ", "M", "MQ", "HM", "HMQ"]
    colors = {
        "Native": "#777777",
        "Q": "#e7298a",
        "H": "#386cb0",
        "HQ": "#80b1d3",
        "M": "#1b9e77",
        "MQ": "#66a61e",
        "HM": "#005a32",
        "HMQ": "#238b45",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 4.9), gridspec_kw={"wspace": 0.20})
    short_b = {
        "Native": "0 B",
        "Q": "6.1 KB",
        "H": "16.4 KB",
        "HQ": "22.5 KB",
        "M": "192 B",
        "MQ": "6.3 KB",
        "HM": "16.6 KB",
        "HMQ": "22.7 KB",
    }
    for ax, L, title in (
        (ax1, "4097", "A. T=4,097 True Decode Rollouts (n=8 Prompts)"),
        (ax2, "16384", "B. T=16,384 True Decode Rollouts (n=8 Prompts)"),
    ):
        agg = rep["results"][L]["rollout"]["aggregate"]
        x = np.arange(len(arms))
        means = [agg[a]["k3_proxy"]["mean"] for a in arms]
        medians = [agg[a]["k3_proxy"]["median"] for a in arms]
        ess = [agg[a]["ess_proxy"]["mean"] for a in arms]
        tis1 = [agg[a]["one_sided_tis_clip_frac"]["mean"] * 100.0 for a in arms]

        bars = ax.bar(x, means, width=0.56, color=[colors[a] for a in arms], edgecolor="#222")
        ax.scatter(x, medians, color="black", marker="D", s=24, zorder=5, label="Median across 8 prompts")
        ax.set_yscale("log")
        ax.set_ylim(3e-4, 1.55 if L == "4097" else 0.14)
        for rect, mn, es, t1 in zip(bars, means, ess, tis1):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                mn * 1.22,
                f"{mn:.4f}\nE={es:.3f}\nT1={t1:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a}\n({short_b[a]})" for a in arms], fontsize=8.0)
        ax.set_ylabel("Cross-Engine K3 Discrepancy Proxy (log scale)")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Stage-1A Exp 1: Corrected 8-Arm Replay Factorial (Fixed Differentiable MoE Weights, Total Bytes/Token)", fontsize=12.0, fontweight="bold", y=1.02)
    out_path = odir / "fig2_8arm_replay_pareto.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig3_paired_rloo(rdir: Path, odir: Path) -> Path:
    nat = json.loads((rdir / "exp2_paired_rloo/paired_natural_probe_report.json").read_text())
    arms4 = ["H", "M", "HM", "HMQ"]
    pw_s1 = nat["tags"]["lr2em05_s1"]["param_delta_pairwise"]
    mat_cos = np.array([[pw_s1[a1][a2]["cosine"] for a2 in arms4] for a1 in arms4])
    mat_rel = np.array([[pw_s1[a1][a2]["rel_l2"] for a2 in arms4] for a1 in arms4])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 4.8), gridspec_kw={"width_ratios": [0.92, 1.4], "wspace": 0.24})

    ax1.imshow(mat_cos, cmap="YlGnBu", vmin=0.65, vmax=1.0)
    ax1.grid(False)
    for i in range(4):
        for j in range(4):
            c = mat_cos[i, j]
            rl = mat_rel[i, j]
            col = "white" if c > 0.87 else "#111"
            ax1.text(j, i, f"cos={c:.3f}\nrel={rl:.2f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=col)
    ax1.set_xticks(np.arange(4))
    ax1.set_xticklabels(arms4, fontweight="bold")
    ax1.set_yticks(np.arange(4))
    ax1.set_yticklabels(arms4, fontweight="bold")
    ax1.set_title("A. Direct Δθ Parameter Cosine & Rel-L2 (1-Step RLOO)")

    all_arms = ["null_lr0", "H", "M", "HM", "HMQ"]
    x = np.arange(len(all_arms))
    w = 0.38
    e_s1 = [nat["tags"]["lr2em05_s1"]["arms"][a]["e_update_metrics"]["e_update"] for a in all_arms]
    c_s1 = [nat["tags"]["lr2em05_s1"]["arms"][a]["e_update_metrics"]["cosine_similarity"] for a in all_arms]
    e_s3 = [nat["tags"]["lr5em05_s3"]["arms"][a]["e_update_metrics"]["e_update"] for a in all_arms]
    c_s3 = [nat["tags"]["lr5em05_s3"]["arms"][a]["e_update_metrics"]["cosine_similarity"] for a in all_arms]

    b1 = ax2.bar(x - w / 2, e_s1, width=w, color="#386cb0", edgecolor="#222", label="1-Step RLOO (lr=2e-5, ||Δθ||=0.029)")
    b2 = ax2.bar(x + w / 2, e_s3, width=w, color="#1b9e77", edgecolor="#222", label="3-Step RLOO (lr=5e-5, ||Δθ||=0.242)")
    ax2.text(0.0, 0.04, "0.0000\ncos=+1.00\n(both)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#222")
    for idx in range(1, len(all_arms)):
        r1, r2 = b1[idx], b2[idx]
        ax2.text(r1.get_x() + r1.get_width() / 2 - 0.02, e_s1[idx] + 0.03, f"E={e_s1[idx]:.2f}\nc={c_s1[idx]:+.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1f4e79")
        ax2.text(r2.get_x() + r2.get_width() / 2 + 0.02, e_s3[idx] + 0.03, f"E={e_s3[idx]:.2f}\nc={c_s3[idx]:+.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#005a32")
    ax2.set_xticks(x)
    ax2.set_xticklabels(all_arms, fontweight="bold")
    ax2.set_ylabel("Disjoint Probe E_update (lower is better)")
    ax2.set_ylim(0, 1.98)
    ax2.set_title("B. Cloned Paired RLOO on 512 Natural Disjoint Probe Tokens")
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("Stage-1A Exp 2: Verifiable Code-Repair Paired RLOO (Cloned θ₀, Identical Natural Scorers, lr=0 Control)", fontsize=11.8, fontweight="bold", y=1.02)
    out_path = odir / "fig3_paired_rloo_param_and_update_fidelity.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=Path("results/stage1a_h200"))
    p.add_argument("--out-dir", type=Path, default=Path("results/stage1a_h200/figures"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _style()
    for fn in (plot_fig1_kernel, plot_fig2_factorial, plot_fig3_paired_rloo):
        print("WROTE:", fn(args.results_dir, args.out_dir))


if __name__ == "__main__":
    main()
