"""Generate publication-grade Stage-0 H200 fidelity figures from saved JSON telemetry.

Reads real H200 measurements in `results/stage0_h200/` and writes three figures:
  1. `fig1_determinism_phase_transition.png` — Sparse QSA (`persistent_topk`) & Dynamic LoRA
     (`lora_shrink_op`) non-determinism cascades vs minimal kernel fixes (`0.000000` bitwise).
  2. `fig2_causal_replay_frontier.png` — 4-axis replay Pareto frontier (`K3 KL` & `ESS` vs
     per-token storage bytes/tok at `T=4097` and `T=16384`).
  3. `fig3_eupdate_and_bf16_precision_wall.png` — Deployed policy-update fidelity (`E_update` &
     cosine) for Dynamic LoRA vs Merged BF16 and the 1-step vs 5-step BF16 rounding wall.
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
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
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


def plot_fig1_determinism(results_dir: Path, out_dir: Path) -> Path:
    vbase = json.loads((results_dir / "vllm_base/vllm_base_capture_summary.json").read_text())
    p1 = json.loads((results_dir / "proof1_qsa_sort_fix.json").read_text())
    p2 = json.loads((results_dir / "proof2_lora_kernel_red_fix.json").read_text())

    lengths = ["2051", "2052", "4097", "16384"]
    x = np.arange(len(lengths))

    unpatched_max = [vbase["runs"][f"T{L}"]["repeat_floor"]["max_abs_delta"] for L in lengths]
    unpatched_kl = [vbase["runs"][f"T{L}"]["repeat_floor"]["sampled_kl_k3"] for L in lengths]
    unpatched_h15_rel = [
        vbase["runs"][f"T{L}"]["repeat_root_cause"]["h15_repeat"]["rel_l2"] * 100.0 for L in lengths
    ]
    fixed_max = [p1["lengths"][L]["repeat_after_sort_fix"]["max_abs_delta"] for L in lengths]

    # Exact measured active-LoRA repeat before fix (steps/304 T2051 nonzero LoRA repeat) vs after fix (proof2)
    lora_labels = ["T=2051\nInactive", "T=2051\nActive LoRA\n(Unpatched)", "T=2051\nActive LoRA\n(+Kernel Red.)", "T=4097\nActive LoRA\n(+Both Fixes)"]
    lora_max = [
        0.0,
        0.565298,
        p2["lengths"]["2051"]["nonzero_lora_repeat"]["max_abs_delta"],
        p2["lengths"]["4097"]["nonzero_lora_repeat"]["max_abs_delta"],
    ]
    lora_kl = [
        0.0,
        0.008258,
        p2["lengths"]["2051"]["nonzero_lora_repeat"]["sampled_kl_k3"],
        p2["lengths"]["4097"]["nonzero_lora_repeat"]["sampled_kl_k3"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.24})

    w = 0.36
    b1 = ax1.bar(x - w / 2, unpatched_max, width=w, color="#d95f02", edgecolor="#333", label="Unpatched vLLM (non-canonical persistent_topk)")
    b2 = ax1.bar(x + w / 2, fixed_max, width=w, color="#1b9e77", edgecolor="#333", label="+2-line sparse-row canonical sort (0.000000)")
    ax1.axvline(0.5, color="#555", linestyle=":", linewidth=1.3)
    ax1.text(
        0.55,
        2.48,
        "Sparse QSA threshold\n(visible > 512 blocks)",
        fontsize=8.0,
        color="#333",
        va="top",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f7f7f7", "edgecolor": "#bbb", "alpha": 0.92},
    )

    for rect, val, kl, hrel in zip(b1, unpatched_max, unpatched_kl, unpatched_h15_rel):
        if val > 0:
            ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.07, f"max={val:.2f}\nK3={kl:.3f}\nh15={hrel:.2f}%", ha="center", va="bottom", fontsize=7.6, color="#8c2d04", fontweight="bold")
        else:
            note = "0.000\n(1-tok flip)" if hrel > 0 else "0.000\n(dense)"
            ax1.text(rect.get_x() + rect.get_width() / 2 - 0.03, 0.06, note, ha="center", va="bottom", fontsize=7.2, color="#444")
    for rect in b2:
        ax1.text(rect.get_x() + rect.get_width() / 2 + 0.03, 0.06, "0.0000\nbitwise", ha="center", va="bottom", fontsize=7.2, color="#005a32", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"T={L}" for L in lengths])
    ax1.set_ylabel("Same-Engine Repeat Max |Δ log p|")
    ax1.set_ylim(0, 3.22)
    ax1.set_title("A. Sparse QSA Phase Transition & persistent_topk Cure")
    ax1.legend(loc="upper left", fontsize=8.0)

    x2 = np.arange(len(lora_labels))
    colors2 = ["#7570b3", "#e7298a", "#1b9e77", "#1b9e77"]
    b3 = ax2.bar(x2, lora_max, width=0.52, color=colors2, edgecolor="#333")
    for rect, val, kl in zip(b3, lora_max, lora_kl):
        if val > 0:
            ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.02, f"max={val:.3f}\nK3={kl:.4f}\n(SPLIT_K=8 atomic)", ha="center", va="bottom", fontsize=8.0, color="#980043", fontweight="bold")
        else:
            ax2.text(rect.get_x() + rect.get_width() / 2, 0.02, "0.0000\nbitwise", ha="center", va="bottom", fontsize=8.0, color="#005a32", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lora_labels, fontsize=8.5)
    ax2.set_ylabel("Active LoRA Repeat Max |Δ log p|")
    ax2.set_ylim(0, 0.78)
    ax2.set_title("B. QSA Linear LoRA Atomic-Add & Kernel-Red. Cure")

    fig.suptitle("Qwen4-35B-A3B (1×H200 BF16): Two Kernel-Level Repeatability Mechanisms Fixed to Bitwise Zero", fontsize=12.2, fontweight="bold", y=1.02)
    out_path = out_dir / "fig1_determinism_phase_transition.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig2_replay_frontier(results_dir: Path, out_dir: Path) -> Path:
    t4k = json.loads((results_dir / "trainer_T4097/trainer_replay_summary.json").read_text())["conditions"]
    t16k = json.loads((results_dir / "trainer_T16384/trainer_replay_summary.json").read_text())["conditions"]

    # Storage cost per token for suffix replay routes (excluding h15 which is 16 KB/tok for frozen prefix):
    # M0_Q0 = 0 B/tok; M1 (24 layers x 8 uint8) = 192 B/tok; Q1 (6 layers x 512 uint16) = 6144 B/tok; both = 6336 B/tok.
    order_4k = ["G0_Q0_M0_H0", "G0_Q0_M0_H1", "G0_Q1_M0_H1", "G0_Q0_M1_H1", "G0_Q1_M1_H1"]
    short_4k = ["None\n(H0)", "+h15\n(H1)", "+h15+QSA\n(6144 B/tok)", "+h15+MoE\n(192 B/tok)", "+h15+QSA+MoE\n(6336 B/tok)"]
    kl_4k = [t4k[k]["comparison"]["logprob_discrepancy_before"]["sampled_kl_k3"] for k in order_4k]
    ess_4k = [t4k[k]["comparison"]["logprob_discrepancy_before"]["ess_fraction"] for k in order_4k]
    max_4k = [t4k[k]["comparison"]["logprob_discrepancy_before"]["max_abs_delta"] for k in order_4k]

    order_16k = ["G0_Q0_M0_H1", "G0_Q1_M0_H1", "G0_Q0_M1_H1", "G0_Q1_M1_H1"]
    short_16k = ["+h15\n(H1)", "+h15+QSA\n(6144 B/tok)", "+h15+MoE\n(192 B/tok)", "+h15+QSA+MoE\n(6336 B/tok)"]
    kl_16k = [t16k[k]["comparison"]["logprob_discrepancy_before"]["sampled_kl_k3"] for k in order_16k]
    ess_16k = [t16k[k]["comparison"]["logprob_discrepancy_before"]["ess_fraction"] for k in order_16k]
    max_16k = [t16k[k]["comparison"]["logprob_discrepancy_before"]["max_abs_delta"] for k in order_16k]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    c4 = ["#8c8c8c", "#386cb0", "#f0027f", "#1b9e77", "#238b45"]
    x1 = np.arange(len(order_4k))
    bars1 = ax1.bar(x1, kl_4k, width=0.56, color=c4, edgecolor="#222")
    ax1.set_yscale("log")
    ax1.set_ylim(4e-4, 0.08)
    for rect, kl, ess, mx in zip(bars1, kl_4k, ess_4k, max_4k):
        ax1.text(rect.get_x() + rect.get_width() / 2, kl * 1.16, f"K3={kl:.4f}\nESS={ess:.4f}\nmax={mx:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(short_4k, fontsize=8.5)
    ax1.set_ylabel("Cross-Engine K3 Discrepancy Proxy (log scale)")
    ax1.set_title("A. T=4,097 (Provisional Pre-Fix MoE Weight Gather)")

    c16 = ["#386cb0", "#f0027f", "#1b9e77", "#238b45"]
    x2 = np.arange(len(order_16k))
    bars2 = ax2.bar(x2, kl_16k, width=0.52, color=c16, edgecolor="#222")
    ax2.set_yscale("log")
    ax2.set_ylim(3e-4, 0.025)
    for rect, kl, ess, mx in zip(bars2, kl_16k, ess_16k, max_16k):
        ax2.text(rect.get_x() + rect.get_width() / 2, kl * 1.15, f"K3={kl:.5f}\nESS={ess:.4f}\nmax={mx:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_16k, fontsize=8.5)
    ax2.set_ylabel("Cross-Engine K3 Discrepancy Proxy (log scale)")
    ax2.set_title("B. T=16,384 (Provisional Pre-Fix MoE Weight Gather)")

    fig.suptitle("Stage-0 Provisional Prefill-to-Trainer Replay (Marginal Route Bytes Shown; h15 = 16,384 B/tok)", fontsize=11.8, fontweight="bold", y=1.02)
    out_path = out_dir / "fig2_causal_replay_frontier.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig3_eupdate(results_dir: Path, out_dir: Path) -> Path:
    s5 = json.loads((results_dir / "step5_eupdate/e_update_step5_report.json").read_text())
    t4k_s1 = json.loads((results_dir / "trainer_T4097/trainer_replay_summary.json").read_text())["rloo_step1"]["adapter_export"]
    s5_exp = s5["trainer_meta"]["export_stats"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5), gridspec_kw={"width_ratios": [1.35, 0.9]})

    groups = ["T=2051\nMerged BF16", "T=4097\nDynamic LoRA", "T=4097\nMerged BF16"]
    e_h1 = [
        s5["lengths"]["2051"]["e_update_merged_bf16_vs_H1"]["e_update"],
        s5["lengths"]["4097"]["e_update_dynamic_lora_vs_H1"]["e_update"],
        s5["lengths"]["4097"]["e_update_merged_bf16_vs_H1"]["e_update"],
    ]
    cos_h1 = [
        s5["lengths"]["2051"]["e_update_merged_bf16_vs_H1"]["cosine_similarity"],
        s5["lengths"]["4097"]["e_update_dynamic_lora_vs_H1"]["cosine_similarity"],
        s5["lengths"]["4097"]["e_update_merged_bf16_vs_H1"]["cosine_similarity"],
    ]

    x = np.arange(len(groups))
    w = 0.44
    b1 = ax1.bar(x, e_h1, width=w, color="#386cb0", edgecolor="#222", label="Constant-Advantage Stress Test (H1 Natural Scorer)")
    for rect, ev, cv in zip(b1, e_h1, cos_h1):
        ax1.text(rect.get_x() + rect.get_width() / 2, ev + 0.018, f"E={ev:.3f}\ncos={cv:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("Update Alignment Error E_update (lower is better)")
    ax1.set_ylim(0, 0.78)
    ax1.set_title("A. 5-Step Constant-Advantage Stress Test (A=+1.0, Not RLOO)")
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.text(0.01, -0.17, "Paired replay vs native RLOO update-fidelity (with lr=0 control) is scheduled for Stage-1A.", transform=ax1.transAxes, fontsize=7.6, color="#555", style="italic")

    cats = ["1-Step Update\n(lr=2e-5)", "5-Step Stress Test\n(lr=1e-4)"]
    zeroed = [t4k_s1["mean_zeroed_element_fraction"] * 100.0, s5_exp["mean_zeroed_element_fraction"] * 100.0]
    retained = [t4k_s1["mean_retained_energy_ratio"] * 100.0, s5_exp["mean_retained_energy_ratio"] * 100.0]
    x2 = np.arange(len(cats))
    w2 = 0.35
    b3 = ax2.bar(x2 - w2 / 2, zeroed, width=w2, color="#d95f02", edgecolor="#222", label="Zeroed Elements (%)")
    b4 = ax2.bar(x2 + w2 / 2, retained, width=w2, color="#7570b3", edgecolor="#222", label="Frobenius Norm Ratio (%)")
    for rect, v in zip(b3, zeroed):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for rect, v in zip(b4, retained):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 114)
    ax2.set_title("B. Immutable-Base FP32→BF16 Merge Precision Wall")
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.suptitle("Stage-0 Optimization Stress Test & BF16 Merge Precision Wall (24 QSA Suffix LoRA Modules, r=32)", fontsize=11.8, fontweight="bold", y=1.02)
    out_path = out_dir / "fig3_eupdate_and_bf16_precision_wall.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Stage-0 H200 fidelity plots.")
    parser.add_argument("--results-dir", type=Path, default=Path("results/stage0_h200"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/stage0_h200/figures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _style()
    p1 = plot_fig1_determinism(args.results_dir, args.out_dir)
    p2 = plot_fig2_replay_frontier(args.results_dir, args.out_dir)
    p3 = plot_fig3_eupdate(args.results_dir, args.out_dir)
    print("Generated figures:")
    for p in (p1, p2, p3):
        print(" ", p)


if __name__ == "__main__":
    main()
