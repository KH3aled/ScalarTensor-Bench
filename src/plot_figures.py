"""Generate 4 publication-grade 300-DPI Nature/Lancet-style figures for ScalarTensor_Bench.

Reads strictly from `results/metrics.json` and `results/epoch_gradients.csv`:
  1. figures/fig1_gradient_dominance_curves.png
  2. figures/fig2_asymmetry_sweep.png
  3. figures/fig3_model_comparison_ci.png
  4. figures/fig4_equity_subgroup_audit.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"

# Colorblind-safe Nature/Lancet palette (Okabe-Ito inspired)
PALETTE = {
    "ImageOnlyNet": "#64748B",       # Slate gray
    "TwoStageCascade": "#0072B2",    # Deep scientific blue
    "NaiveConcatFusion": "#D55E00",  # Vermilion / warning orange-red
    "AttentionGatedMMO": "#009E73",  # Emerald / clinical teal-green
}
MODEL_LABELS = {
    "ImageOnlyNet": "ImageOnlyNet\n(Unimodal)",
    "TwoStageCascade": "TwoStageCascade\n(Sec. 5.4.3 Control)",
    "NaiveConcatFusion": "NaiveConcatFusion\n(Direct [h_img, h_gen])",
    "AttentionGatedMMO": "AttentionGatedMMO\n(Gate + MMO + Bal.)",
}
SHORT_LABELS = {
    "ImageOnlyNet": "ImageOnlyNet",
    "TwoStageCascade": "TwoStageCascade",
    "NaiveConcatFusion": "NaiveConcatFusion",
    "AttentionGatedMMO": "AttentionGatedMMO",
}


def _configure_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#1E293B",
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.fontsize": 8.5,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def plot_fig1_gradient_dominance(grad_df: pd.DataFrame, out_path: Path) -> None:
    """Fig 1: Epoch-by-epoch L2 Gradient Norm Ratio ||grad_img||_2 / ||grad_gen||_2 across D_img."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), sharey=True)
    d_vals = [64, 512, 2048]
    ratios_label = {64: "0.94:1", 512: "7.53:1", 2048: "30.12:1"}

    for ax, d_img in zip(axes, d_vals):
        sub = grad_df[grad_df["d_img"] == d_img]
        for model_name in ("NaiveConcatFusion", "AttentionGatedMMO"):
            msub = sub[sub["model"] == model_name].dropna(subset=["grad_norm_ratio"])
            grouped = msub.groupby("epoch")["grad_norm_ratio"].agg(["mean", "std"]).reset_index()
            color = PALETTE[model_name]
            ax.plot(
                grouped["epoch"],
                grouped["mean"],
                label=SHORT_LABELS[model_name],
                color=color,
                linewidth=2.2,
            )
            ax.fill_between(
                grouped["epoch"],
                np.maximum(0.05, grouped["mean"] - grouped["std"]),
                grouped["mean"] + grouped["std"],
                color=color,
                alpha=0.18,
            )

        ax.axhline(1.0, color="#334155", linestyle=":", linewidth=1.1, label="Balanced Parity (1.0)")
        ax.set_yscale("log")
        ax.set_title(f"$D_{{\\mathrm{{img}}}} = {d_img}$  (Ratio {ratios_label[d_img]})")
        ax.set_xlabel("Training Epoch")
        ax.grid(True, which="major", alpha=0.8)
        if d_img == 64:
            ax.set_ylabel(r"L2 Gradient Norm Ratio ($\|\nabla_{\mathrm{img}}\|_2 / \|\nabla_{\mathrm{gen}}\|_2$)")
        if d_img == 2048:
            ax.legend(loc="center right")

    fig.suptitle(
        "Figure 1. Scalar-Tensor Gradient Dominance Across Training Epochs (Mean ± SD, 5 Seeds × 5 Patient-Grouped Folds)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_asymmetry_sweep(metrics: dict[str, Any], out_path: Path) -> None:
    """Fig 2: Dimensional Asymmetry Sweep (D_img = 64, 512, 2048) — Grad Ratio & Genomic ΔAUROC."""
    d_keys = ["64", "512", "2048"]
    x_pos = np.arange(len(d_keys))
    x_labels = [f"64\n(0.94:1)", f"512\n(7.53:1)", f"2048\n(30.12:1)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5))

    # Panel A: Mean Gradient Norm Ratio vs D_img
    for model_name in ("NaiveConcatFusion", "AttentionGatedMMO"):
        means = [metrics["results_by_d_img"][k]["models"][model_name]["grad_norm_ratio_mean"] for k in d_keys]
        sds = [metrics["results_by_d_img"][k]["models"][model_name]["grad_norm_ratio_sd"] for k in d_keys]
        ax1.errorbar(
            x_pos,
            means,
            yerr=sds,
            marker="o",
            markersize=7,
            linewidth=2.3,
            capsize=4,
            color=PALETTE[model_name],
            label=SHORT_LABELS[model_name],
        )
        for xi, yi in zip(x_pos, means):
            y_off = -15 if (model_name == "NaiveConcatFusion" and xi == 0) else 9
            ax1.annotate(
                f"{yi:.2f}×",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, y_off),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color=PALETTE[model_name],
            )
    ax1.axhline(1.0, color="#334155", linestyle=":", linewidth=1.1, label="Parity (1.0×)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel(r"Visual Embedding Dimension $D_{\mathrm{img}}$ ($D_{\mathrm{img}} / D_{\mathrm{gen}}$ Ratio)")
    ax1.set_ylabel(r"Mean Gradient Norm Ratio ($\|\nabla_{\mathrm{img}}\|_2 / \|\nabla_{\mathrm{gen}}\|_2$)")
    ax1.set_title("A. Escalation of Visual Gradient Dominance")
    ax1.grid(True, alpha=0.8)
    ax1.legend(loc="upper left")

    # Panel B: Permutation Genomic Delta-AUROC vs D_img
    for model_name in ("TwoStageCascade", "NaiveConcatFusion", "AttentionGatedMMO"):
        means = [metrics["results_by_d_img"][k]["models"][model_name]["perm_genomic_delta_auroc"] for k in d_keys]
        sds = [metrics["results_by_d_img"][k]["models"][model_name]["perm_genomic_delta_auroc_sd"] for k in d_keys]
        ax2.errorbar(
            x_pos,
            means,
            yerr=sds,
            marker="s" if model_name == "TwoStageCascade" else "o",
            markersize=6.5,
            linewidth=2.3,
            capsize=4,
            color=PALETTE[model_name],
            label=SHORT_LABELS[model_name],
        )
        for xi, yi in zip(x_pos, means):
            offset_y = 9 if model_name != "NaiveConcatFusion" else -15
            ax2.annotate(
                f"{yi:.4f}",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, offset_y),
                ha="center",
                fontsize=8.2,
                fontweight="bold",
                color=PALETTE[model_name],
            )
    ax2.axhline(0.0, color="#334155", linestyle=":", linewidth=1.0)
    ax2.set_ylim(-0.02, 0.225)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlabel(r"Visual Embedding Dimension $D_{\mathrm{img}}$ ($D_{\mathrm{img}} / D_{\mathrm{gen}}$ Ratio)")
    ax2.set_ylabel(r"Permutation Genomic Contribution ($\Delta\mathrm{AUROC}$)")
    ax2.set_title("B. Genomic Signal Retention Under Asymmetry Sweep")
    ax2.grid(True, alpha=0.8)
    ax2.legend(loc="lower left")

    fig.suptitle(
        "Figure 2. Dimensional Asymmetry Sweep: Gradient Dominance vs. Functional Genomic Utilization",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_model_comparison_ci(metrics: dict[str, Any], out_path: Path) -> None:
    """Fig 3: Head-to-head AUROC + 95% Patient-Clustered Bootstrap CI and Brier Calibration at D_img=2048."""
    models = ["ImageOnlyNet", "TwoStageCascade", "NaiveConcatFusion", "AttentionGatedMMO"]
    m2048 = metrics["results_by_d_img"]["2048"]["models"]

    aurocs = [m2048[m]["auroc_mean"] for m in models]
    ci_lo = [m2048[m]["auroc_mean"] - m2048[m]["auroc_ci95_low"] for m in models]
    ci_hi = [m2048[m]["auroc_ci95_high"] - m2048[m]["auroc_mean"] for m in models]
    briers = [m2048[m]["brier_mean"] for m in models]
    brier_sds = [m2048[m]["brier_sd"] for m in models]
    colors = [PALETTE[m] for m in models]
    x = np.arange(len(models))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel A: AUROC with 95% bootstrap CI
    bars1 = ax1.bar(x, aurocs, width=0.58, color=colors, edgecolor="#0F172A", linewidth=0.9, alpha=0.92)
    ax1.errorbar(
        x,
        aurocs,
        yerr=[ci_lo, ci_hi],
        fmt="none",
        ecolor="#0F172A",
        elinewidth=1.5,
        capsize=5,
    )
    for bar, m in zip(bars1, models):
        val = m2048[m]["auroc_mean"]
        lo = m2048[m]["auroc_ci95_low"]
        hi = m2048[m]["auroc_ci95_high"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            hi + 0.008,
            f"{val:.4f}\n[{lo:.3f}, {hi:.3f}]",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#0F172A",
        )
    ax1.set_ylim(max(0.50, min(aurocs) - 0.12), min(1.0, max(aurocs) + 0.09))
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=8.3)
    ax1.set_ylabel("Overall AUROC (95% Patient-Clustered Bootstrap CI)")
    ax1.set_title("A. Discrimination Performance (Higher is Better)")
    ax1.grid(True, axis="y", alpha=0.8)

    # Panel B: Brier Score Calibration
    bars2 = ax2.bar(x, briers, width=0.58, color=colors, edgecolor="#0F172A", linewidth=0.9, alpha=0.92)
    ax2.errorbar(
        x,
        briers,
        yerr=brier_sds,
        fmt="none",
        ecolor="#0F172A",
        elinewidth=1.5,
        capsize=5,
    )
    for bar, b, sd in zip(bars2, briers, brier_sds):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            b + sd + 0.005,
            f"{b:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#0F172A",
        )
    ax2.set_ylim(0.0, max(briers) + 0.06)
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=8.3)
    ax2.set_ylabel("Brier Score Calibration Error (Lower is Better)")
    ax2.set_title("B. Probabilistic Calibration (Brier Score ± SD)")
    ax2.grid(True, axis="y", alpha=0.8)

    fig.suptitle(
        "Figure 3. Head-to-Head Model Comparison at Clinical Embedding Scale ($D_{\\mathrm{img}} = 2048$, $D_{\\mathrm{gen}} = 68$)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_equity_subgroup_audit(metrics: dict[str, Any], out_path: Path) -> None:
    """Fig 4: Stratified Fitzpatrick Subgroup AUROC and Equity Gap (FST I-II vs FST V-VI <= 0.05)."""
    models = ["ImageOnlyNet", "TwoStageCascade", "NaiveConcatFusion", "AttentionGatedMMO"]
    subgroups = ["FST I-II", "FST III-IV", "FST V-VI"]
    sg_colors = {"FST I-II": "#38BDF8", "FST III-IV": "#F59E0B", "FST V-VI": "#7C3AED"}
    m2048 = metrics["results_by_d_img"]["2048"]["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Grouped bar chart by Fitzpatrick subgroup
    x = np.arange(len(models))
    width = 0.25
    for idx, sg in enumerate(subgroups):
        vals = [m2048[m]["subgroup_auroc"][sg] for m in models]
        sds = [m2048[m]["subgroup_auroc_sd"][sg] for m in models]
        offset = (idx - 1) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width=width,
            label=sg,
            color=sg_colors[sg],
            edgecolor="#0F172A",
            linewidth=0.75,
            alpha=0.92,
        )
        ax1.errorbar(
            x + offset,
            vals,
            yerr=sds,
            fmt="none",
            ecolor="#0F172A",
            elinewidth=1.1,
            capsize=3,
        )
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                rotation=90,
            )

    ax1.set_ylim(0.50, 1.02)
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_LABELS[m] for m in models], fontsize=8.8)
    ax1.set_ylabel("Subgroup AUROC")
    ax1.set_title("A. Stratified Performance Across Fitzpatrick Skin Types")
    ax1.grid(True, axis="y", alpha=0.8)
    ax1.legend(title="Skin Type / Ancestry", loc="lower right")

    # Panel B: Equity Gap (FST I-II minus FST V-VI) with <= 0.05 fairness threshold band
    gaps = [m2048[m]["equity_gap_abs"] for m in models]
    signed_gaps = [m2048[m]["equity_gap_fst12_minus_fst56"] for m in models]
    pass_flags = [m2048[m]["equity_gap_pass_le_0_05"] for m in models]
    bar_colors = ["#009E73" if ok else "#D55E00" for ok in pass_flags]

    y_pos = np.arange(len(models))
    bars_g = ax2.barh(y_pos, gaps, height=0.52, color=bar_colors, edgecolor="#0F172A", linewidth=0.9, alpha=0.92)
    ax2.axvline(0.05, color="#DC2626", linestyle="--", linewidth=1.6, label="Equity Threshold (ΔAUROC ≤ 0.05)")
    ax2.axvspan(0.0, 0.05, color="#10B981", alpha=0.09)

    for bar, g_abs, g_sgn, ok in zip(bars_g, gaps, signed_gaps, pass_flags):
        status = "PASS" if ok else "FAIL"
        ax2.text(
            g_abs + 0.004,
            bar.get_y() + bar.get_height() / 2.0,
            f"|Δ|={g_abs:.4f} ({g_sgn:+.4f}) [{status}]",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color="#065F46" if ok else "#9A3412",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([SHORT_LABELS[m] for m in models], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, max(gaps) + 0.095)
    ax2.set_xlabel("|AUROC(FST I-II) − AUROC(FST V-VI)|")
    ax2.set_title("B. Double-Exclusion Equity Gap Audit (D_img = 2048)")
    ax2.grid(True, axis="x", alpha=0.8)
    ax2.legend(loc="lower right")

    fig.suptitle(
        "Figure 4. Clinical Equity Audit Under Double-Exclusion Shift (Fitzpatrick Skin Types I–II vs. V–VI)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures() -> list[Path]:
    _configure_publication_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    grad_df = pd.read_csv(RESULTS_DIR / "epoch_gradients.csv")

    outputs = [
        FIGURES_DIR / "fig1_gradient_dominance_curves.png",
        FIGURES_DIR / "fig2_asymmetry_sweep.png",
        FIGURES_DIR / "fig3_model_comparison_ci.png",
        FIGURES_DIR / "fig4_equity_subgroup_audit.png",
    ]
    plot_fig1_gradient_dominance(grad_df, outputs[0])
    plot_fig2_asymmetry_sweep(metrics, outputs[1])
    plot_fig3_model_comparison_ci(metrics, outputs[2])
    plot_fig4_equity_subgroup_audit(metrics, outputs[3])
    return outputs


if __name__ == "__main__":
    figs = generate_all_figures()
    print("Generated 4 publication-grade 300-DPI figures:")
    for p in figs:
        print(f"  - {p} ({p.stat().st_size:,} bytes)")
