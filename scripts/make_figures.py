"""Step 4: Generate publication-quality figures and report tables from saved summaries.

Produces:
- results/figures/fig1_val_curve.pdf/.png
- results/figures/fig2_test_generalization.pdf/.png
- results/figures/fig3_search_efficiency.pdf/.png
- results/summaries/tables_summary.md

Usage:
    python scripts/make_figures.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARM_LABELS, ARMS, FIGURES_DIR, SUMMARIES_DIR

# Colorblind-safe palette (Okabe-Ito)
ARM_COLORS = {
    "A": "#0072B2",  # Blue
    "B": "#E69F00",  # Orange
    "C": "#009E73",  # Bluish green
}
ARM_MARKERS = {"A": "o", "B": "s", "C": "^"}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )


def plot_validation_curves(val_curves: List[Dict[str, Any]], out_dir: Path) -> None:
    """Plot validation % diff from Best Fit vs. cumulative token budget (mean ± std across seeds)."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    arms_present = sorted({row["arm"] for row in val_curves})

    for arm in arms_present:
        rows = [r for r in val_curves if r["arm"] == arm]
        tokens_list = sorted({int(r["tokens"]) for r in rows})
        means, stds = [], []
        for tok in tokens_list:
            vals = [float(r["val_rel_diff_bf"]) for r in rows if int(r["tokens"]) == tok]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        x = np.array(tokens_list, dtype=np.float64) / 1000.0
        y = np.array(means)
        s = np.array(stds)
        ax.plot(
            x,
            y,
            label=ARM_LABELS.get(arm, arm),
            color=ARM_COLORS[arm],
            marker=ARM_MARKERS[arm],
            markersize=3.5,
            linewidth=1.8,
        )
        ax.fill_between(x, y - s, np.minimum(y + s, 0.0), color=ARM_COLORS[arm], alpha=0.16)

    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0, label="Best Fit (0.0%)")
    ax.set_xlabel("Cumulative Token Budget (thousands of tokens)")
    ax.set_ylabel("Validation Diff vs. Best Fit (%)")
    ax.set_title("Validation Quality vs. Fixed Token Budget (Mean ± SD across Seeds)")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_val_curve.pdf")
    fig.savefig(out_dir / "fig1_val_curve.png")
    plt.close(fig)


def plot_test_generalization(test_results: Dict[str, Any], out_dir: Path) -> None:
    """Plot per-seed & mean % diff from Best Fit across Weibull Test, Uniform, and OR-Library."""
    ds_order = [
        ("weibull_test", "Weibull Test\n(In-Distribution)"),
        ("uniform_test", "Uniform\n(Generalization)"),
        ("or_library_test", "OR-Library\n(Generalization)"),
    ]
    ds_order = [(k, lbl) for k, lbl in ds_order if k in test_results]
    arms_present = [a for a in ARMS if a in test_results[ds_order[0][0]]["arm_summary"]]

    fig, axes = plt.subplots(1, len(ds_order), figsize=(6.8, 3.4), sharey=False)
    if len(ds_order) == 1:
        axes = [axes]

    for ax, (ds_key, title) in zip(axes, ds_order):
        rep = test_results[ds_key]
        x_pos = np.arange(len(arms_present))
        means = [rep["arm_summary"][a]["mean_rel_diff_bf"] for a in arms_present]
        stds = [rep["arm_summary"][a]["std_rel_diff_bf"] for a in arms_present]

        bars = ax.bar(
            x_pos,
            means,
            yerr=stds,
            capsize=4,
            width=0.55,
            color=[ARM_COLORS[a] for a in arms_present],
            alpha=0.78,
            edgecolor="#222222",
            linewidth=0.7,
        )
        # Overlay individual seed dots
        for i, arm in enumerate(arms_present):
            seed_vals = [v["rel_diff_bf"] for v in rep["per_seed"][arm].values()]
            jitter = np.linspace(-0.12, 0.12, len(seed_vals))
            ax.scatter(
                np.full(len(seed_vals), i) + jitter,
                seed_vals,
                color="#111111",
                s=18,
                zorder=5,
                alpha=0.85,
            )

        ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"Arm {a}" for a in arms_present])
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle=":", alpha=0.45)
        if ax is axes[0]:
            ax.set_ylabel("Test Diff vs. Best Fit (%)")

    fig.suptitle("Frozen Finalist Performance Across In-Distribution & Generalization Benchmarks", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_test_generalization.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_test_generalization.png", bbox_inches="tight")
    plt.close(fig)


def plot_search_efficiency(diagnostics: List[Dict[str, Any]], out_dir: Path) -> None:
    """Plot valid-candidate rate and average token breakdown per candidate across arms."""
    arms_present = [a for a in ARMS if any(d["arm"] == a for d in diagnostics)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 3.2))

    x = np.arange(len(arms_present))
    first_try = []
    after_repair = []
    prompt_toks, comp_toks, rep_toks = [], [], []

    for arm in arms_present:
        rows = [d for d in diagnostics if d["arm"] == arm]
        ft = [100.0 * d.get("first_try_valid_rate", 0.0) for d in rows]
        tot = [100.0 * d.get("valid_rate", 0.0) for d in rows]
        first_try.append(float(np.mean(ft)))
        after_repair.append(float(np.mean(tot)) - float(np.mean(ft)))

        cands = [max(1, d.get("total_candidates", 1)) for d in rows]
        prompt_toks.append(float(np.mean([d.get("total_prompt_tokens", 0) / c for d, c in zip(rows, cands)])))
        comp_toks.append(float(np.mean([d.get("total_completion_tokens", 0) / c for d, c in zip(rows, cands)])))
        rep_toks.append(float(np.mean([d.get("total_repair_tokens", 0) / c for d, c in zip(rows, cands)])))

    ax1.bar(x, first_try, width=0.52, label="Valid (1st try)", color="#009E73", alpha=0.85)
    ax1.bar(x, after_repair, width=0.52, bottom=first_try, label="Valid (after repair)", color="#E69F00", alpha=0.85)
    for i, (ft_v, rep_v) in enumerate(zip(first_try, after_repair)):
        ax1.text(i, ft_v + rep_v + 0.4, f"{ft_v + rep_v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Arm {a}" for a in arms_present])
    ax1.set_ylim(90, 103.5)
    ax1.set_ylabel("Valid Candidate Rate (%)")
    ax1.set_title("Execution Validity & Repair Recovery")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="lower right")

    p_arr, c_arr, r_arr = np.array(prompt_toks), np.array(comp_toks), np.array(rep_toks)
    ax2.bar(x, p_arr, width=0.52, label="Prompt", color="#0072B2", alpha=0.85)
    ax2.bar(x, c_arr, width=0.52, bottom=p_arr, label="Completion", color="#56B4E9", alpha=0.85)
    ax2.bar(x, r_arr, width=0.52, bottom=p_arr + c_arr, label="Repair", color="#D55E00", alpha=0.85)
    for i, tot_v in enumerate(p_arr + c_arr + r_arr):
        ax2.text(i, tot_v + 25, f"{tot_v:.0f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Arm {a}" for a in arms_present])
    ax2.set_ylim(0, max(p_arr + c_arr + r_arr) * 1.24)
    ax2.set_ylabel("Mean Tokens / Candidate")
    ax2.set_title("Token Overhead per Candidate")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(frameon=False, loc="upper center", ncol=3, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_search_efficiency.pdf")
    fig.savefig(out_dir / "fig3_search_efficiency.png")
    plt.close(fig)


def write_markdown_tables(
    test_results: Dict[str, Any],
    diagnostics: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Export clean Markdown summary tables for direct inclusion in the report."""
    lines: List[str] = ["# Experiment Summary Tables\n"]

    # Table 1: Main Test & Generalization Summary
    lines.append("## Table 1: Test & Generalization Performance (% diff vs Best Fit; negative is better)\n")
    lines.append("| Dataset | First Fit vs BF | Arm A (Mean ± SD) | Arm B (Mean ± SD) | Arm C (Mean ± SD) | C − B (95% CI, inst.) | B − A (95% CI, inst.) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ds_key in ("weibull_test", "uniform_test", "or_library_test"):
        if ds_key not in test_results:
            continue
        rep = test_results[ds_key]
        ff = f"{rep['baselines']['first_fit_rel_diff_bf']:+.3f}%"
        cells = []
        for arm in ARMS:
            if arm in rep["arm_summary"]:
                s = rep["arm_summary"][arm]
                cells.append(f"{s['mean_rel_diff_bf']:+.3f}% ± {s['std_rel_diff_bf']:.3f}%")
            else:
                cells.append("—")
        cb = rep["paired_comparisons"].get("C_minus_B", {}).get("by_instance_rel_diff_bf_pct")
        ba = rep["paired_comparisons"].get("B_minus_A", {}).get("by_instance_rel_diff_bf_pct")
        cb_str = f"{cb['mean_diff']:+.3f}% [{cb['ci_low']:+.3f}%, {cb['ci_high']:+.3f}%]" if cb else "—"
        ba_str = f"{ba['mean_diff']:+.3f}% [{ba['ci_low']:+.3f}%, {ba['ci_high']:+.3f}%]" if ba else "—"
        lines.append(f"| {ds_key} | {ff} | {cells[0]} | {cells[1]} | {cells[2]} | {cb_str} | {ba_str} |")

    # Table 2: Per-seed Weibull Test results
    if "weibull_test" in test_results:
        lines.append("\n## Table 2: Per-Seed Results on Weibull Test (200 instances)\n")
        lines.append("| Arm | Seed | Test Mean Bins | Diff vs Best Fit (%) | Val Diff vs BF (%) | Selected Step |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
        rep = test_results["weibull_test"]
        for arm in ARMS:
            if arm not in rep["per_seed"]:
                continue
            for seed_str, vals in sorted(rep["per_seed"][arm].items(), key=lambda kv: int(kv[0])):
                lines.append(
                    f"| {arm} | {seed_str} | {vals['mean_bins']:.3f} | "
                    f"{vals['rel_diff_bf']:+.3f}% | {vals['val_rel_diff_bf']:+.3f}% | {vals['finalist_step']} |"
                )

    # Table 3: Search Efficiency, Cost, and Time
    lines.append("\n## Table 3: Search Dynamics, Token Usage, Cost, and Wall-Clock Time\n")
    lines.append("| Arm | Mean Candidates | Valid Rate | 1st-Try Valid | Mean Tok/Cand | Mean Words | Struct. Rate | Total Cost (USD) | Mean Time (s) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in ARMS:
        rows = [d for d in diagnostics if d["arm"] == arm]
        if not rows:
            continue
        lines.append(
            f"| {arm} | {np.mean([r['total_candidates'] for r in rows]):.1f} | "
            f"{100*np.mean([r['valid_rate'] for r in rows]):.1f}% | "
            f"{100*np.mean([r['first_try_valid_rate'] for r in rows]):.1f}% | "
            f"{np.mean([r.get('mean_step_tokens', 0) for r in rows]):.0f} | "
            f"{np.mean([r.get('mean_retained_words', 0) for r in rows]):.1f} | "
            f"{100*np.mean([r.get('structure_compliance_rate', 1) for r in rows]):.1f}% | "
            f"${np.sum([r['total_cost_usd'] for r in rows]):.4f} | "
            f"{np.mean([r['elapsed_seconds'] for r in rows]):.1f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures and tables from evaluation summaries.")
    parser.add_argument("--summaries-dir", type=Path, default=SUMMARIES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()

    val_curves = json.loads((args.summaries_dir / "val_curves.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((args.summaries_dir / "run_diagnostics.json").read_text(encoding="utf-8"))
    test_results = json.loads((args.summaries_dir / "test_results.json").read_text(encoding="utf-8"))

    plot_validation_curves(val_curves, args.figures_dir)
    plot_test_generalization(test_results, args.figures_dir)
    plot_search_efficiency(diagnostics, args.figures_dir)
    write_markdown_tables(test_results, diagnostics, args.summaries_dir / "tables_summary.md")

    print(f"Saved figures to {args.figures_dir}")
    print(f"Saved Markdown tables to {args.summaries_dir / 'tables_summary.md'}")


if __name__ == "__main__":
    main()
