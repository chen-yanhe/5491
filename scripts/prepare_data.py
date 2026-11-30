"""Step 1: Generate and persist all disjoint datasets and report baseline bin counts.

Usage:
    python scripts/prepare_data.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import compute_baselines, relative_diff_from_best_fit
from src.config import PROCESSED_DATA_DIR, SUMMARIES_DIR
from src.datasets import prepare_all_datasets


def main() -> None:
    t0 = time.perf_counter()
    print("Preparing disjoint Weibull (search/val/test), Uniform, and OR-Library datasets...")
    datasets = prepare_all_datasets()

    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    baseline_summary = {}

    print("\nDataset & Baseline Summary:")
    print(f"{'Dataset':<18} {'N':>5} {'Cap':>5} {'FF Bins':>10} {'BF Bins':>10} {'FF vs BF':>10} {'L1 Bound':>10}  Source")
    print("-" * 92)
    for name, ds in datasets.items():
        b = compute_baselines(ds)
        ff_mean = float(np.mean(b["first_fit"]))
        bf_mean = float(np.mean(b["best_fit"]))
        l1_mean = float(np.mean(b["l1_bound"]))
        ff_rel = relative_diff_from_best_fit(b["first_fit"], b["best_fit"])
        src = ds.metadata.get("source", ds.metadata.get("generator", ""))
        print(
            f"{name:<18} {len(ds.instances):>5d} {ds.capacity:>5d} "
            f"{ff_mean:>10.3f} {bf_mean:>10.3f} {ff_rel:>+9.3f}% {l1_mean:>10.3f}  {src}"
        )
        baseline_summary[name] = {
            "num_instances": len(ds.instances),
            "capacity": ds.capacity,
            "first_fit_mean_bins": ff_mean,
            "best_fit_mean_bins": bf_mean,
            "first_fit_rel_diff_bf": ff_rel,
            "l1_bound_mean_bins": l1_mean,
            "metadata": ds.metadata,
        }

    out_path = SUMMARIES_DIR / "baselines.json"
    out_path.write_text(json.dumps(baseline_summary, indent=2), encoding="utf-8")
    print(f"\nSaved processed datasets to {PROCESSED_DATA_DIR}")
    print(f"Saved baseline summary to {out_path} ({time.perf_counter() - t0:.2f}s)")


if __name__ == "__main__":
    main()
