"""Step 3: Select validation finalists, evaluate frozen test/generalization sets,
compute paired uncertainty estimates, and export card-code consistency samples.

Usage:
    python scripts/evaluate_finalists.py
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARMS, FINALISTS_DIR, RUNS_DIR, SEARCH_SEEDS, SUMMARIES_DIR, SearchConfig
from src.evaluation import evaluate_all_runs, export_consistency_audit_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate completed search runs under frozen protocol.")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEARCH_SEEDS))
    parser.add_argument("--budget", type=int, default=SearchConfig().token_budget)
    parser.add_argument("--checkpoint-interval", type=int, default=SearchConfig().val_checkpoint_interval)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--finalists-dir", type=Path, default=FINALISTS_DIR)
    parser.add_argument("--summaries-dir", type=Path, default=SUMMARIES_DIR)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = replace(
        SearchConfig(),
        token_budget=args.budget,
        val_checkpoint_interval=args.checkpoint_interval,
    )
    results = evaluate_all_runs(
        arms=args.arms,
        seeds=args.seeds,
        runs_dir=args.runs_dir,
        finalists_dir=args.finalists_dir,
        summaries_dir=args.summaries_dir,
        cfg=cfg,
    )
    audit_path = export_consistency_audit_sample(
        arms=[a for a in ("B", "C") if a in args.arms],
        seeds=args.seeds,
        runs_dir=args.runs_dir,
        summaries_dir=args.summaries_dir,
    )

    print("\n=== Frozen Test & Generalization Summary (% diff vs Best Fit; negative is better) ===")
    for ds_name, rep in results["test_results"].items():
        print(f"\n[{ds_name}] (N={rep['num_instances']}, BF={rep['baselines']['best_fit_mean_bins']:.3f}, "
              f"FF vs BF={rep['baselines']['first_fit_rel_diff_bf']:+.3f}%)")
        for arm in args.arms:
            s = rep["arm_summary"][arm]
            print(
                f"  Arm {arm}: mean={s['mean_bins']:.3f} ({s['mean_rel_diff_bf']:+.3f}% ± {s['std_rel_diff_bf']:.3f}%)"
            )
        for comp_key, comp in rep["paired_comparisons"].items():
            ci = comp["by_instance_rel_diff_bf_pct"]
            print(
                f"  Paired {comp_key} (by instance): {ci['mean_diff']:+.3f}% "
                f"[95% CI: {ci['ci_low']:+.3f}%, {ci['ci_high']:+.3f}%], p={ci['paired_t_p_value']:.4f}"
            )

    print(f"\nExported card-code consistency sample to {audit_path}")
    print(f"Saved summaries to {args.summaries_dir} ({time.perf_counter() - t0:.2f}s)")


if __name__ == "__main__":
    main()
