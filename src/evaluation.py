"""Validation selection, frozen test/generalization evaluation, and paired statistics.

Implements strict split hygiene:
- Validation (`weibull_val`) selects each run's finalist and constructs the
  anytime validation-quality-vs-token curve.
- Test (`weibull_test`) and generalization (`uniform_test`, `or_library_test`)
  are evaluated once on the frozen finalists alongside First Fit and Best Fit.
- Paired bootstrap 95% confidence intervals quantify C vs B (structure effect)
  and B vs A (description overhead/benefit).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from src.baselines import compute_baselines, relative_diff_from_best_fit
from src.config import (
    ARMS,
    FINALISTS_DIR,
    RUNS_DIR,
    SEARCH_SEEDS,
    SEED_FREEFORM_TEXT,
    SEED_PRIORITY_CODE,
    SEED_STRUCTURED_CARD,
    SUMMARIES_DIR,
    SearchConfig,
)
from src.datasets import BinPackingDataset, load_dataset
from src.sandbox import SandboxEvaluator


def load_run_records(log_path: Path) -> List[Dict[str, Any]]:
    """Read all JSONL records from a single search run log."""
    records: List[Dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def select_finalist_and_val_curve(
    arm: str,
    seed: int,
    records: List[Dict[str, Any]],
    val_dataset: BinPackingDataset,
    val_bf_bins: np.ndarray,
    token_budget: int = 500_000,
    checkpoint_interval: int = 25_000,
    top_k_search_candidates: int = 15,
    timeout_seconds: float = 10.0,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Select the validation finalist for one run and compute its val-vs-tokens curve.

    To avoid overfitting to the search split while keeping validation fast, we
    evaluate on `weibull_val`:
      1. The shared Best Fit seed (at 0 tokens).
      2. Every new best-so-far candidate on `weibull_search` (for anytime curve).
      3. The top `top_k_search_candidates` distinct valid candidates by search score.
    The finalist is the candidate achieving the lowest mean bin count on `weibull_val`.
    """
    valid_records = [r for r in records if r.get("valid") and r.get("code")]

    # Collect unique candidate codes to evaluate on validation
    candidates_by_hash: Dict[str, Dict[str, Any]] = {}
    seed_strategy = (
        "" if arm == "A" else (SEED_FREEFORM_TEXT if arm == "B" else SEED_STRUCTURED_CARD)
    )
    candidates_by_hash["__seed__"] = {
        "code": SEED_PRIORITY_CODE,
        "strategy_text": seed_strategy,
        "step": 0,
        "cumulative_tokens": 0,
        "search_mean_bins": None,
        "search_rel_diff_bf": 0.0,
    }

    # Track best-so-far milestones across search for anytime validation trajectory
    best_search_score = -1e18
    milestones: List[Tuple[int, str]] = [(0, "__seed__")]
    for rec in valid_records:
        score = float(rec["score"])
        chash = str(rec["code_hash"])
        if score > best_search_score:
            best_search_score = score
            milestones.append((int(rec["cumulative_tokens"]), chash))
            if chash not in candidates_by_hash:
                candidates_by_hash[chash] = {
                    "code": rec["code"],
                    "strategy_text": rec.get("strategy_text", ""),
                    "step": int(rec["step"]),
                    "cumulative_tokens": int(rec["cumulative_tokens"]),
                    "search_mean_bins": float(rec["mean_bins"]),
                    "search_rel_diff_bf": float(rec["rel_diff_bf"]),
                }

    # Also include top-K distinct candidates by search score for finalist selection
    sorted_valid = sorted(valid_records, key=lambda r: float(r["score"]), reverse=True)
    added_top = 0
    for rec in sorted_valid:
        chash = str(rec["code_hash"])
        if chash not in candidates_by_hash:
            candidates_by_hash[chash] = {
                "code": rec["code"],
                "strategy_text": rec.get("strategy_text", ""),
                "step": int(rec["step"]),
                "cumulative_tokens": int(rec["cumulative_tokens"]),
                "search_mean_bins": float(rec["mean_bins"]),
                "search_rel_diff_bf": float(rec["rel_diff_bf"]),
            }
            added_top += 1
        if added_top >= top_k_search_candidates:
            break

    # Evaluate selected candidates on weibull_val in isolated sandbox
    val_scores: Dict[str, Dict[str, Any]] = {}
    with SandboxEvaluator(val_dataset, timeout_seconds=timeout_seconds) as evaluator:
        for chash, info in candidates_by_hash.items():
            res = evaluator.evaluate(info["code"])
            if res.valid and res.mean_bins is not None and res.bin_counts is not None:
                rel_bf = relative_diff_from_best_fit(res.bin_counts, val_bf_bins)
                val_scores[chash] = {
                    **info,
                    "code_hash": chash,
                    "val_mean_bins": float(res.mean_bins),
                    "val_rel_diff_bf": float(rel_bf),
                }

    # Pick frozen finalist = lowest val_mean_bins (ties broken by earlier step)
    finalist = min(
        val_scores.values(),
        key=lambda x: (x["val_mean_bins"], x["step"]),
    )
    finalist = {"arm": arm, "seed": seed, **finalist}

    # Build anytime validation curve at fixed token checkpoints
    checkpoints = list(range(0, token_budget + 1, checkpoint_interval))
    if checkpoints[-1] != token_budget:
        checkpoints.append(token_budget)

    curve: List[Dict[str, Any]] = []
    for cp in checkpoints:
        # Best validation score among search-milestones discovered up to `cp` tokens
        best_val_bins = val_scores["__seed__"]["val_mean_bins"]
        best_val_rel = val_scores["__seed__"]["val_rel_diff_bf"]
        for tok, chash in milestones:
            if tok <= cp and chash in val_scores:
                if val_scores[chash]["val_mean_bins"] < best_val_bins:
                    best_val_bins = val_scores[chash]["val_mean_bins"]
                    best_val_rel = val_scores[chash]["val_rel_diff_bf"]
        curve.append(
            {
                "arm": arm,
                "seed": seed,
                "tokens": cp,
                "val_mean_bins": best_val_bins,
                "val_rel_diff_bf": best_val_rel,
            }
        )

    return finalist, curve


def paired_bootstrap_ci(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    num_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> Dict[str, float]:
    """Compute paired difference `(x - y)` mean, 95% bootstrap CI, and paired t-test p-value.

    Negative mean difference indicates `x` uses fewer bins (better) than `y`.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim != 1:
        raise ValueError(f"Expected 1D paired arrays of equal length, got {xa.shape} vs {ya.shape}.")
    diffs = xa - ya
    n = len(diffs)
    mean_diff = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_resamples, n))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    if n >= 2 and np.std(diffs, ddof=1) > 0:
        t_stat, p_val = stats.ttest_rel(xa, ya)
        p_value = float(p_val)
    else:
        p_value = 1.0

    return {
        "n": int(n),
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "paired_t_p_value": p_value,
    }


def evaluate_all_runs(
    arms: Sequence[str] = ARMS,
    seeds: Sequence[int] = SEARCH_SEEDS,
    runs_dir: Path = RUNS_DIR,
    finalists_dir: Path = FINALISTS_DIR,
    summaries_dir: Path = SUMMARIES_DIR,
    cfg: SearchConfig = SearchConfig(),
) -> Dict[str, Any]:
    """Run the full frozen evaluation protocol across all completed `(arm, seed)` runs."""
    finalists_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir.mkdir(parents=True, exist_ok=True)

    val_ds = load_dataset("weibull_val")
    test_datasets = {
        "weibull_test": load_dataset("weibull_test"),
        "uniform_test": load_dataset("uniform_test"),
        "or_library_test": load_dataset("or_library_test"),
    }

    val_baselines = compute_baselines(val_ds)
    test_baselines = {name: compute_baselines(ds) for name, ds in test_datasets.items()}

    finalists: Dict[str, Dict[int, Dict[str, Any]]] = {arm: {} for arm in arms}
    all_val_curves: List[Dict[str, Any]] = []
    run_diagnostics: List[Dict[str, Any]] = []

    # Step 1: Validation selection + run diagnostics
    for arm in arms:
        for seed in seeds:
            log_path = runs_dir / f"arm_{arm}_seed_{seed}.jsonl"
            summary_path = runs_dir / f"arm_{arm}_seed_{seed}.summary.json"
            if not log_path.exists():
                raise FileNotFoundError(f"Missing run log: {log_path}")

            records = load_run_records(log_path)
            if summary_path.exists():
                run_diag = json.loads(summary_path.read_text(encoding="utf-8"))
            else:
                run_diag = {"arm": arm, "seed": seed, "total_candidates": len(records)}

            # Compute word-count & structure compliance stats from records
            if records:
                run_diag["mean_retained_words"] = float(
                    np.mean([r.get("retained_word_count", 0) for r in records])
                )
                run_diag["structure_compliance_rate"] = float(
                    np.mean([1.0 if r.get("has_required_structure", True) else 0.0 for r in records])
                )
                run_diag["mean_step_tokens"] = float(
                    np.mean([r.get("step_total_tokens", 0) for r in records])
                )
            run_diagnostics.append(run_diag)

            finalist, curve = select_finalist_and_val_curve(
                arm=arm,
                seed=seed,
                records=records,
                val_dataset=val_ds,
                val_bf_bins=val_baselines["best_fit"],
                token_budget=cfg.token_budget,
                checkpoint_interval=cfg.val_checkpoint_interval,
                timeout_seconds=cfg.eval_timeout_seconds,
            )
            finalists[arm][seed] = finalist
            all_val_curves.extend(curve)

            # Persist each frozen finalist
            out_path = finalists_dir / f"arm_{arm}_seed_{seed}.json"
            out_path.write_text(json.dumps(finalist, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 2: Frozen evaluation on Weibull Test, Uniform, and OR-Library
    test_results: Dict[str, Any] = {}
    for ds_name, ds in test_datasets.items():
        bf_bins = test_baselines[ds_name]["best_fit"]
        ff_bins = test_baselines[ds_name]["first_fit"]
        l1_bins = test_baselines[ds_name]["l1_bound"]

        ds_report: Dict[str, Any] = {
            "num_instances": len(ds.instances),
            "capacity": ds.capacity,
            "baselines": {
                "first_fit_mean_bins": float(np.mean(ff_bins)),
                "first_fit_rel_diff_bf": relative_diff_from_best_fit(ff_bins, bf_bins),
                "best_fit_mean_bins": float(np.mean(bf_bins)),
                "l1_bound_mean_bins": float(np.mean(l1_bins)),
            },
            "per_seed": {},
            "arm_summary": {},
            "paired_comparisons": {},
        }

        arm_seed_rel_diffs: Dict[str, List[float]] = {arm: [] for arm in arms}
        arm_seed_mean_bins: Dict[str, List[float]] = {arm: [] for arm in arms}
        arm_instance_means: Dict[str, List[np.ndarray]] = {arm: [] for arm in arms}

        with SandboxEvaluator(ds, timeout_seconds=cfg.eval_timeout_seconds * 2.0) as evaluator:
            for arm in arms:
                ds_report["per_seed"][arm] = {}
                for seed in seeds:
                    fin = finalists[arm][seed]
                    res = evaluator.evaluate(fin["code"])
                    if not res.valid or res.bin_counts is None or res.mean_bins is None:
                        raise RuntimeError(
                            f"Finalist (Arm {arm}, Seed {seed}) failed on {ds_name}: {res.error_message}"
                        )
                    rel_bf = relative_diff_from_best_fit(res.bin_counts, bf_bins)
                    ds_report["per_seed"][arm][str(seed)] = {
                        "mean_bins": float(res.mean_bins),
                        "rel_diff_bf": float(rel_bf),
                        "finalist_step": int(fin["step"]),
                        "val_rel_diff_bf": float(fin["val_rel_diff_bf"]),
                    }
                    arm_seed_rel_diffs[arm].append(float(rel_bf))
                    arm_seed_mean_bins[arm].append(float(res.mean_bins))
                    arm_instance_means[arm].append(np.asarray(res.bin_counts, dtype=np.float64))

        for arm in arms:
            rels = np.asarray(arm_seed_rel_diffs[arm], dtype=np.float64)
            bins_arr = np.asarray(arm_seed_mean_bins[arm], dtype=np.float64)
            ds_report["arm_summary"][arm] = {
                "mean_bins": float(np.mean(bins_arr)),
                "std_bins": float(np.std(bins_arr, ddof=1)) if len(bins_arr) > 1 else 0.0,
                "mean_rel_diff_bf": float(np.mean(rels)),
                "std_rel_diff_bf": float(np.std(rels, ddof=1)) if len(rels) > 1 else 0.0,
                "best_seed_rel_diff_bf": float(np.min(rels)),
                "worst_seed_rel_diff_bf": float(np.max(rels)),
            }

        # Paired comparisons: C vs B (structure), B vs A (description), C vs A (combined)
        pairs = [("C", "B"), ("B", "A"), ("C", "A")]
        for x_arm, y_arm in pairs:
            if x_arm in arms and y_arm in arms:
                key = f"{x_arm}_minus_{y_arm}"
                # 1. Paired across matched seeds (% diff vs BF)
                seed_ci = paired_bootstrap_ci(
                    arm_seed_rel_diffs[x_arm], arm_seed_rel_diffs[y_arm], seed=1001
                )
                # 2. Paired across matched test instances (mean across seeds, converted to % of BF)
                x_inst = np.mean(np.stack(arm_instance_means[x_arm], axis=0), axis=0)
                y_inst = np.mean(np.stack(arm_instance_means[y_arm], axis=0), axis=0)
                x_inst_pct = 100.0 * (x_inst - bf_bins) / bf_bins
                y_inst_pct = 100.0 * (y_inst - bf_bins) / bf_bins
                inst_ci = paired_bootstrap_ci(x_inst_pct, y_inst_pct, seed=2002)
                ds_report["paired_comparisons"][key] = {
                    "by_seed_rel_diff_bf_pct": seed_ci,
                    "by_instance_rel_diff_bf_pct": inst_ci,
                }

        test_results[ds_name] = ds_report

    # Persist all evaluation artifacts
    (summaries_dir / "val_curves.json").write_text(
        json.dumps(all_val_curves, indent=2), encoding="utf-8"
    )
    (summaries_dir / "run_diagnostics.json").write_text(
        json.dumps(run_diagnostics, indent=2), encoding="utf-8"
    )
    (summaries_dir / "test_results.json").write_text(
        json.dumps(test_results, indent=2), encoding="utf-8"
    )

    return {
        "val_curves": all_val_curves,
        "run_diagnostics": run_diagnostics,
        "test_results": test_results,
    }


def export_consistency_audit_sample(
    arms: Sequence[str] = ("B", "C"),
    seeds: Sequence[int] = SEARCH_SEEDS,
    samples_per_arm: int = 15,
    runs_dir: Path = RUNS_DIR,
    summaries_dir: Path = SUMMARIES_DIR,
    rng_seed: int = 2026,
) -> Path:
    """Sample stratified (strategy, code) pairs from Arms B and C for consistency inspection."""
    summaries_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(rng_seed)
    sampled_rows: List[Dict[str, Any]] = []

    for arm in arms:
        pool: List[Dict[str, Any]] = []
        for seed in seeds:
            log_path = runs_dir / f"arm_{arm}_seed_{seed}.jsonl"
            if not log_path.exists():
                continue
            recs = [r for r in load_run_records(log_path) if r.get("valid") and r.get("code")]
            pool.extend(recs)
        if not pool:
            continue

        k = min(samples_per_arm, len(pool))
        # Stratified by cumulative_tokens quantiles (early / mid / late)
        pool.sort(key=lambda r: int(r["cumulative_tokens"]))
        indices = np.linspace(0, len(pool) - 1, num=k, dtype=int)
        # Add small jitter without duplicates
        chosen = sorted(set(int(i) for i in indices))
        while len(chosen) < k:
            cand = int(rng.integers(0, len(pool)))
            if cand not in chosen:
                chosen.append(cand)
        chosen.sort()

        for idx in chosen:
            rec = pool[idx]
            sampled_rows.append(
                {
                    "arm": arm,
                    "seed": rec["seed"],
                    "step": rec["step"],
                    "cumulative_tokens": rec["cumulative_tokens"],
                    "search_rel_diff_bf": rec["rel_diff_bf"],
                    "retained_word_count": rec["retained_word_count"],
                    "has_required_structure": rec["has_required_structure"],
                    "strategy_text": rec["strategy_text"],
                    "code": rec["code"],
                    # Fields to be filled during manual audit:
                    "rule_alignment": None,       # "aligned" | "partial" | "misaligned"
                    "delta_accuracy": None,       # "accurate" | "vague" | "inaccurate" | "n/a"
                    "notes": "",
                }
            )

    out_path = summaries_dir / "card_code_audit_sample.json"
    out_path.write_text(json.dumps(sampled_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
