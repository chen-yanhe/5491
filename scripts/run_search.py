"""Step 2: Run controlled FunSearch experiments for Arms A, B, and C.

Supports sequential or parallel execution across `(arm, seed)` pairs, automatic
checkpoint/resume, and `--mock` mode for zero-cost offline verification.

Usage:
    # Smoke test (e.g., 20k tokens on seed 101 across A, B, C)
    python scripts/run_search.py --arms A B C --seeds 101 --budget 20000 --workers 3

    # Full main experiment (3 arms x 5 seeds x 500k tokens = 7.5M tokens)
    python scripts/run_search.py --arms A B C --seeds 101 202 303 404 505 --budget 500000 --workers 3

    # Offline mock verification
    python scripts/run_search.py --mock --budget 12000 --seeds 101 202 --workers 2
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARMS, RUNS_DIR, SEARCH_SEEDS, SearchConfig
from src.datasets import load_dataset
from src.llm_client import DeepSeekClient, MockLLMClient
from src.search import run_single_search


def _run_job(
    arm: str,
    seed: int,
    budget: int,
    output_dir: Path,
    use_mock: bool,
    resume: bool,
    model: str | None,
) -> Dict[str, Any]:
    search_ds = load_dataset("weibull_search")
    cfg = replace(SearchConfig(), token_budget=budget)
    if use_mock:
        client = MockLLMClient(arm=arm, seed=seed)
    else:
        client = DeepSeekClient(model=model)
    return run_single_search(
        arm=arm,
        seed=seed,
        search_dataset=search_ds,
        llm_client=client,
        cfg=cfg,
        output_dir=output_dir,
        resume=resume,
        verbose=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Thoughts Augmented FunSearch experiments.")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEARCH_SEEDS))
    parser.add_argument("--budget", type=int, default=SearchConfig().token_budget)
    parser.add_argument("--workers", type=int, default=1, help="Parallel (arm, seed) worker processes.")
    parser.add_argument("--output-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--model", type=str, default=None, help="Override DEEPSEEK_MODEL.")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing logs instead of resuming.")
    parser.add_argument("--mock", action="store_true", help="Use offline MockLLMClient (zero API cost).")
    args = parser.parse_args()

    jobs: List[Tuple[str, int]] = [(arm, seed) for arm in args.arms for seed in args.seeds]
    print(
        f"Launching {len(jobs)} search run(s): arms={args.arms}, seeds={args.seeds}, "
        f"budget={args.budget:,} tokens/run, workers={args.workers}, mock={args.mock}"
    )

    t0 = time.perf_counter()
    summaries: List[Dict[str, Any]] = []
    if args.workers <= 1 or len(jobs) == 1:
        for arm, seed in jobs:
            summaries.append(
                _run_job(arm, seed, args.budget, args.output_dir, args.mock, not args.no_resume, args.model)
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    _run_job,
                    arm,
                    seed,
                    args.budget,
                    args.output_dir,
                    args.mock,
                    not args.no_resume,
                    args.model,
                ): (arm, seed)
                for arm, seed in jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                arm, seed = futs[fut]
                summaries.append(fut.result())
                print(f"Completed Arm {arm} | Seed {seed}")

    summaries.sort(key=lambda s: (s["arm"], s["seed"]))
    total_tokens = sum(s["cumulative_tokens"] for s in summaries)
    total_cost = sum(s["total_cost_usd"] for s in summaries)
    print("\n=== Search Batch Complete ===")
    print(f"Total tokens: {total_tokens:,} | Est. cost: ${total_cost:.4f} | Wall time: {time.perf_counter() - t0:.1f}s")
    for s in summaries:
        print(
            f"  Arm {s['arm']} | Seed {s['seed']}: tokens={s['cumulative_tokens']:,}, "
            f"cands={s['total_candidates']}, valid={s['valid_rate']*100:.1f}%, "
            f"best_search_vs_BF={s['best_search_rel_diff_bf']:+.3f}%"
        )


if __name__ == "__main__":
    main()
