"""Frozen configuration and constants for Thoughts Augmented FunSearch experiments.

All three experimental arms (A: code-only, B: code + free-form description,
C: code + structured strategy card) share the exact same search settings,
dataset splits, repair policy, and token budget defined in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ORLIB_RAW_DIR = DATA_DIR / "or_library"
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
FINALISTS_DIR = RESULTS_DIR / "finalists"
SUMMARIES_DIR = RESULTS_DIR / "summaries"
FIGURES_DIR = RESULTS_DIR / "figures"

# Experimental arms
ARMS: Tuple[str, ...] = ("A", "B", "C")
ARM_LABELS: Dict[str, str] = {
    "A": "Arm A (Code-only)",
    "B": "Arm B (Free-form text)",
    "C": "Arm C (Structured card)",
}

# Five frozen search seeds per arm (15 main runs total)
SEARCH_SEEDS: Tuple[int, ...] = (101, 202, 303, 404, 505)

# Dataset generation seeds (strictly disjoint across splits)
DATASET_SEEDS: Dict[str, int] = {
    "weibull_search": 202601,
    "weibull_val": 202602,
    "weibull_test": 202603,
    "uniform_test": 202604,
    "or_library_order": 202605,
}


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset sizes and distribution parameters matching the proposal."""

    weibull_search_count: int = 100
    weibull_val_count: int = 50
    weibull_test_count: int = 200
    weibull_num_items: int = 1000
    weibull_capacity: int = 100
    weibull_shape: float = 3.0
    weibull_scale: float = 45.0

    uniform_test_count: int = 100
    uniform_num_items: int = 1000
    uniform_capacity: int = 150
    uniform_low: int = 20
    uniform_high: int = 100


@dataclass(frozen=True)
class SearchConfig:
    """Shared evolutionary search and budget hyperparameters across all arms."""

    token_budget: int = 500_000
    max_words_strategy: int = 80
    num_islands: int = 4
    parents_per_prompt: int = 2
    cluster_sampling_temp_init: float = 0.5
    cluster_sampling_temp_period: int = 30_000
    reset_period_evals: int = 150
    max_repair_attempts: int = 1
    eval_timeout_seconds: float = 10.0
    # Validation trajectory checkpoints (in cumulative tokens)
    val_checkpoint_interval: int = 25_000


@dataclass(frozen=True)
class ModelConfig:
    """LLM API settings (DeepSeek-V4.1-Flash, thinking disabled)."""

    default_model: str = "deepseek-flash"
    default_base_url: str = "https://api.deepseek.com"
    temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int = 1024
    request_timeout_seconds: float = 90.0
    max_api_retries: int = 5
    # Reference USD per 1M tokens for cost logging (update if provider rates differ)
    input_usd_per_1m: float = 0.27
    output_usd_per_1m: float = 1.10


# Initial seed heuristic shared by all arms (Best Fit priority)
SEED_PRIORITY_CODE: str = '''import numpy as np


def priority(item: float, bins: np.ndarray) -> np.ndarray:
    """Return priority scores for feasible open bins; highest score wins."""
    return -(bins - item)
'''

SEED_FREEFORM_TEXT: str = (
    "Best Fit baseline: score each feasible bin by the negative remaining capacity "
    "after placing the item, so tighter fits receive higher priority and leave "
    "minimal residual space."
)

SEED_STRUCTURED_CARD: str = (
    "Packing rule: Assign priority -(bins - item) to favor the tightest feasible bin.\n"
    "Change from parent: Initial Best Fit seed heuristic (no prior parent).\n"
    "Expected tradeoff: Minimizes immediate residual gap per placement, but may "
    "create fragmented small leftovers that cannot fit future medium-sized items."
)
