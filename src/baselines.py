"""Online bin-packing simulator and deterministic baselines (First Fit, Best Fit).

Feasibility checks and tie-breaking are fixed in `online_binpack`:
- Only currently open bins with `remaining_capacity >= item` are passed to `priority`.
- `np.argmax` breaks ties deterministically in favor of the earliest opened bin.
- If no open bin can accommodate `item`, a new bin of full `capacity` is opened.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np

from src.datasets import BinPackingDataset

PriorityFn = Callable[[float, np.ndarray], np.ndarray]


def online_binpack(items: np.ndarray, capacity: int, priority_fn: PriorityFn) -> int:
    """Simulate online bin packing on a single sequence using a bin-priority heuristic.

    Args:
        items: 1D array of positive item sizes arriving sequentially.
        capacity: Uniform capacity of each bin.
        priority_fn: Callable `(item, feasible_bins) -> scores` where `feasible_bins`
            is a 1D float64 array of remaining capacities of open bins that can fit `item`.

    Returns:
        Total number of bins opened to pack all items.

    Raises:
        ValueError: If `priority_fn` returns invalid shape or non-finite values.
    """
    n = len(items)
    if n == 0:
        return 0

    # Pre-allocate array of open bin remaining capacities for speed.
    bins = np.empty(n, dtype=np.float64)
    num_bins = 0

    for raw_item in items:
        item = float(raw_item)
        if item <= 0 or item > capacity:
            raise ValueError(f"Invalid item size {item} for capacity {capacity}.")

        if num_bins == 0:
            bins[0] = capacity - item
            num_bins = 1
            continue

        open_bins = bins[:num_bins]
        valid_mask = open_bins >= item
        if not np.any(valid_mask):
            bins[num_bins] = capacity - item
            num_bins += 1
            continue

        valid_indices = np.flatnonzero(valid_mask)
        valid_bins = open_bins[valid_indices]

        scores = np.asarray(priority_fn(item, valid_bins), dtype=np.float64)
        if scores.shape != valid_bins.shape:
            raise ValueError(
                f"priority() returned shape {scores.shape}, expected {valid_bins.shape}."
            )
        if not np.all(np.isfinite(scores)):
            raise ValueError("priority() returned NaN or infinite values.")

        # Fixed tie-breaking: np.argmax selects the first occurrence (earliest bin).
        chosen_local = int(np.argmax(scores))
        chosen_bin = valid_indices[chosen_local]
        bins[chosen_bin] -= item

    return num_bins


def first_fit_priority(item: float, bins: np.ndarray) -> np.ndarray:
    """First Fit: strictly prefer the earliest opened feasible bin."""
    return np.arange(len(bins), 0, -1, dtype=np.float64)


def best_fit_priority(item: float, bins: np.ndarray) -> np.ndarray:
    """Best Fit: prefer the feasible bin with minimal remaining capacity after placement."""
    return -(bins - item)


def l1_lower_bound(items: np.ndarray, capacity: int) -> int:
    """Compute the L1 (volume) lower bound ceil(sum(items) / capacity)."""
    return int(np.ceil(np.sum(items, dtype=np.int64) / capacity))


def evaluate_priority_on_dataset(
    priority_fn: PriorityFn,
    dataset: BinPackingDataset,
) -> np.ndarray:
    """Evaluate a priority heuristic on every instance in `dataset`.

    Args:
        priority_fn: Bin-priority function.
        dataset: `BinPackingDataset` to evaluate on.

    Returns:
        1D int32 array of bin counts, one per instance.
    """
    counts = np.empty(len(dataset.instances), dtype=np.int32)
    for i, inst in enumerate(dataset.instances):
        counts[i] = online_binpack(inst, dataset.capacity, priority_fn)
    return counts


def compute_baselines(dataset: BinPackingDataset) -> Dict[str, np.ndarray]:
    """Compute First Fit, Best Fit, and L1 lower bound bin counts for a dataset."""
    return {
        "first_fit": evaluate_priority_on_dataset(first_fit_priority, dataset),
        "best_fit": evaluate_priority_on_dataset(best_fit_priority, dataset),
        "l1_bound": np.array(
            [l1_lower_bound(inst, dataset.capacity) for inst in dataset.instances],
            dtype=np.int32,
        ),
    }


def relative_diff_from_best_fit(bins: Sequence[float] | np.ndarray, bf_bins: Sequence[float] | np.ndarray) -> float:
    """Compute percentage relative difference from Best Fit: 100 * (mean(bins) - mean(bf)) / mean(bf).

    Negative values indicate fewer bins (better) than Best Fit.
    """
    b = np.asarray(bins, dtype=np.float64)
    bf = np.asarray(bf_bins, dtype=np.float64)
    return float(100.0 * (np.mean(b) - np.mean(bf)) / np.mean(bf))
