"""FunSearch-style island-based evolutionary program database.

All three experimental arms (A, B, C) share this exact database implementation,
parent selection logic, cluster softmax sampling, code-length preference, and
periodic island reset policy. Each stored candidate keeps its strategy text
(empty for Arm A, free-form for Arm B, structured card for Arm C) paired with
its executable code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class ProgramEntry:
    """Single evaluated candidate stored in the evolutionary archive."""

    entry_id: int
    code: str
    strategy_text: str
    score: float  # Higher is better (-mean_bins)
    mean_bins: float
    rel_diff_bf: float
    step: int
    parent_ids: Tuple[int, ...] = ()


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Numerically stable softmax with fallback to uniform if temperature <= 0."""
    if len(logits) == 0:
        return np.array([], dtype=np.float64)
    if temperature <= 1e-12:
        probs = np.zeros_like(logits, dtype=np.float64)
        probs[int(np.argmax(logits))] = 1.0
        return probs
    scaled = (logits - np.max(logits)) / temperature
    exp_vals = np.exp(np.clip(scaled, -50.0, 0.0))
    total = np.sum(exp_vals)
    if total <= 0.0 or not np.isfinite(total):
        return np.full(len(logits), 1.0 / len(logits), dtype=np.float64)
    return exp_vals / total


class _Island:
    """Single evolutionary island clustering programs by rounded score signature."""

    def __init__(self, temp_init: float, temp_period: int) -> None:
        self.temp_init = temp_init
        self.temp_period = max(1, temp_period)
        self.clusters: Dict[float, List[ProgramEntry]] = {}
        self.num_programs: int = 0
        self.best_entry: Optional[ProgramEntry] = None

    def register(self, entry: ProgramEntry) -> None:
        sig = round(entry.score, 4)
        self.clusters.setdefault(sig, []).append(entry)
        self.num_programs += 1
        if self.best_entry is None or entry.score > self.best_entry.score:
            self.best_entry = entry

    def sample_parents(self, k: int, rng: np.random.Generator) -> List[ProgramEntry]:
        """Sample up to `k` parents via Boltzmann cluster sampling + code-length preference."""
        if not self.clusters:
            return []

        signatures = sorted(self.clusters.keys())
        scores = np.array(signatures, dtype=np.float64)
        period_progress = (self.num_programs % self.temp_period) / self.temp_period
        temperature = self.temp_init * max(0.05, 1.0 - period_progress)
        probs = _softmax(scores, temperature)

        num_to_pick = min(k, len(signatures))
        chosen_indices = rng.choice(len(signatures), size=num_to_pick, replace=False, p=probs)

        parents: List[ProgramEntry] = []
        for idx in chosen_indices:
            cluster_entries = self.clusters[signatures[int(idx)]]
            # Prefer shorter code within the same score cluster (exact FunSearch rule).
            # Strategy text length is intentionally excluded to keep A/B/C selection identical.
            lengths = np.array([len(e.code) for e in cluster_entries], dtype=np.float64)
            norm_len = (lengths - np.min(lengths)) / (np.max(lengths) + 1e-6)
            p_entry = _softmax(-norm_len, temperature=1.0)
            chosen_entry = cluster_entries[int(rng.choice(len(cluster_entries), p=p_entry))]
            parents.append(chosen_entry)

        # Sort ascending by score so the prompt displays improvement trajectory
        parents.sort(key=lambda e: e.score)
        return parents


class ProgramsDatabase:
    """Multi-island archive with periodic reset of underperforming islands."""

    def __init__(
        self,
        num_islands: int = 4,
        cluster_sampling_temp_init: float = 0.1,
        cluster_sampling_temp_period: int = 30_000,
        reset_period_evals: int = 150,
        seed: int = 42,
    ) -> None:
        self.num_islands = num_islands
        self.temp_init = cluster_sampling_temp_init
        self.temp_period = cluster_sampling_temp_period
        self.reset_period_evals = reset_period_evals
        self.rng = np.random.default_rng(seed)
        self.islands: List[_Island] = [
            _Island(cluster_sampling_temp_init, cluster_sampling_temp_period)
            for _ in range(num_islands)
        ]
        self.all_entries: List[ProgramEntry] = []
        self.best_entry: Optional[ProgramEntry] = None
        self._next_id: int = 0
        self._evals_since_reset: int = 0

    def register(
        self,
        code: str,
        strategy_text: str,
        score: float,
        mean_bins: float,
        rel_diff_bf: float,
        step: int,
        island_id: Optional[int] = None,
        parent_ids: Tuple[int, ...] = (),
    ) -> ProgramEntry:
        """Insert a valid evaluated candidate into the target island (or all islands if None)."""
        entry = ProgramEntry(
            entry_id=self._next_id,
            code=code,
            strategy_text=strategy_text,
            score=score,
            mean_bins=mean_bins,
            rel_diff_bf=rel_diff_bf,
            step=step,
            parent_ids=parent_ids,
        )
        self._next_id += 1
        self.all_entries.append(entry)

        if self.best_entry is None or entry.score > self.best_entry.score:
            self.best_entry = entry

        if island_id is None:
            for island in self.islands:
                island.register(entry)
        else:
            self.islands[island_id].register(entry)
            self._evals_since_reset += 1
            if self.reset_period_evals > 0 and self._evals_since_reset >= self.reset_period_evals:
                self._reset_weak_islands()
                self._evals_since_reset = 0

        return entry

    def sample_prompt_parents(self, k: int = 2) -> Tuple[int, List[ProgramEntry]]:
        """Choose an island uniformly at random and sample `k` parent programs from it."""
        island_id = int(self.rng.integers(0, self.num_islands))
        parents = self.islands[island_id].sample_parents(k, self.rng)
        return island_id, parents

    def _reset_weak_islands(self) -> None:
        """Reset the weaker half of islands using the best program from surviving islands."""
        if self.num_islands < 2:
            return
        best_scores = np.array(
            [
                isl.best_entry.score if isl.best_entry is not None else -1e9
                for isl in self.islands
            ],
            dtype=np.float64,
        )
        # Small tie-breaking noise
        order = np.argsort(best_scores + self.rng.normal(0.0, 1e-6, size=self.num_islands))
        half = self.num_islands // 2
        weak_ids = order[:half]
        strong_ids = order[half:]

        for weak_id in weak_ids:
            donor_id = int(self.rng.choice(strong_ids))
            donor_best = self.islands[donor_id].best_entry
            new_island = _Island(self.temp_init, self.temp_period)
            if donor_best is not None:
                new_island.register(donor_best)
            self.islands[int(weak_id)] = new_island
