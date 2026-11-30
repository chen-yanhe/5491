"""Unit and integration tests for Thoughts Augmented FunSearch."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from src.baselines import best_fit_priority, first_fit_priority, online_binpack
from src.config import SearchConfig
from src.database import ProgramsDatabase
from src.datasets import BinPackingDataset, generate_weibull_instances
from src.evaluation import paired_bootstrap_ci
from src.llm_client import MockLLMClient
from src.prompts import parse_llm_response
from src.sandbox import SandboxEvaluator, validate_candidate_ast
from src.search import run_single_search


def test_online_binpack_baselines() -> None:
    # Classic sequence where Best Fit beats First Fit:
    # Cap=10: items [6, 5, 4, 5] -> FF: [6,4], [5,5] = 2; try [7, 5, 3, 2, 5, 8]:
    # Actually test exact tie-breaking and feasibility:
    items = np.array([6, 4, 6, 4, 5, 5], dtype=np.int32)
    assert online_binpack(items, 10, first_fit_priority) == 3
    assert online_binpack(items, 10, best_fit_priority) == 3

    # Sequence where Best Fit (3 bins) beats First Fit (4 bins):
    # Cap=10: [4, 8, 2, 5, 6]
    # FF: bin0=[4,2]=6, bin1=[8], bin2=[5], bin3=[6] -> 4 bins
    # BF: bin0=[4,5]=9, bin1=[8,2]=10, bin2=[6] -> 3 bins
    seq = np.array([4, 8, 2, 5, 6], dtype=np.int32)
    assert online_binpack(seq, 10, first_fit_priority) == 4
    assert online_binpack(seq, 10, best_fit_priority) == 3


def test_weibull_disjoint_and_deterministic() -> None:
    a1 = generate_weibull_instances(5, 100, 100, seed=111)
    a2 = generate_weibull_instances(5, 100, 100, seed=111)
    b1 = generate_weibull_instances(5, 100, 100, seed=222)
    assert all(np.array_equal(x, y) for x, y in zip(a1, a2))
    assert not np.array_equal(a1[0], b1[0])
    assert all(int(x.min()) >= 1 and int(x.max()) <= 100 for x in a1)


def test_ast_safety_and_sandbox() -> None:
    ok, _ = validate_candidate_ast("import numpy as np\ndef priority(item, bins): return -bins")
    assert ok

    bad_os, err = validate_candidate_ast("import os\ndef priority(item, bins): return -bins")
    assert not bad_os and "Disallowed import" in (err or "")

    bad_rng, err = validate_candidate_ast(
        "import numpy as np\ndef priority(item, bins): return np.random.rand(len(bins))"
    )
    assert not bad_rng and "random" in (err or "").lower()

    ds = BinPackingDataset(
        name="tiny",
        capacity=100,
        instances=generate_weibull_instances(3, 50, 100, seed=9),
        instance_names=["0", "1", "2"],
        metadata={},
    )
    with SandboxEvaluator(ds, timeout_seconds=3.0) as ev:
        res = ev.evaluate("import numpy as np\ndef priority(item, bins): return -(bins - item)")
        assert res.valid and res.mean_bins is not None and res.score == -res.mean_bins

        # Timeout test (infinite loop) + worker recovery
        res_to = ev.evaluate("import numpy as np\ndef priority(item, bins):\n while True: pass")
        assert not res_to.valid and res_to.error_type == "TimeoutError"

        res_after = ev.evaluate("import numpy as np\ndef priority(item, bins): return -(bins - item)")
        assert res_after.valid


def test_prompt_parsing_and_word_cap() -> None:
    long_text = " ".join(["word"] * 120)
    raw_b = f"STRATEGY:\n{long_text}\n```python\ndef priority(item, bins):\n    return -bins\n```"
    parsed_b = parse_llm_response("B", raw_b, max_words=80)
    assert parsed_b.code is not None and "def priority" in parsed_b.code
    assert parsed_b.raw_word_count == 120
    assert parsed_b.retained_word_count == 80

    raw_c = (
        "STRATEGY CARD:\n"
        "Packing rule: Penalize small gaps.\n"
        "Change from parent: Added threshold 20.\n"
        "Expected tradeoff: Fewer bins on Weibull, maybe worse on uniform.\n"
        "```python\ndef priority(item, bins):\n    return -bins\n```"
    )
    parsed_c = parse_llm_response("C", raw_c, max_words=80)
    assert parsed_c.has_required_structure
    assert parsed_c.retained_word_count <= 80


def test_database_and_search_resume(tmp_path: Path) -> None:
    ds = BinPackingDataset(
        name="tiny_search",
        capacity=100,
        instances=generate_weibull_instances(5, 80, 100, seed=77),
        instance_names=[str(i) for i in range(5)],
        metadata={},
    )
    cfg1 = replace(SearchConfig(), token_budget=2500, eval_timeout_seconds=5.0)
    client1 = MockLLMClient(arm="C", seed=101)
    s1 = run_single_search("C", 101, ds, client1, cfg=cfg1, output_dir=tmp_path, resume=False, verbose=False)
    assert s1["cumulative_tokens"] >= 2500
    assert s1["total_candidates"] >= 1

    # Resume up to 8000 tokens (enough for client2 to trigger the 7th-call syntax-error repair path)
    cfg2 = replace(SearchConfig(), token_budget=8000, eval_timeout_seconds=5.0)
    client2 = MockLLMClient(arm="C", seed=102)
    s2 = run_single_search("C", 101, ds, client2, cfg=cfg2, output_dir=tmp_path, resume=True, verbose=False)
    assert s2["cumulative_tokens"] >= 5000
    assert s2["total_candidates"] > s1["total_candidates"]
    assert s2["total_repair_calls"] >= 1  # Mock injects syntax error on 7th call


def test_paired_bootstrap_ci() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
    ci = paired_bootstrap_ci(x, y, num_resamples=2000, seed=0)
    assert abs(ci["mean_diff"] - (-1.0)) < 1e-9
    assert abs(ci["ci_low"] - (-1.0)) < 1e-9
    assert abs(ci["ci_high"] - (-1.0)) < 1e-9
