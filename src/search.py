"""Main search controller with strict token-budget accounting and resume support.

Runs one `(arm, seed)` evolutionary search under a fixed total token budget
(counting all input, output, and repair tokens), logs every candidate attempt
and repair event to JSONL, and supports lossless checkpoint/resume.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.baselines import compute_baselines, relative_diff_from_best_fit
from src.config import (
    RUNS_DIR,
    SEED_FREEFORM_TEXT,
    SEED_PRIORITY_CODE,
    SEED_STRUCTURED_CARD,
    SearchConfig,
)
from src.database import ProgramsDatabase
from src.datasets import BinPackingDataset
from src.llm_client import BaseLLMClient
from src.prompts import (
    SYSTEM_PROMPT,
    build_generation_prompt,
    build_repair_prompt,
    extract_python_code,
    parse_llm_response,
)
from src.sandbox import SandboxEvaluator


def _code_hash(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]


def _seed_strategy_text(arm: str) -> str:
    if arm == "A":
        return ""
    if arm == "B":
        return SEED_FREEFORM_TEXT
    if arm == "C":
        return SEED_STRUCTURED_CARD
    raise ValueError(f"Unknown arm: {arm!r}")


def run_single_search(
    arm: str,
    seed: int,
    search_dataset: BinPackingDataset,
    llm_client: BaseLLMClient,
    cfg: SearchConfig = SearchConfig(),
    output_dir: Path = RUNS_DIR,
    resume: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute one controlled search run for `(arm, seed)` up to `cfg.token_budget`.

    Args:
        arm: Experimental arm (`"A"`, `"B"`, or `"C"`).
        seed: Random seed controlling database parent sampling and island resets.
        search_dataset: Disjoint search split (`weibull_search`).
        llm_client: LLM provider (`DeepSeekClient` or `MockLLMClient`).
        cfg: Shared `SearchConfig` (budget, islands, repair attempts, word cap).
        output_dir: Directory where JSONL logs and run summary JSON are written.
        resume: If True and an existing JSONL log is found, replay it and continue.
        verbose: Whether to print periodic progress updates.

    Returns:
        Summary dictionary for the completed run.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / f"arm_{arm}_seed_{seed}.jsonl"
    summary_path = output_dir / f"arm_{arm}_seed_{seed}.summary.json"

    baselines = compute_baselines(search_dataset)
    bf_bins = baselines["best_fit"]
    bf_mean = float(np.mean(bf_bins))
    ff_mean = float(np.mean(baselines["first_fit"]))

    db = ProgramsDatabase(
        num_islands=cfg.num_islands,
        cluster_sampling_temp_init=cfg.cluster_sampling_temp_init,
        cluster_sampling_temp_period=cfg.cluster_sampling_temp_period,
        reset_period_evals=cfg.reset_period_evals,
        seed=seed,
    )

    cumulative_tokens = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_repair_tokens = 0
    total_cost_usd = 0.0
    total_llm_calls = 0
    total_repair_calls = 0
    step = 0
    valid_first_try = 0
    valid_after_repair = 0
    failed_candidates = 0
    model_versions: set[str] = set()
    elapsed_prior_s = 0.0

    with SandboxEvaluator(search_dataset, timeout_seconds=cfg.eval_timeout_seconds) as evaluator:
        # Evaluate and register the shared seed program across all islands
        seed_eval = evaluator.evaluate(SEED_PRIORITY_CODE)
        if not seed_eval.valid or seed_eval.score is None or seed_eval.mean_bins is None:
            raise RuntimeError(f"Seed program failed evaluation: {seed_eval.error_message}")
        seed_rel_bf = relative_diff_from_best_fit(seed_eval.bin_counts, bf_bins)
        db.register(
            code=SEED_PRIORITY_CODE,
            strategy_text=_seed_strategy_text(arm),
            score=seed_eval.score,
            mean_bins=seed_eval.mean_bins,
            rel_diff_bf=seed_rel_bf,
            step=0,
            island_id=None,
            parent_ids=(),
        )

        # Replay existing JSONL log if resuming
        if resume and log_path.exists():
            with log_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    step = max(step, int(rec["step"]))
                    cumulative_tokens = int(rec["cumulative_tokens"])
                    total_prompt_tokens += int(rec["prompt_tokens"])
                    total_completion_tokens += int(rec["completion_tokens"])
                    total_repair_tokens += int(rec["repair_tokens"])
                    total_cost_usd += float(rec["cost_usd"])
                    total_llm_calls += 1 + int(rec["repair_attempts_used"])
                    total_repair_calls += int(rec["repair_attempts_used"])
                    elapsed_prior_s += float(rec["step_elapsed_s"])
                    if rec.get("model_version"):
                        model_versions.add(str(rec["model_version"]))

                    if rec["valid"]:
                        if rec["repair_attempts_used"] == 0:
                            valid_first_try += 1
                        else:
                            valid_after_repair += 1
                        db.register(
                            code=rec["code"],
                            strategy_text=rec["strategy_text"],
                            score=float(rec["score"]),
                            mean_bins=float(rec["mean_bins"]),
                            rel_diff_bf=float(rec["rel_diff_bf"]),
                            step=int(rec["step"]),
                            island_id=int(rec["island_id"]),
                            parent_ids=tuple(rec["parent_ids"]),
                        )
                    else:
                        failed_candidates += 1
            if verbose:
                print(
                    f"[Arm {arm} | Seed {seed}] Resumed at step={step}, "
                    f"tokens={cumulative_tokens}/{cfg.token_budget}, "
                    f"best_rel_bf={db.best_entry.rel_diff_bf:+.3f}%"
                )
        elif log_path.exists():
            log_path.unlink()

        run_start = time.perf_counter()
        with log_path.open("a", encoding="utf-8") as log_f:
            while cumulative_tokens < cfg.token_budget:
                step += 1
                step_t0 = time.perf_counter()

                island_id, parents = db.sample_prompt_parents(k=cfg.parents_per_prompt)
                parent_ids = [p.entry_id for p in parents]
                user_prompt = build_generation_prompt(
                    arm=arm,
                    parents=parents,
                    capacity=search_dataset.capacity,
                    max_words=cfg.max_words_strategy,
                )

                # Primary generation call
                llm_resp = llm_client.generate(SYSTEM_PROMPT, user_prompt)
                total_llm_calls += 1
                model_versions.add(llm_resp.model_version)

                step_prompt_tokens = llm_resp.prompt_tokens
                step_completion_tokens = llm_resp.completion_tokens
                step_repair_tokens = 0
                step_cost_usd = llm_resp.estimated_cost_usd
                cumulative_tokens += llm_resp.total_tokens

                parsed = parse_llm_response(arm, llm_resp.text, max_words=cfg.max_words_strategy)
                candidate_code = parsed.code
                repair_attempts_used = 0

                if candidate_code is None:
                    eval_res_valid = False
                    eval_score = None
                    eval_mean_bins = None
                    eval_rel_bf = None
                    error_type = "ParseError"
                    error_message = "No Python code block containing `priority` found in LLM output."
                    eval_time_s = 0.0
                else:
                    eval_res = evaluator.evaluate(candidate_code)
                    eval_res_valid = eval_res.valid
                    eval_score = eval_res.score
                    eval_mean_bins = eval_res.mean_bins
                    eval_rel_bf = (
                        relative_diff_from_best_fit(eval_res.bin_counts, bf_bins)
                        if eval_res.valid and eval_res.bin_counts is not None
                        else None
                    )
                    error_type = eval_res.error_type
                    error_message = eval_res.error_message
                    eval_time_s = eval_res.eval_time_s

                # Shared repair loop (only if budget remains)
                while (
                    not eval_res_valid
                    and candidate_code is not None
                    and repair_attempts_used < cfg.max_repair_attempts
                    and cumulative_tokens < cfg.token_budget
                ):
                    repair_attempts_used += 1
                    total_repair_calls += 1
                    total_llm_calls += 1
                    rep_prompt = build_repair_prompt(
                        failed_code=candidate_code,
                        error_type=error_type or "Error",
                        error_message=error_message or "Unknown error",
                    )
                    rep_resp = llm_client.generate(SYSTEM_PROMPT, rep_prompt)
                    model_versions.add(rep_resp.model_version)
                    step_repair_tokens += rep_resp.total_tokens
                    step_cost_usd += rep_resp.estimated_cost_usd
                    cumulative_tokens += rep_resp.total_tokens

                    fixed_code = extract_python_code(rep_resp.text)
                    if fixed_code is None:
                        error_type = "RepairParseError"
                        error_message = "Repair output did not contain a valid Python code block."
                        continue

                    candidate_code = fixed_code
                    eval_res = evaluator.evaluate(candidate_code)
                    eval_time_s += eval_res.eval_time_s
                    eval_res_valid = eval_res.valid
                    eval_score = eval_res.score
                    eval_mean_bins = eval_res.mean_bins
                    eval_rel_bf = (
                        relative_diff_from_best_fit(eval_res.bin_counts, bf_bins)
                        if eval_res.valid and eval_res.bin_counts is not None
                        else None
                    )
                    error_type = eval_res.error_type
                    error_message = eval_res.error_message

                total_prompt_tokens += step_prompt_tokens
                total_completion_tokens += step_completion_tokens
                total_repair_tokens += step_repair_tokens
                total_cost_usd += step_cost_usd

                entry_id: Optional[int] = None
                if eval_res_valid and eval_score is not None and eval_mean_bins is not None and eval_rel_bf is not None:
                    if repair_attempts_used == 0:
                        valid_first_try += 1
                    else:
                        valid_after_repair += 1
                    entry = db.register(
                        code=candidate_code or "",
                        strategy_text=parsed.strategy_text,
                        score=eval_score,
                        mean_bins=eval_mean_bins,
                        rel_diff_bf=eval_rel_bf,
                        step=step,
                        island_id=island_id,
                        parent_ids=tuple(parent_ids),
                    )
                    entry_id = entry.entry_id
                else:
                    failed_candidates += 1

                step_elapsed = time.perf_counter() - step_t0
                record = {
                    "arm": arm,
                    "seed": seed,
                    "step": step,
                    "island_id": island_id,
                    "parent_ids": parent_ids,
                    "entry_id": entry_id,
                    "model_version": llm_resp.model_version,
                    "prompt_tokens": step_prompt_tokens,
                    "completion_tokens": step_completion_tokens,
                    "repair_tokens": step_repair_tokens,
                    "step_total_tokens": step_prompt_tokens + step_completion_tokens + step_repair_tokens,
                    "cumulative_tokens": cumulative_tokens,
                    "cost_usd": round(step_cost_usd, 6),
                    "llm_latency_s": round(llm_resp.latency_s, 4),
                    "eval_time_s": round(eval_time_s, 4),
                    "step_elapsed_s": round(step_elapsed, 4),
                    "repair_attempts_used": repair_attempts_used,
                    "valid": eval_res_valid,
                    "score": eval_score,
                    "mean_bins": eval_mean_bins,
                    "rel_diff_bf": eval_rel_bf,
                    "best_so_far_rel_bf": db.best_entry.rel_diff_bf if db.best_entry else None,
                    "error_type": error_type,
                    "error_message": error_message,
                    "raw_word_count": parsed.raw_word_count,
                    "retained_word_count": parsed.retained_word_count,
                    "has_required_structure": parsed.has_required_structure,
                    "code_hash": _code_hash(candidate_code) if candidate_code else None,
                    "strategy_text": parsed.strategy_text,
                    "code": candidate_code,
                }
                log_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                log_f.flush()

                if verbose and (step == 1 or step % 10 == 0 or cumulative_tokens >= cfg.token_budget):
                    best_rel = db.best_entry.rel_diff_bf if db.best_entry else 0.0
                    print(
                        f"[Arm {arm} | Seed {seed}] step={step:03d} | "
                        f"tokens={cumulative_tokens:6d}/{cfg.token_budget} | "
                        f"valid={valid_first_try + valid_after_repair}/{step} | "
                        f"best_search_vs_BF={best_rel:+.3f}%"
                    )

        total_elapsed_s = elapsed_prior_s + (time.perf_counter() - run_start)

    total_candidates = step
    total_valid = valid_first_try + valid_after_repair
    summary = {
        "arm": arm,
        "seed": seed,
        "token_budget": cfg.token_budget,
        "cumulative_tokens": cumulative_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_repair_tokens": total_repair_tokens,
        "total_llm_calls": total_llm_calls,
        "total_repair_calls": total_repair_calls,
        "total_candidates": total_candidates,
        "valid_first_try": valid_first_try,
        "valid_after_repair": valid_after_repair,
        "failed_candidates": failed_candidates,
        "valid_rate": (total_valid / total_candidates) if total_candidates else 0.0,
        "first_try_valid_rate": (valid_first_try / total_candidates) if total_candidates else 0.0,
        "total_cost_usd": round(total_cost_usd, 6),
        "elapsed_seconds": round(total_elapsed_s, 2),
        "model_versions": sorted(model_versions),
        "search_bf_mean_bins": bf_mean,
        "search_ff_mean_bins": ff_mean,
        "best_search_mean_bins": db.best_entry.mean_bins if db.best_entry else None,
        "best_search_rel_diff_bf": db.best_entry.rel_diff_bf if db.best_entry else None,
        "best_search_step": db.best_entry.step if db.best_entry else None,
        "log_path": str(log_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
