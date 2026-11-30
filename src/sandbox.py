"""Isolated sandbox evaluator for candidate bin-priority heuristics.

Provides:
1. Static AST safety check (disallowing file I/O, network, subprocesses, and
   non-deterministic randomness inside candidate heuristics).
2. Process-isolated execution via a persistent worker subprocess with a hard
   wall-clock timeout. If a candidate hangs or crashes, the worker is killed
   and transparently respawned.
3. Exact fixed feasibility checks and tie-breaking via `online_binpack`.
"""

from __future__ import annotations

import ast
import math
import multiprocessing as mp
import time
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.baselines import evaluate_priority_on_dataset
from src.datasets import BinPackingDataset

ALLOWED_IMPORTS = {"numpy", "np", "math"}
FORBIDDEN_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
}
FORBIDDEN_ATTRS = {"__subclasses__", "__bases__", "__globals__", "__builtins__", "__import__"}


@dataclass(frozen=True)
class EvalResult:
    """Outcome of executing a candidate heuristic on a dataset."""

    valid: bool
    score: Optional[float]  # Negative mean bin count (higher is better)
    mean_bins: Optional[float]
    bin_counts: Optional[List[int]]
    error_type: Optional[str]
    error_message: Optional[str]
    eval_time_s: float


def validate_candidate_ast(code: str) -> Tuple[bool, Optional[str]]:
    """Statically inspect candidate Python code for safety and required signature.

    Args:
        code: Candidate Python source containing `def priority(item, bins):`.

    Returns:
        `(is_safe, error_message)` tuple.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    has_priority_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "priority":
            has_priority_fn = True
            if len(node.args.args) < 2:
                return False, "Function `priority` must accept at least 2 arguments: (item, bins)."

        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    return False, f"Disallowed import: '{alias.name}'."

        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in ALLOWED_IMPORTS:
                return False, f"Disallowed import from '{node.module}'."

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Disallowed builtin call: '{node.func.id}'."

        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                return False, f"Disallowed attribute access: '{node.attr}'."
            if node.attr == "random":
                return False, "Stochastic calls (`random`) are disallowed; heuristics must be deterministic."

    if not has_priority_fn:
        return False, "Missing required function definition `def priority(item, bins):`."

    return True, None


def _compile_priority_fn(code: str):
    """Compile candidate code in a restricted namespace and return `priority`."""
    safe_builtins: Dict[str, Any] = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "pow": pow,
        "range": range,
        "round": round,
        "sorted": sorted,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "True": True,
        "False": False,
        "None": None,
        "__import__": _safe_import,
    }
    namespace: Dict[str, Any] = {
        "__builtins__": safe_builtins,
        "np": np,
        "numpy": np,
        "math": math,
    }
    exec(compile(code, "<candidate>", "exec"), namespace)  # noqa: S102
    fn = namespace.get("priority")
    if not callable(fn):
        raise ValueError("`priority` is not callable.")
    return fn


def _safe_import(name: str, globals_dict=None, locals_dict=None, fromlist=(), level=0):
    """Restricted `__import__` permitting only `numpy` and `math`."""
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(f"Import of '{name}' is not allowed in the sandbox.")
    if root in ("numpy", "np"):
        return np
    if root == "math":
        return math
    raise ImportError(f"Import of '{name}' is not allowed in the sandbox.")


def _worker_loop(conn, capacity: int, instances: List[np.ndarray]) -> None:
    """Persistent worker process loop that evaluates candidate code strings."""
    dataset = BinPackingDataset(
        name="worker_dataset",
        capacity=capacity,
        instances=instances,
        instance_names=[str(i) for i in range(len(instances))],
        metadata={},
    )
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg is None:
            break

        code: str = msg
        t0 = time.perf_counter()
        try:
            priority_fn = _compile_priority_fn(code)
            # Quick determinism & smoke check on a tiny synthetic input
            test_bins = np.array([10.0, 25.0, 50.0], dtype=np.float64)
            s1 = np.asarray(priority_fn(10.0, test_bins.copy()), dtype=np.float64)
            s2 = np.asarray(priority_fn(10.0, test_bins.copy()), dtype=np.float64)
            if s1.shape != test_bins.shape or not np.all(np.isfinite(s1)):
                raise ValueError(f"Smoke test failed: invalid output shape {s1.shape} or non-finite values.")
            if not np.array_equal(s1, s2):
                raise ValueError("Candidate priority() is non-deterministic on identical inputs.")

            counts = evaluate_priority_on_dataset(priority_fn, dataset)
            mean_bins = float(np.mean(counts))
            conn.send(
                {
                    "valid": True,
                    "score": -mean_bins,
                    "mean_bins": mean_bins,
                    "bin_counts": counts.tolist(),
                    "error_type": None,
                    "error_message": None,
                    "eval_time_s": time.perf_counter() - t0,
                }
            )
        except Exception as exc:
            err_type = type(exc).__name__
            tb_lines = traceback.format_exception_only(type(exc), exc)
            err_msg = "".join(tb_lines).strip()
            conn.send(
                {
                    "valid": False,
                    "score": None,
                    "mean_bins": None,
                    "bin_counts": None,
                    "error_type": err_type,
                    "error_message": err_msg[:400],
                    "eval_time_s": time.perf_counter() - t0,
                }
            )


class SandboxEvaluator:
    """Process-isolated evaluator with hard timeout and automatic worker recovery."""

    def __init__(self, dataset: BinPackingDataset, timeout_seconds: float = 10.0) -> None:
        self.dataset = dataset
        self.timeout_seconds = timeout_seconds
        self._ctx = mp.get_context("spawn")
        self._proc: Optional[mp.Process] = None
        self._parent_conn = None

    def _ensure_worker(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._stop_worker()
        parent_conn, child_conn = self._ctx.Pipe()
        proc = self._ctx.Process(
            target=_worker_loop,
            args=(child_conn, self.dataset.capacity, self.dataset.instances),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        self._proc = proc
        self._parent_conn = parent_conn

    def _stop_worker(self) -> None:
        if self._parent_conn is not None:
            try:
                self._parent_conn.send(None)
            except Exception:
                pass
            try:
                self._parent_conn.close()
            except Exception:
                pass
            self._parent_conn = None
        if self._proc is not None:
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=2.0)
                if self._proc.is_alive():
                    self._proc.kill()
                    self._proc.join(timeout=1.0)
            self._proc = None

    def evaluate(self, code: str) -> EvalResult:
        """Validate and execute candidate code in the isolated worker process.

        Args:
            code: Candidate Python source string.

        Returns:
            `EvalResult` describing validity, score, bin counts, and any error.
        """
        t0 = time.perf_counter()
        ok, err = validate_candidate_ast(code)
        if not ok:
            err_type = "SyntaxError" if (err or "").startswith("SyntaxError") else "ValidationError"
            return EvalResult(
                valid=False,
                score=None,
                mean_bins=None,
                bin_counts=None,
                error_type=err_type,
                error_message=err,
                eval_time_s=time.perf_counter() - t0,
            )

        self._ensure_worker()
        assert self._parent_conn is not None
        try:
            self._parent_conn.send(code)
            if self._parent_conn.poll(self.timeout_seconds):
                payload = self._parent_conn.recv()
                return EvalResult(**payload)
            # Timeout exceeded: kill worker and respawn on next call
            self._stop_worker()
            return EvalResult(
                valid=False,
                score=None,
                mean_bins=None,
                bin_counts=None,
                error_type="TimeoutError",
                error_message=f"Evaluation exceeded timeout of {self.timeout_seconds:.1f}s.",
                eval_time_s=time.perf_counter() - t0,
            )
        except Exception as exc:
            self._stop_worker()
            return EvalResult(
                valid=False,
                score=None,
                mean_bins=None,
                bin_counts=None,
                error_type="WorkerCrash",
                error_message=f"Worker process crashed: {exc}",
                eval_time_s=time.perf_counter() - t0,
            )

    def close(self) -> None:
        """Terminate the background worker process cleanly."""
        self._stop_worker()

    def __enter__(self) -> "SandboxEvaluator":
        self._ensure_worker()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
