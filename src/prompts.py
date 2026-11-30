"""Frozen prompts and response parsers for Arms A, B, and C.

- Arm A: Code-only FunSearch-style generation.
- Arm B: Code + free-form strategy description (<= 80 words).
- Arm C: Code + structured strategy card (<= 80 words: Packing rule,
         Change from parent, Expected tradeoff).

All arms share the same problem description, parent metrics display, code
interface specification, and repair prompt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from src.database import ProgramEntry

SYSTEM_PROMPT = (
    "You are an expert algorithm designer optimizing deterministic heuristics "
    "for 1D online bin packing. Items arrive one by one and must be placed "
    "irrevocably into an open bin with sufficient remaining capacity, or a new "
    "bin if none fits. Lower average bin count is better. Write clean, fast, "
    "vectorized NumPy code with no randomness or I/O."
)

COMMON_TASK_SPEC = """Task: Implement `def priority(item: float, bins: np.ndarray) -> np.ndarray:`
- `item`: positive float, size of the arriving item.
- `bins`: 1D float64 NumPy array of remaining capacities of currently open bins that can fit `item` (every entry satisfies `bins >= item`).
- Return: 1D float64 NumPy array of the same shape as `bins` containing finite priority scores. The bin with the highest score (first index on ties) is chosen.
- Allowed imports: `numpy as np` and `math` only. Must be deterministic and fast."""


@dataclass(frozen=True)
class ParsedResponse:
    """Structured result of parsing an LLM generation output."""

    code: Optional[str]
    strategy_text: str
    raw_word_count: int
    retained_word_count: int
    has_required_structure: bool


def _format_parent_block(arm: str, idx: int, parent: ProgramEntry) -> str:
    """Format one parent candidate identically across arms, adding strategy text for B/C."""
    header = (
        f"--- Parent v{idx} (search mean bins: {parent.mean_bins:.3f}, "
        f"diff vs Best Fit: {parent.rel_diff_bf:+.3f}%) ---"
    )
    parts = [header]
    if arm == "B" and parent.strategy_text:
        parts.append(f"STRATEGY:\n{parent.strategy_text}")
    elif arm == "C" and parent.strategy_text:
        parts.append(f"STRATEGY CARD:\n{parent.strategy_text}")
    parts.append(f"```python\n{parent.code.strip()}\n```")
    return "\n".join(parts)


def build_generation_prompt(
    arm: str,
    parents: List[ProgramEntry],
    capacity: int,
    max_words: int = 80,
) -> str:
    """Build the user prompt for generating the next candidate heuristic.

    Args:
        arm: Experimental arm (`"A"`, `"B"`, or `"C"`).
        parents: Parent programs sorted in ascending order of fitness.
        capacity: Bin capacity of the search dataset (e.g., 100).
        max_words: Word limit for strategy text in Arms B and C (default 80).

    Returns:
        Formatted user prompt string.
    """
    parent_blocks = "\n\n".join(
        _format_parent_block(arm, i, p) for i, p in enumerate(parents)
    )
    base = (
        f"{COMMON_TASK_SPEC}\n"
        f"Bin capacity for this benchmark is {capacity}.\n\n"
        f"Below are previously evaluated parent heuristics (ordered from lower to higher performance):\n\n"
        f"{parent_blocks}\n\n"
    )

    if arm == "A":
        instructions = (
            "Propose a new, improved `priority(item, bins)` function that uses fewer bins than the parents.\n"
            "Output ONLY a single ```python ... ``` code block defining `priority(item, bins)` "
            "(including `import numpy as np`). Do not include any prose or explanation."
        )
    elif arm == "B":
        instructions = (
            "Propose a new, improved `priority(item, bins)` function that uses fewer bins than the parents.\n"
            f"First write a short free-form strategy description of AT MOST {max_words} words under the heading "
            "`STRATEGY:` explaining your heuristic idea. You may cite the supplied parent results, but any "
            "predicted benefit of your new heuristic should be framed as a hypothesis.\n"
            "Then output a single ```python ... ``` code block defining `priority(item, bins)` "
            "(including `import numpy as np`)."
        )
    elif arm == "C":
        instructions = (
            "Propose a new, improved `priority(item, bins)` function that uses fewer bins than the parents.\n"
            f"First write a structured strategy card of AT MOST {max_words} words TOTAL under the heading "
            "`STRATEGY CARD:` using these exact three fields:\n"
            "Packing rule: <concise rule implemented by priority(item, bins)>\n"
            "Change from parent: <specific modification relative to the strongest parent>\n"
            "Expected tradeoff: <hypothesized benefit and potential failure mode; you may cite supplied parent results>\n"
            "Then output a single ```python ... ``` code block defining `priority(item, bins)` "
            "(including `import numpy as np`)."
        )
    else:
        raise ValueError(f"Unknown arm: {arm!r}. Expected 'A', 'B', or 'C'.")

    return base + instructions


def build_repair_prompt(failed_code: str, error_type: str, error_message: str) -> str:
    """Build the shared repair prompt when a candidate fails validation or execution."""
    return (
        f"{COMMON_TASK_SPEC}\n\n"
        f"The following candidate heuristic failed during isolated evaluation:\n"
        f"```python\n{failed_code.strip()}\n```\n\n"
        f"Error ({error_type}): {error_message}\n\n"
        f"Fix the bug while preserving the intended packing logic. "
        f"Output ONLY a single corrected ```python ... ``` code block defining `priority(item, bins)`."
    )


def extract_python_code(text: str) -> Optional[str]:
    """Extract the Python code block containing `def priority` from an LLM response."""
    # Prefer fenced ```python blocks
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for block in fenced:
        if "def priority" in block:
            code = block.strip()
            if "import numpy" not in code:
                code = "import numpy as np\n\n" + code
            return code
    if fenced:
        code = fenced[-1].strip()
        if "import numpy" not in code:
            code = "import numpy as np\n\n" + code
        return code

    # Fallback: locate `def priority` directly if fences were omitted
    match = re.search(r"(?:import numpy[^\n]*\n+)?def priority\b.*", text, flags=re.DOTALL)
    if match:
        code = match.group(0).strip()
        if "import numpy" not in code:
            code = "import numpy as np\n\n" + code
        return code
    return None


def _truncate_words(text: str, max_words: int) -> Tuple[str, int, int]:
    """Enforce the shared word cap cleanly while preserving line breaks where possible."""
    tokens = text.split()
    raw_count = len(tokens)
    if raw_count <= max_words:
        return text.strip(), raw_count, raw_count

    # Preserve line structure up to `max_words` words
    kept_lines: List[str] = []
    remaining = max_words
    for line in text.splitlines():
        words = line.split()
        if not words:
            continue
        if len(words) <= remaining:
            kept_lines.append(" ".join(words))
            remaining -= len(words)
        else:
            kept_lines.append(" ".join(words[:remaining]))
            remaining = 0
        if remaining == 0:
            break
    retained = "\n".join(kept_lines).strip()
    return retained, raw_count, len(retained.split())


def _extract_pre_code_text(text: str) -> str:
    """Return text preceding the first code fence (or empty if none)."""
    fence_idx = text.find("```")
    if fence_idx != -1:
        return text[:fence_idx].strip()
    def_idx = text.find("def priority")
    if def_idx != -1:
        return text[:def_idx].strip()
    return ""


def parse_llm_response(arm: str, text: str, max_words: int = 80) -> ParsedResponse:
    """Parse code and strategy description/card from raw LLM output.

    Args:
        arm: `"A"`, `"B"`, or `"C"`.
        text: Raw assistant message string.
        max_words: Shared word limit for Arms B and C (default 80).

    Returns:
        `ParsedResponse` containing extracted code, retained strategy text,
        word counts, and structural compliance flag.
    """
    code = extract_python_code(text)
    if arm == "A":
        return ParsedResponse(
            code=code,
            strategy_text="",
            raw_word_count=0,
            retained_word_count=0,
            has_required_structure=True,
        )

    pre_text = _extract_pre_code_text(text)
    if arm == "B":
        # Strip optional `STRATEGY:` heading
        cleaned = re.sub(r"^\s*(?:#+\s*)?STRATEGY\s*:\s*", "", pre_text, flags=re.IGNORECASE).strip()
        retained, raw_wc, ret_wc = _truncate_words(cleaned, max_words)
        return ParsedResponse(
            code=code,
            strategy_text=retained,
            raw_word_count=raw_wc,
            retained_word_count=ret_wc,
            has_required_structure=bool(retained),
        )

    if arm == "C":
        cleaned = re.sub(
            r"^\s*(?:#+\s*)?STRATEGY\s+CARD\s*:\s*", "", pre_text, flags=re.IGNORECASE
        ).strip()
        # Check presence of the 3 required structured fields
        has_rule = bool(re.search(r"packing\s+rule\s*:", cleaned, flags=re.IGNORECASE))
        has_change = bool(re.search(r"change\s+from\s+parent\s*:", cleaned, flags=re.IGNORECASE))
        has_tradeoff = bool(re.search(r"expected\s+tradeoff\s*:", cleaned, flags=re.IGNORECASE))
        retained, raw_wc, ret_wc = _truncate_words(cleaned, max_words)
        return ParsedResponse(
            code=code,
            strategy_text=retained,
            raw_word_count=raw_wc,
            retained_word_count=ret_wc,
            has_required_structure=(has_rule and has_change and has_tradeoff),
        )

    raise ValueError(f"Unknown arm: {arm!r}")
