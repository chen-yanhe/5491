"""DeepSeek API client with token accounting, retries, and offline mock support.

Reads credentials strictly from environment variables (`DEEPSEEK_API_KEY`,
`DEEPSEEK_BASE_URL`, `DEEPSEEK_MODEL`) or a local `.env` file. Never hardcodes
or logs secret keys.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import requests
from dotenv import load_dotenv

from src.config import ModelConfig


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from a single LLM completion call."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model_version: str
    latency_s: float
    estimated_cost_usd: float


class BaseLLMClient:
    """Abstract interface for LLM completion providers."""

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        raise NotImplementedError


class DeepSeekClient(BaseLLMClient):
    """Official DeepSeek OpenAI-compatible HTTP client with thinking mode disabled."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        cfg: ModelConfig = ModelConfig(),
        send_disable_thinking: bool = True,
    ) -> None:
        load_dotenv()
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError(
                "DEEPSEEK_API_KEY is not set. Set it in your environment or .env file."
            )
        self.base_url = (
            base_url or os.environ.get("DEEPSEEK_BASE_URL", cfg.default_base_url)
        ).rstrip("/")
        self.model = model or os.environ.get("DEEPSEEK_MODEL", cfg.default_model)
        self.cfg = cfg
        self.send_disable_thinking = send_disable_thinking
        self._session = requests.Session()

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.cfg.input_usd_per_1m / 1_000_000.0
            + completion_tokens * self.cfg.output_usd_per_1m / 1_000_000.0
        )

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Send a chat completion request with exponential-backoff retry."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "max_tokens": self.cfg.max_tokens,
        }
        if self.send_disable_thinking:
            payload["thinking"] = {"type": "disabled"}

        last_err: Optional[Exception] = None
        for attempt in range(self.cfg.max_api_retries):
            t0 = time.perf_counter()
            try:
                resp = self._session.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.cfg.request_timeout_seconds,
                )
                # Gracefully drop `thinking` parameter if endpoint rejects unknown field
                if resp.status_code == 400 and "thinking" in payload and "thinking" in resp.text.lower():
                    payload.pop("thinking", None)
                    self.send_disable_thinking = False
                    continue

                if resp.status_code in (429, 500, 502, 503, 504):
                    backoff = min(30.0, 2.0 ** attempt)
                    time.sleep(backoff)
                    continue

                resp.raise_for_status()
                data = resp.json()
                latency_s = time.perf_counter() - t0

                text = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage", {})
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
                total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))
                model_version = str(data.get("model", self.model))

                return LLMResponse(
                    text=text,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    model_version=model_version,
                    latency_s=latency_s,
                    estimated_cost_usd=self._estimate_cost(prompt_tokens, completion_tokens),
                )
            except Exception as exc:
                last_err = exc
                backoff = min(30.0, 2.0 ** attempt)
                time.sleep(backoff)

        raise RuntimeError(f"DeepSeek API request failed after {self.cfg.max_api_retries} retries: {last_err}")


class MockLLMClient(BaseLLMClient):
    """Deterministic offline mock LLM for unit tests and pipeline verification.

    Generates valid (and occasionally intentionally buggy to test repair)
    online bin-packing priority heuristics formatted according to Arm A, B, or C.
    """

    def __init__(self, arm: str = "A", seed: int = 0) -> None:
        self.arm = arm
        self.rng = np.random.default_rng(seed)
        self.call_count = 0

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.call_count += 1
        is_repair = "failed during isolated evaluation" in user_prompt

        # Inject a deliberate syntax error every 7th generation call to test repair path
        if not is_repair and self.call_count % 7 == 0:
            code = "import numpy as np\ndef priority(item, bins):\n    return -(bins - item"
        else:
            alpha = float(self.rng.uniform(0.05, 0.45))
            beta = float(self.rng.uniform(0.01, 0.20))
            thresh = float(self.rng.uniform(10.0, 35.0))
            code = (
                "import numpy as np\n\n"
                "def priority(item: float, bins: np.ndarray) -> np.ndarray:\n"
                "    rem = bins - item\n"
                f"    penalty = np.where((rem > 0) & (rem < {thresh:.2f}), {alpha:.4f} * ({thresh:.2f} - rem), 0.0)\n"
                f"    return -rem - penalty + {beta:.4f} * np.log1p(bins)\n"
            )

        if is_repair or self.arm == "A":
            text = f"```python\n{code}```"
        elif self.arm == "B":
            text = (
                "STRATEGY:\n"
                "Extend Best Fit by penalizing tiny awkward residual gaps below a threshold while "
                "mildly rewarding fuller bins to preserve room for medium items.\n\n"
                f"```python\n{code}```"
            )
        else:
            text = (
                "STRATEGY CARD:\n"
                "Packing rule: Score feasible bins by negative residual minus a linear penalty for small awkward leftovers.\n"
                "Change from parent: Tuned residual penalty threshold and log-capacity bonus weight.\n"
                "Expected tradeoff: Reduces fragmented tiny gaps on Weibull streams, though aggressive penalties may open extra bins early.\n\n"
                f"```python\n{code}```"
            )

        # Approximate token counts (~4 chars/token)
        prompt_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        completion_tokens = max(1, len(text) // 4)
        total_tokens = prompt_tokens + completion_tokens
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model_version="mock-deepseek-flash",
            latency_s=0.005,
            estimated_cost_usd=0.0,
        )
