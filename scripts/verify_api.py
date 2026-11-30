"""Quick 1-call connectivity and model-version check for the DeepSeek API.

Usage:
    python scripts/verify_api.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_client import DeepSeekClient


def main() -> None:
    client = DeepSeekClient()
    print(f"Testing endpoint: {client.base_url}/chat/completions | model={client.model}")
    resp = client.generate(
        system_prompt="You are a concise assistant.",
        user_prompt="Reply with exactly one word: READY",
    )
    print("Connection OK!")
    print(f"  Served model version : {resp.model_version}")
    print(f"  Reply                : {resp.text.strip()!r}")
    print(f"  Tokens (in/out/tot)  : {resp.prompt_tokens} / {resp.completion_tokens} / {resp.total_tokens}")
    print(f"  Latency              : {resp.latency_s:.2f}s")
    print(f"  Thinking disabled    : {client.send_disable_thinking}")


if __name__ == "__main__":
    main()
