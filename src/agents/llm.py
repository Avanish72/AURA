"""Optional LLM access. AURA's statistics and ML never depend on it."""
from __future__ import annotations

import os
from typing import Callable


def get_llm() -> Callable[[str], str] | None:
    key = os.getenv("LLM_API_KEY")
    if not key:
        return None
    try:
        import anthropic
    except ImportError:
        return None
    client = anthropic.Anthropic(api_key=key)
    model = os.getenv("LLM_MODEL", "claude-sonnet-4-6")

    def complete(prompt: str) -> str:
        r = client.messages.create(model=model, max_tokens=300, messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")

    return complete
