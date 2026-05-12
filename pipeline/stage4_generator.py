"""Stage 4 — Response Generation."""
from __future__ import annotations

from typing import Any

from prompts.generator_prompt import build_messages
from utils.llm_client import CallStats, get_client


def generate(
    user_message: str,
    history: list[dict[str, str]] | None,
    classification: dict[str, Any],
    retrieved: list,
    cot: dict[str, Any],
    emotion_accumulated: float | None = None,
    collector: dict | None = None,
) -> tuple[str, CallStats]:
    """Render the final consumer-facing reply guided by the upstream strategy.

    The generator receives session-level state (emotion_accumulated, collector)
    so it can honor the dynamic per-turn constraints from Pillar A and avoid
    re-asking for already-collected fields from Pillar B.
    """
    client = get_client()
    messages = build_messages(
        user_message,
        history,
        classification,
        retrieved,
        cot,
        emotion_accumulated=emotion_accumulated,
        collector=collector,
    )
    text, stats = client.chat(messages, temperature=0.6, max_tokens=300)
    return text.strip(), stats
