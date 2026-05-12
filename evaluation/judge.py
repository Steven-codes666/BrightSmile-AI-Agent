"""GPT-4o-as-judge wrapper with simple retry logic."""
from __future__ import annotations

import time
from typing import Any

import config
from prompts.judge_prompt import build_messages
from utils.llm_client import get_client

_DIMS = ["helpfulness", "tone_match", "conversion_intelligence", "knowledge_accuracy", "naturalness"]


def _coerce(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and coerce the judge's JSON output."""
    result: dict[str, Any] = {}
    for dim in _DIMS:
        entry = raw.get(dim, {})
        if isinstance(entry, dict):
            try:
                score = int(entry.get("score", 3))
            except (TypeError, ValueError):
                score = 3
            score = max(1, min(5, score))
            rationale = str(entry.get("rationale", "")).strip()
        else:
            score, rationale = 3, ""
        result[dim] = {"score": score, "rationale": rationale}

    result["knowledge_supported"] = bool(raw.get("knowledge_supported", False))
    return result


def score_response(
    user_message: str,
    history: list[dict[str, Any]],
    response: str,
    retrieved_chunks: list[dict[str, Any]],
    gold_labels: dict[str, Any],
    *,
    retries: int = 2,
    retry_delay: float = 3.0,
) -> dict[str, Any]:
    """Call GPT-4o to score one response. Retries on parse errors."""
    client = get_client()
    messages = build_messages(user_message, history, response, retrieved_chunks, gold_labels)

    for attempt in range(retries + 1):
        raw, _ = client.chat_json(
            messages,
            model=config.JUDGE_MODEL,
            temperature=0.0,
            max_tokens=800,
        )
        if "_parse_error" not in raw:
            return _coerce(raw)
        if attempt < retries:
            time.sleep(retry_delay)

    # Fallback: neutral scores
    return {dim: {"score": 3, "rationale": "parse error"} for dim in _DIMS} | {
        "knowledge_supported": False
    }
