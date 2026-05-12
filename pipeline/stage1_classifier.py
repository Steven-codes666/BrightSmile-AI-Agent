"""Stage 1 — Emotion & Intent Classification."""
from __future__ import annotations

from typing import Any

import config
from prompts.classifier_prompt import build_messages
from utils.llm_client import CallStats, get_client

VALID_EMOTIONS = {"positive", "neutral", "hesitant", "frustrated", "urgent"}
VALID_INTENTS = {"browsing", "comparing", "interested", "ready_to_act"}


def _fallback_score(emotion: str, intensity: int) -> float:
    """Estimate emotion_score from emotion+intensity if the LLM didn't return one."""
    lo, hi = config.EMOTION_VALENCE_TABLE.get(emotion, (-0.1, 0.1))
    # Map intensity 1..5 → fraction 0.2..1.0 of the range from the midpoint outward.
    mid = (lo + hi) / 2
    half_range = (hi - lo) / 2
    factor = 0.2 + (max(1, min(5, intensity)) - 1) * 0.2  # 0.2, 0.4, 0.6, 0.8, 1.0
    # Push toward the negative or positive end depending on which side mid is.
    sign = -1 if mid <= 0 else 1
    return round(mid + sign * half_range * factor, 3)


def _coerce(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate + coerce the model's JSON output into a stable schema."""
    emotion = str(raw.get("emotion", "neutral")).lower().strip()
    if emotion not in VALID_EMOTIONS:
        emotion = "neutral"

    try:
        intensity = int(raw.get("intensity", 1))
    except (TypeError, ValueError):
        intensity = 1
    intensity = max(1, min(5, intensity))

    intent = str(raw.get("intent", "browsing")).lower().strip()
    if intent not in VALID_INTENTS:
        intent = "browsing"

    try:
        confidence = float(raw.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))

    score_raw = raw.get("emotion_score")
    try:
        emotion_score = float(score_raw) if score_raw is not None else _fallback_score(emotion, intensity)
    except (TypeError, ValueError):
        emotion_score = _fallback_score(emotion, intensity)
    emotion_score = max(-1.0, min(1.0, emotion_score))

    return {
        "emotion": emotion,
        "intensity": intensity,
        "intent": intent,
        "confidence": confidence,
        "emotion_score": round(emotion_score, 3),
    }


def classify(
    user_message: str,
    history: list[dict[str, str]] | None = None,
    emotion_history: list[dict] | None = None,
) -> tuple[dict[str, Any], CallStats]:
    """Classify the user's emotional state and buying intent.

    Returns ({"emotion","intensity","intent","confidence","emotion_score"}, call_stats).

    `emotion_history` is the prior session-level emotion trajectory; when supplied
    it lets the model produce a calibrated emotion_score that respects the trend.
    """
    client = get_client()
    messages = build_messages(user_message, history, emotion_history)
    raw, stats = client.chat_json(messages, temperature=0.1, max_tokens=160)
    return _coerce(raw), stats
