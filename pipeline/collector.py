"""Pillar B — Structured lead-capture collector.

Maps to the source doc's 智能留资优化 (pages 19–21). Tracks which contact
fields have been collected, computes a weighted readiness score, and exposes
a `ready_to_capture` flag the CoT stage uses to decide when to nudge.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import config
from prompts.extractor_prompt import build_messages
from utils.llm_client import CallStats, get_client

# Weighted importance of each field for the readiness score. Phone is the
# real ask in this domain; the other fields are nice-to-have signal.
FIELD_WEIGHTS: dict[str, float] = {
    "phone": 0.50,
    "name": 0.20,
    "preferred_time": 0.20,
    "package_interest": 0.10,
    "email": 0.0,  # tracked but not weighted; phone is primary
}
ALL_FIELDS: list[str] = list(FIELD_WEIGHTS.keys())


@dataclass
class Collector:
    """In-memory state of the lead-capture progress for one conversation."""

    conversation_id: str = "default"
    collected_fields: dict[str, str] = field(default_factory=dict)
    pending_fields: list[str] = field(default_factory=lambda: list(ALL_FIELDS))
    score: float = 0.0
    ready_to_capture: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def merge(self, extracted: dict[str, str]) -> None:
        """Merge newly extracted fields, recompute score + readiness."""
        for key, val in (extracted or {}).items():
            if key not in FIELD_WEIGHTS:
                continue
            v = (val or "").strip()
            if v and not self.collected_fields.get(key):
                self.collected_fields[key] = v
        self.pending_fields = [f for f in ALL_FIELDS if not self.collected_fields.get(f)]
        self.score = round(
            sum(weight for fld, weight in FIELD_WEIGHTS.items() if self.collected_fields.get(fld)),
            3,
        )
        self.ready_to_capture = self.score >= config.COLLECTOR_READY_THRESHOLD


def extract_fields(
    user_message: str,
    history: list[dict[str, str]] | None = None,
) -> tuple[dict[str, str], CallStats]:
    """Run the LLM extractor on the latest user turn. Returns (fields_dict, stats).

    Returns at most one value per field; empty strings are filtered out by Collector.merge().
    """
    client = get_client()
    messages = build_messages(user_message, history)
    raw, stats = client.chat_json(messages, temperature=0.0, max_tokens=200)
    cleaned = {k: str(raw.get(k, "") or "").strip() for k in ALL_FIELDS}
    return cleaned, stats


def collector_from_dict(d: dict[str, Any] | None) -> Collector:
    """Rehydrate a Collector from a previously serialized dict (e.g. session state)."""
    if not d:
        return Collector()
    return Collector(
        conversation_id=d.get("conversation_id", "default"),
        collected_fields=dict(d.get("collected_fields") or {}),
        pending_fields=list(d.get("pending_fields") or list(ALL_FIELDS)),
        score=float(d.get("score") or 0.0),
        ready_to_capture=bool(d.get("ready_to_capture") or False),
    )
