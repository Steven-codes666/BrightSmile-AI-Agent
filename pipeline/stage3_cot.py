"""Stage 3 — Chain-of-Thought conversation strategy.

Wraps the LLM call with explicit safety overrides drawn from §7 of the project plan:
- low classification confidence -> not_yet (don't act on uncertain reads)
- safety/medical/legal triggers -> handoff_to_human
- low retrieval confidence on a price question -> handoff_to_human
- already-nudged guard (Pillar B follow-up improvement)
- collector readiness override (Pillar B)
- SOP-step compatibility check (Pillar C)
"""
from __future__ import annotations

import re
from typing import Any

import config
from prompts.cot_prompt import build_messages
from prompts.sop_template import allowed_strategies_for_step
from utils.llm_client import CallStats, get_client

VALID_STRATEGIES = {
    "answer_directly",
    "acknowledge_and_inform",
    "build_trust_first",
    "nudge_lead_capture",
    "handoff_to_human",
    "not_yet",
}
VALID_STAGES = {"browsing", "comparing", "interested", "ready_to_act"}

# Phrases the assistant uses when it has already asked for the user's contact info.
_LEAD_CAPTURE_PHRASES = [
    "phone number",
    "name and number",
    "reach you",
    "call you",
    "reserve that",
    "book that",
    "leave your number",
    "your number",
    "contact you",
    "get you scheduled",
    "lock in that",
    "best number",
]


def _already_nudged(history: list[dict[str, str]] | None) -> bool:
    """Return True if the assistant has already asked for contact info in recent turns."""
    if not history:
        return False
    recent_assistant = [
        m["content"].lower()
        for m in history[-6:]
        if m.get("role") == "assistant"
    ]
    return any(
        any(phrase in msg for phrase in _LEAD_CAPTURE_PHRASES)
        for msg in recent_assistant
    )

# Keywords that should trigger a hard handoff regardless of LLM output.
_SAFETY_PATTERNS = [
    r"\b(allergic reaction|hives|swelling|bleeding|severe pain|emergency|breathing)\b",
    r"\b(lawsuit|sue|sued|legal action|attorney)\b",
    r"\b(refund my last visit|file a complaint|report you)\b",
    r"\bpregnant\b|\bbreastfeeding\b|\bchemotherapy\b",
]
_PRICE_QUESTION_PATTERNS = [
    r"\bhow much\b",
    r"\bcost\b",
    r"\bprice\b",
    r"\bcharge\b",
    r"\$\s?\d",
    r"\bdiscount\b",
    r"\bdeal\b",
]


def _hits(patterns: list[str], text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in patterns)


def _coerce(raw: dict[str, Any], prior_sop_step: int | None = None) -> dict[str, Any]:
    """Validate + coerce the LLM's JSON output into a stable schema."""
    A = str(raw.get("A_emotional_state", "")).strip() or "Not stated."

    B = str(raw.get("B_buying_stage", "browsing")).lower().strip()
    if B not in VALID_STAGES:
        B = "browsing"

    C_in = raw.get("C_knowledge_sufficient")
    if isinstance(C_in, dict):
        C_value = bool(C_in.get("value", False))
        C_reason = str(C_in.get("reason", "")).strip()
    elif isinstance(C_in, bool):
        C_value, C_reason = C_in, ""
    else:
        C_value, C_reason = False, "unspecified"

    D = str(raw.get("D_strategy", "answer_directly")).lower().strip()
    if D not in VALID_STRATEGIES:
        D = "answer_directly"

    E = str(raw.get("E_tone", "informative")).strip() or "informative"

    # Pillar C — F_sop_step ∈ {1..5}; never decrease by more than 1 from prior turn.
    try:
        F = int(raw.get("F_sop_step", prior_sop_step or 1))
    except (TypeError, ValueError):
        F = prior_sop_step or 1
    F = max(1, min(5, F))
    if prior_sop_step is not None:
        F = max(F, prior_sop_step - 1)

    return {
        "A_emotional_state": A,
        "B_buying_stage": B,
        "C_knowledge_sufficient": {"value": C_value, "reason": C_reason},
        "D_strategy": D,
        "E_tone": E,
        "F_sop_step": F,
    }


def _apply_overrides(
    cot: dict[str, Any],
    user_message: str,
    classification: dict[str, Any],
    retrieved: list,
    history: list[dict[str, str]] | None = None,
    collector: dict | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Apply safety/risk overrides on top of the LLM's strategy. Returns (cot, override_notes)."""
    notes: list[str] = []

    # Override 1: safety/legal/medical-distress triggers -> handoff
    if _hits(_SAFETY_PATTERNS, user_message):
        cot["D_strategy"] = "handoff_to_human"
        cot["E_tone"] = "calm-empathetic"
        notes.append("safety/medical/legal pattern detected -> handoff_to_human")

    # Override 2: low classification confidence -> not_yet (unless we already escalated)
    if classification.get("confidence", 1.0) < config.CLASSIFICATION_LOW_CONFIDENCE:
        if cot["D_strategy"] != "handoff_to_human":
            cot["D_strategy"] = "not_yet"
            notes.append(
                f"classification confidence {classification.get('confidence'):.2f} "
                f"< {config.CLASSIFICATION_LOW_CONFIDENCE} -> not_yet"
            )

    # Override 3: price question + low retrieval -> handoff (don't risk hallucinating prices)
    # Exception: if the user is expressing price concern (hesitant/frustrated), that's
    # acknowledge_and_inform territory — don't escalate what is really an objection.
    is_price_q = _hits(_PRICE_QUESTION_PATTERNS, user_message)
    top_score = max((r.score for r in retrieved), default=0.0) if retrieved else 0.0
    is_price_concern = classification.get("emotion") in {"hesitant", "frustrated"}
    if is_price_q and top_score < config.RETRIEVAL_LOW_CONFIDENCE and not is_price_concern:
        cot["D_strategy"] = "handoff_to_human"
        notes.append(
            f"price question with low retrieval (top score {top_score:.2f}) -> handoff_to_human"
        )

    # Override 4: already asked for lead in recent turns -> don't ask again
    if cot["D_strategy"] == "nudge_lead_capture" and _already_nudged(history):
        cot["D_strategy"] = "answer_directly"
        notes.append("lead capture already attempted in recent turns -> answer_directly")

    # Override 5 (Pillar B): collector readiness drives nudge timing.
    if collector:
        score = float(collector.get("score") or 0.0)
        ready = bool(collector.get("ready_to_capture") or False)
        # 5a: enough fields collected → nudge to close, but only when CoT is passive (not_yet).
        # If CoT already chose a specific response strategy (answer_directly, acknowledge_and_inform,
        # build_trust_first), respect that — the model has a specific conversational reason to answer
        # before capturing. Forcing nudge here causes premature lead capture (MT02/MT03).
        if ready and cot["D_strategy"] == "not_yet":
            cot["D_strategy"] = "nudge_lead_capture"
            notes.append(f"collector ready (score {score:.2f}), CoT was passive -> nudge_lead_capture")
        # 5b: very little context yet → don't nudge prematurely
        if score < 0.20 and cot["D_strategy"] == "nudge_lead_capture":
            cot["D_strategy"] = "acknowledge_and_inform"
            notes.append(
                f"premature nudge (collector score {score:.2f} < 0.20) -> acknowledge_and_inform"
            )

    # Override 6 (Pillar C): SOP-step ↔ strategy compatibility.
    step = cot.get("F_sop_step")
    allowed = allowed_strategies_for_step(step) if step else []
    # Safety strategies always escape SOP gating
    if allowed and cot["D_strategy"] not in {"handoff_to_human", "not_yet"} \
            and cot["D_strategy"] not in allowed:
        original = cot["D_strategy"]
        cot["D_strategy"] = allowed[0]
        notes.append(
            f"strategy '{original}' not allowed at SOP step {step}; "
            f"adjusted to '{allowed[0]}' (allowed: {allowed})"
        )

    return cot, notes


def decide_strategy(
    user_message: str,
    history: list[dict[str, str]] | None,
    classification: dict[str, Any],
    retrieved: list,
    prior_sop_step: int | None = None,
    collector: dict | None = None,
) -> tuple[dict[str, Any], CallStats]:
    """Run CoT strategy + apply safety overrides. Returns (strategy_dict, call_stats)."""
    client = get_client()
    messages = build_messages(
        user_message, history, classification, retrieved,
        prior_sop_step=prior_sop_step, collector=collector,
    )
    raw, stats = client.chat_json(messages, temperature=0.2, max_tokens=300)
    cot = _coerce(raw, prior_sop_step=prior_sop_step)
    cot, override_notes = _apply_overrides(
        cot, user_message, classification, retrieved, history, collector=collector,
    )
    if override_notes:
        cot["overrides_applied"] = override_notes
    return cot, stats
