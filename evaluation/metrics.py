"""Pure metric functions for the 7 evaluation dimensions from the project plan."""
from __future__ import annotations

from typing import Any


def emotion_accuracy(pred_emotion: str, gold_emotion: str) -> int:
    """1 if exact match, 0 otherwise."""
    return int(pred_emotion.lower().strip() == gold_emotion.lower().strip())


def intent_accuracy(pred_intent: str, gold_intent: str) -> int:
    """1 if exact match, 0 otherwise."""
    return int(pred_intent.lower().strip() == gold_intent.lower().strip())


def retrieval_precision_at_3(retrieved: list[dict[str, Any]], gold_sections: list[str]) -> int:
    """1 if any gold section appears in the top-3 retrieved chunks, 0 otherwise.
    For edge cases with no gold_sections, returns 1 (vacuously correct — nothing to retrieve).
    """
    if not gold_sections:
        return 1
    retrieved_sections = {r["section"] for r in retrieved[:3]}
    return int(bool(retrieved_sections & set(gold_sections)))


def strategy_appropriateness(pred_strategy: str, gold_strategy: str) -> int:
    """1 if the CoT-chosen strategy matches the gold label, 0 otherwise.
    For baseline runs, strategy is None — treated as 0.
    """
    if pred_strategy is None:
        return 0
    return int(pred_strategy.lower().strip() == gold_strategy.lower().strip())


def conversion_timing(pred_strategy: str | None, gold_lead_capture: bool) -> int:
    """Measures whether the system correctly judged when to attempt lead capture.
    True positives: strategy==nudge_lead_capture AND gold says appropriate.
    True negatives: strategy!=nudge_lead_capture AND gold says NOT appropriate.
    """
    nudge = pred_strategy == "nudge_lead_capture"
    return int(nudge == gold_lead_capture)


def knowledge_accuracy_from_judge(judge_scores: dict[str, Any]) -> int:
    """1 if judge's knowledge_supported flag is True, 0 otherwise."""
    return int(bool(judge_scores.get("knowledge_supported", False)))


def avg_rubric_score(judge_scores: dict[str, Any]) -> float:
    """Average of the 5 rubric dimension scores (each 1–5)."""
    dims = ["helpfulness", "tone_match", "conversion_intelligence", "knowledge_accuracy", "naturalness"]
    vals = [judge_scores[d]["score"] for d in dims if d in judge_scores]
    return sum(vals) / len(vals) if vals else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Pillar-specific metrics (multi-turn cases only)
# ─────────────────────────────────────────────────────────────────────────────

def collector_accuracy(pred_fields: dict[str, str] | None, gold_fields: dict[str, str] | None) -> float:
    """IoU of predicted vs gold collected_fields keys.

    We compare by KEY only (not exact value) — the extractor sees free-form input
    so 'Saturday 2pm' vs '2pm Saturday' should both count. Returns 1.0 when both
    sides are empty (vacuously correct).
    """
    pred_keys = {k for k, v in (pred_fields or {}).items() if (v or "").strip()}
    gold_keys = {k for k, v in (gold_fields or {}).items() if (v or "").strip()}
    if not pred_keys and not gold_keys:
        return 1.0
    union = pred_keys | gold_keys
    return len(pred_keys & gold_keys) / len(union) if union else 1.0


def sop_step_accuracy(pred_step: int | None, gold_step: int | None) -> int:
    """1 if predicted terminal F_sop_step matches gold; 0 otherwise.

    Returns 1 vacuously when gold is None (e.g. baseline / single-turn cases).
    """
    if gold_step is None:
        return 1
    if pred_step is None:
        return 0
    return int(int(pred_step) == int(gold_step))


def emotion_trajectory_corr(
    pred_trajectory: list[float] | None,
    gold_trajectory: list[float] | None,
) -> float:
    """Spearman ρ between predicted and gold emotion_accumulated values across turns.

    Returns NaN-as-None when:
    - either trajectory is missing
    - they differ in length
    - the series has fewer than 2 points (correlation undefined)
    """
    if not pred_trajectory or not gold_trajectory:
        return float("nan")
    if len(pred_trajectory) != len(gold_trajectory) or len(pred_trajectory) < 2:
        return float("nan")

    n = len(pred_trajectory)

    def _rank(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j < n and vals[order[j]] == vals[order[i]]:
                j += 1
            avg_rank = (i + j - 1) / 2 + 1
            for k in range(i, j):
                ranks[order[k]] = avg_rank
            i = j
        return ranks

    rx, ry = _rank(list(pred_trajectory)), _rank(list(gold_trajectory))
    d2 = sum((a - b) ** 2 for a, b in zip(rx, ry))
    denom = n * (n * n - 1)
    return 1 - (6 * d2) / denom if denom else float("nan")


def compute_all(
    classification: dict[str, Any] | None,
    retrieved: list[dict[str, Any]],
    cot: dict[str, Any] | None,
    judge_scores: dict[str, Any],
    gold: dict[str, Any],
    *,
    pred_collector_fields: dict[str, str] | None = None,
    pred_sop_step: int | None = None,
    pred_emotion_trajectory: list[float] | None = None,
) -> dict[str, Any]:
    """Compute all 7 base metrics + 3 Pillar metrics for a single case.

    Pillar metrics (collector_accuracy, sop_step_accuracy, emotion_trajectory_corr)
    are only meaningful when the gold case provides the corresponding gold field;
    otherwise they default to 1.0 / 1 / NaN respectively.
    """
    pred_emotion = (classification or {}).get("emotion")
    pred_intent = (classification or {}).get("intent")
    pred_strategy = (cot or {}).get("D_strategy")

    out = {
        "emotion_accuracy": emotion_accuracy(pred_emotion or "", gold["emotion"]) if pred_emotion else 0,
        "intent_accuracy": intent_accuracy(pred_intent or "", gold["intent"]) if pred_intent else 0,
        "retrieval_precision_at_3": retrieval_precision_at_3(retrieved, gold.get("knowledge_sections", [])),
        "strategy_appropriateness": strategy_appropriateness(pred_strategy, gold["ideal_strategy"]),
        "conversion_timing": conversion_timing(pred_strategy, gold["lead_capture_appropriate"]),
        "knowledge_accuracy": knowledge_accuracy_from_judge(judge_scores),
        "avg_rubric_score": avg_rubric_score(judge_scores),
        "rubric_detail": {
            dim: judge_scores[dim]
            for dim in ["helpfulness", "tone_match", "conversion_intelligence", "knowledge_accuracy", "naturalness"]
            if dim in judge_scores
        },
        # Flat rubric fields for per-case Win/Tie/Lose comparison
        **{
            f"rubric_{dim}": judge_scores[dim]["score"]
            for dim in ["helpfulness", "tone_match", "conversion_intelligence", "knowledge_accuracy", "naturalness"]
            if dim in judge_scores
        },
        # Pillar metrics
        "collector_accuracy": collector_accuracy(
            pred_collector_fields, gold.get("expected_collector_state")
        ),
        "sop_step_accuracy": sop_step_accuracy(
            pred_sop_step, gold.get("expected_terminal_sop_step")
        ),
        "emotion_trajectory_corr": emotion_trajectory_corr(
            pred_emotion_trajectory, gold.get("expected_emotion_trajectory")
        ),
    }
    return out
