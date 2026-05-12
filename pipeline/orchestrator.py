"""Pipeline orchestrator — runs all 4 stages and returns a uniform PipelineTrace.

Now threads session-level state across turns to support:
- Pillar A: emotion_history + emotion_accumulated
- Pillar B: Collector (lead-capture state machine)
- Pillar C: prior_sop_step
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from pipeline.collector import Collector, collector_from_dict, extract_fields
from pipeline.stage1_classifier import classify
from pipeline.stage2_rag import RetrievedChunk, retrieve
from pipeline.stage3_cot import decide_strategy
from pipeline.stage4_generator import generate
from utils.llm_client import get_client
from utils.logger import log_conversation


@dataclass
class PipelineTrace:
    mode: str  # "full" or "baseline"
    user_message: str
    response: str
    classification: dict[str, Any] | None = None
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    cot: dict[str, Any] | None = None
    # Pillar A — multi-turn emotion
    emotion_history: list[dict[str, Any]] = field(default_factory=list)
    emotion_accumulated: float = 0.0
    # Pillar B — collector
    collector: dict[str, Any] | None = None
    extracted_fields: dict[str, str] | None = None
    # Pillar C — SOP step
    sop_step: int | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_session_state(
    session_state: dict[str, Any] | None,
) -> tuple[list[dict], float, Collector, int | None]:
    """Rehydrate (or initialize) session-level state from a caller dict."""
    s = session_state or {}
    emotion_history = list(s.get("emotion_history") or [])
    emotion_accumulated = float(s.get("emotion_accumulated") or 0.0)
    collector = collector_from_dict(s.get("collector"))
    prior_sop_step = s.get("prior_sop_step")
    return emotion_history, emotion_accumulated, collector, prior_sop_step


def run(
    user_message: str,
    history: list[dict[str, str]] | None = None,
    session_state: dict[str, Any] | None = None,
) -> PipelineTrace:
    """Run the full 4-stage pipeline and update session state.

    Stage 1 (classify) and Stage 2 (embed + FAISS) run in parallel.
    Pillar B's field extractor also runs in the same parallel pool — it's an
    independent LLM call that only needs the user message + history.
    """
    client = get_client()
    cost_before = client.total_cost_usd
    t0 = time.time()

    emotion_history, emotion_accumulated, collector, prior_sop_step = _build_session_state(session_state)

    # Stages 1, 2 and the field extractor are I/O-bound — run together.
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_cls = pool.submit(classify, user_message, history, emotion_history)
        f_ret = pool.submit(retrieve, user_message, None)
        f_ext = pool.submit(extract_fields, user_message, history)
        classification, _ = f_cls.result()
        retrieved, _ = f_ret.result()
        extracted, _ = f_ext.result()

    # Pillar B — merge extracted fields into the collector before Stage 3.
    collector.merge(extracted)
    collector_dict = collector.to_dict()

    # Stage 3 — CoT strategy with SOP awareness and collector-driven overrides.
    cot, _ = decide_strategy(
        user_message, history, classification, retrieved,
        prior_sop_step=prior_sop_step, collector=collector_dict,
    )

    # Pillar A — append this turn's emotion to history; recompute accumulated.
    turn_idx = len(emotion_history) + 1
    emotion_history.append({
        "turn": turn_idx,
        "emotion": classification.get("emotion"),
        "score": classification.get("emotion_score", 0.0),
    })
    emotion_accumulated = round(
        sum(e.get("score", 0.0) for e in emotion_history), 3
    )

    # Stage 4 — generate, with the dynamic constraint block keyed off accumulated valence.
    response, _ = generate(
        user_message, history, classification, retrieved, cot,
        emotion_accumulated=emotion_accumulated,
        collector=collector_dict,
    )

    latency_ms = (time.time() - t0) * 1000
    cost = client.total_cost_usd - cost_before
    sop_step = cot.get("F_sop_step")

    trace = PipelineTrace(
        mode="full",
        user_message=user_message,
        response=response,
        classification=classification,
        retrieved=[
            {"id": r.id, "section": r.section, "score": r.score, "text": r.text}
            for r in retrieved
        ],
        cot=cot,
        emotion_history=emotion_history,
        emotion_accumulated=emotion_accumulated,
        collector=collector_dict,
        extracted_fields=extracted,
        sop_step=sop_step,
        latency_ms=latency_ms,
        cost_usd=cost,
    )
    log_conversation(trace.to_dict())

    # Mutate caller's session_state in place so the next turn picks up where this one left off.
    if session_state is not None:
        session_state["emotion_history"] = emotion_history
        session_state["emotion_accumulated"] = emotion_accumulated
        session_state["collector"] = collector_dict
        session_state["prior_sop_step"] = sop_step

    return trace
