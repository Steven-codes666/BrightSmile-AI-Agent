"""Prompt-only baseline — what a merchant gets if they plug a generic chatbot
into their chat widget without any engineering. No emotion detection, no RAG,
no CoT, no conversation-stage awareness.
"""
from __future__ import annotations

import time

from pipeline.orchestrator import PipelineTrace
from utils.llm_client import get_client
from utils.logger import log_conversation

BASELINE_SYSTEM_PROMPT = (
    "You are a helpful customer service assistant for a teeth whitening clinic. "
    "Answer the user's question."
)


def run(user_message: str, history: list[dict[str, str]] | None = None) -> PipelineTrace:
    """Run the baseline: a single chat-completions call, no upstream stages."""
    client = get_client()
    cost_before = client.total_cost_usd
    t0 = time.time()

    messages: list[dict[str, str]] = [{"role": "system", "content": BASELINE_SYSTEM_PROMPT}]
    if history:
        messages.extend(history[-6:])
    messages.append({"role": "user", "content": user_message})

    response, _ = client.chat(messages, temperature=0.6, max_tokens=300)

    latency_ms = (time.time() - t0) * 1000
    cost = client.total_cost_usd - cost_before

    trace = PipelineTrace(
        mode="baseline",
        user_message=user_message,
        response=response.strip(),
        classification=None,
        retrieved=[],
        cot=None,
        latency_ms=latency_ms,
        cost_usd=cost,
    )
    log_conversation(trace.to_dict())
    return trace
