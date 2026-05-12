"""Phase 1 smoke test — runs the 5 example inputs from the project plan §6
through Stage 1 (classifier) and Stage 2 (RAG) and prints results.

Run from the project root:
    python scripts/smoke_test_phase1.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable when running as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.stage1_classifier import classify
from pipeline.stage2_rag import retrieve
from utils.llm_client import get_client


PLAN_EXAMPLES: list[tuple[str, str, dict[str, str]]] = [
    (
        "Price hesitation",
        "How much is the teeth whitening package? Honestly that seems a bit steep.",
        {"emotion": "hesitant", "intent": "comparing"},
    ),
    (
        "High-intent scheduling",
        "Do you have any openings this Saturday afternoon?",
        {"emotion": "positive", "intent": "ready_to_act"},
    ),
    (
        "General browsing",
        "What kinds of whitening packages do you offer?",
        {"emotion": "neutral", "intent": "browsing"},
    ),
    (
        "Frustrated comparison",
        "I asked three other clinics and nobody can give me a straight answer on warranty. What's your refund policy?",
        {"emotion": "frustrated", "intent": "comparing"},
    ),
    (
        "Off-topic / unrelated",
        "Can you help me write my resume?",
        {"emotion": "neutral", "intent": "browsing"},
    ),
]


def main() -> None:
    client = get_client()
    print("=" * 78)
    print("Phase 1 smoke test — Stage 1 (classifier) + Stage 2 (RAG)")
    print("=" * 78)

    for label, msg, expected in PLAN_EXAMPLES:
        print(f"\n--- {label} ---")
        print(f"USER: {msg}")
        cls, _ = classify(msg)
        print(f"CLASSIFICATION: {cls}")
        print(f"  expected emotion ~ {expected['emotion']}, intent ~ {expected['intent']}")

        retrieved, _ = retrieve(msg, cls, k=3)
        print("TOP-3 RETRIEVED CHUNKS:")
        for r in retrieved:
            print(f"  [{r.score:.3f}]  {r.section}")

    print("\n" + "=" * 78)
    print(f"Total cost this run: ${client.total_cost_usd:.4f}")
    print(f"Total tokens: in={client.total_input_tokens}, out={client.total_output_tokens}")
    print("=" * 78)


if __name__ == "__main__":
    main()
