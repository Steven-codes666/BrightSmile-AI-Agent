"""Phase 2 smoke test — runs the full 4-stage pipeline AND the baseline on
the project plan §6 example inputs, side by side.

Run from the project root:
    python scripts/smoke_test_phase2.py
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import baseline as baseline_runner
from pipeline import orchestrator
from utils.llm_client import get_client

PLAN_EXAMPLES = [
    "How much is the teeth whitening package? Honestly that seems a bit steep.",
    "Do you have any openings this Saturday afternoon?",
    "What kinds of whitening packages do you offer?",
    "I asked three other clinics and nobody can give me a straight answer on warranty. "
    "What's your refund policy?",
    "Can you help me write my resume?",
]


def _wrap(text: str, indent: str = "    ") -> str:
    return "\n".join(textwrap.fill(line, width=100, initial_indent=indent, subsequent_indent=indent)
                     for line in text.splitlines())


def main() -> None:
    client = get_client()
    print("=" * 100)
    print("Phase 2 smoke test — Full pipeline vs. Baseline")
    print("=" * 100)

    for i, msg in enumerate(PLAN_EXAMPLES, 1):
        print(f"\n[{i}] USER: {msg}")
        print("-" * 100)

        full = orchestrator.run(msg)
        print(f"  FULL  · strategy={full.cot['D_strategy']}  tone={full.cot['E_tone']}  "
              f"latency={full.latency_ms:.0f}ms  cost=${full.cost_usd:.4f}")
        if "overrides_applied" in full.cot:
            print(f"        · overrides: {full.cot['overrides_applied']}")
        print(_wrap(full.response, indent="        "))

        base = baseline_runner.run(msg)
        print(f"\n  BASE  · latency={base.latency_ms:.0f}ms  cost=${base.cost_usd:.4f}")
        print(_wrap(base.response, indent="        "))

    print("\n" + "=" * 100)
    print(f"Total cost this run: ${client.total_cost_usd:.4f}")
    print(f"Total tokens: in={client.total_input_tokens}, out={client.total_output_tokens}")
    print("=" * 100)


if __name__ == "__main__":
    main()
