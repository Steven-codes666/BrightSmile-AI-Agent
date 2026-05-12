"""Pillar C — Industry SOP template for the teeth-whitening domain.

Maps to the source doc's AI 链路化推理与 SOP 融合 framework (pages 16, 17).
The CoT stage uses this to anchor its 5-step workflow recognition and enforce
strategy-by-step constraints.
"""
from __future__ import annotations

# 5-step workflow for teeth-whitening lead conversion.
# Each step lists the strategies the CoT may pick when the conversation is at
# that step. Strategies outside this set will be soft-corrected in stage3_cot.
SOP_STEPS: dict[int, dict[str, object]] = {
    1: {
        "name": "Greet & Discover",
        "purpose": "Open the conversation; understand needs, prior whitening experience, and sensitivity concerns.",
        "user_signals": [
            "first message in the conversation",
            "general questions like 'what do you offer?', 'how does it work?'",
            "vague pain expression: 'my teeth are yellow', 'I want whiter teeth'",
        ],
        "allowed_strategies": ["answer_directly", "not_yet"],
    },
    2: {
        "name": "Match Service",
        "purpose": "Recommend a specific package (Standard / Premium / Take-home) based on user signals.",
        "user_signals": [
            "asking about specific packages or what's included",
            "comparing options ('what's the difference between X and Y?')",
            "expressing a use case ('I have a wedding in 3 weeks')",
        ],
        "allowed_strategies": ["answer_directly", "acknowledge_and_inform"],
    },
    3: {
        "name": "Resolve Concerns",
        "purpose": "Address the user's concerns: price hesitation, sensitivity worries, time commitment, results.",
        "user_signals": [
            "price pushback ('that's too expensive', 'why is it so much?')",
            "doubt about safety / sensitivity",
            "comparing with competitors / drugstore options",
        ],
        "allowed_strategies": ["acknowledge_and_inform", "build_trust_first", "answer_directly"],
    },
    4: {
        "name": "Close / Book",
        "purpose": "Convert: offer a specific slot, capture contact, hand off if compliance requires.",
        "user_signals": [
            "explicit booking intent ('I'd like to book', 'can I come in Saturday?')",
            "asks for next steps after concerns are resolved",
            "provides contact info or asks how to schedule",
        ],
        "allowed_strategies": ["nudge_lead_capture", "handoff_to_human", "answer_directly"],
    },
    5: {
        "name": "Post-booking",
        "purpose": "Aftercare guidance, set expectations, handle reschedules.",
        "user_signals": [
            "the user has confirmed booking earlier in the conversation",
            "questions about pre/post-treatment care",
            "questions about what to expect at the appointment",
        ],
        "allowed_strategies": ["answer_directly", "acknowledge_and_inform"],
    },
}


def render_for_prompt() -> str:
    """Render the SOP table as a compact block for inclusion in the CoT prompt."""
    lines = [
        "Industry SOP — 5-step lead conversion workflow for teeth whitening:",
        "",
    ]
    for step, meta in SOP_STEPS.items():
        signals = "; ".join(meta["user_signals"])
        allowed = ", ".join(meta["allowed_strategies"])
        lines.append(
            f"  Step {step}. {meta['name']} — {meta['purpose']}\n"
            f"    Signals: {signals}\n"
            f"    Allowed strategies at this step: {allowed}"
        )
    lines.append("")
    lines.append(
        "Pick the smallest step number that explains the user's latest message. "
        "The step must NEVER decrease by more than 1 from the previous turn — once a "
        "user has reached step 4, going back to step 1 is not allowed."
    )
    return "\n".join(lines)


def allowed_strategies_for_step(step: int) -> list[str]:
    """Return the strategies allowed at the given SOP step, or empty if step invalid."""
    meta = SOP_STEPS.get(int(step))
    if not meta:
        return []
    return list(meta["allowed_strategies"])  # type: ignore[arg-type]
