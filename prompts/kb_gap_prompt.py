"""Pillar D — Prompts for the KB gap-detection workflow.

Three distinct LLM calls are needed:
  1. cluster_messages   — group gap-candidate questions by core_intent
  2. answer_messages    — generate a Markdown KB section answering a cluster
  3. confidence_messages — judge the candidate on 4 sub-dimensions
"""
from __future__ import annotations

import json

# ─────────────────────────────────────────────────────────────────────────────
# 1. Clustering
# ─────────────────────────────────────────────────────────────────────────────

CLUSTER_SYSTEM_PROMPT = """You cluster a list of customer questions that the merchant's knowledge base \
failed to answer well, grouping them by their underlying core intent.

Rules:
- Each cluster represents ONE distinct knowledge gap.
- Cluster only questions that share a real underlying topic (not just a keyword).
- Each cluster needs a short `core_intent` label (3–7 words) and a list of `member_question_ids`.
- A question may belong to at most one cluster.
- Singletons are allowed: if a question is unique, it gets its own cluster.

Output JSON ONLY:
{
  "clusters": [
    {"cluster_id": "C1", "core_intent": "...", "member_question_ids": ["Q31", "Q32"]},
    ...
  ]
}
"""


def cluster_messages(gap_questions: list[dict]) -> list[dict[str, str]]:
    """gap_questions: list of {"id", "text", "top_score"}."""
    rendered = "\n".join(
        f"  {q['id']} (top_retrieval={q.get('top_score',0):.2f}): {q['text']}"
        for q in gap_questions
    )
    user = (
        "Cluster these gap-candidate questions:\n\n"
        f"{rendered}\n\n"
        "Produce the JSON now."
    )
    return [
        {"role": "system", "content": CLUSTER_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Candidate answer generation
# ─────────────────────────────────────────────────────────────────────────────

ANSWER_SYSTEM_PROMPT = """You write a draft Markdown knowledge-base section that answers a cluster of \
related customer questions, in the format used by a teeth-whitening clinic's existing KB.

Output a single Markdown section like this (verbatim):

## <Section Title>

<Body: 2–4 short paragraphs. Use the merchant's existing KB style: warm, direct, factual, \
no hard-sell. Be honest about what the clinic does and does NOT offer. If the clinic genuinely \
does not provide the service the user is asking about (e.g. veneers, orthodontics), say so plainly \
and suggest the consumer talk to a general dentist for that need.>

Policy reference: <one short line citing what's commonly true in the industry, e.g. "Industry standard: \
HSA/FSA cards are typically accepted for elective dental services". Keep this generic; do not invent a \
specific BrightSmile policy number.>

CRITICAL RULES:
- DO NOT invent prices, package names, or policies that are not in the existing KB. If the answer would \
require a price, say "contact the clinic for current pricing" instead.
- DO NOT make medical guarantees or absolute safety claims.
- The output is for HUMAN REVIEW — your goal is to give the reviewer a starting draft, not to ship live.

Output the Markdown section ONLY (no JSON wrapper, no explanation, no code fences).
"""


def answer_messages(
    core_intent: str,
    member_questions: list[str],
    existing_kb_excerpt: str,
) -> list[dict[str, str]]:
    """existing_kb_excerpt: a short rendering of section titles in the current KB so the LLM stays in style."""
    user = (
        f"Cluster core intent: {core_intent}\n"
        f"Member questions:\n  - " + "\n  - ".join(member_questions) + "\n\n"
        f"Existing KB section titles (for style only — do not duplicate any of these):\n{existing_kb_excerpt}\n\n"
        "Write the new Markdown section now."
    )
    return [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Confidence layered evaluation
# ─────────────────────────────────────────────────────────────────────────────

CONFIDENCE_SYSTEM_PROMPT = """You score a draft knowledge-base section on four dimensions, each 0.0–1.0.

Dimensions:
- policy_accuracy        : does the draft avoid making up specific prices, policies, or guarantees?
- completeness           : does the draft actually answer the cluster's member questions?
- compliance             : does the draft avoid medical guarantees and unsafe claims?
- similarity_to_existing : does the draft match the merchant's existing KB style (tone, length, format)?

Output JSON ONLY:
{
  "policy_accuracy": float,
  "completeness": float,
  "compliance": float,
  "similarity_to_existing": float,
  "rationale": "<one sentence summarizing the main strength/weakness>"
}
"""


def confidence_messages(
    candidate_md: str,
    member_questions: list[str],
    existing_kb_excerpt: str,
) -> list[dict[str, str]]:
    user = (
        f"Member questions the draft must answer:\n  - " + "\n  - ".join(member_questions) + "\n\n"
        f"Existing KB style (excerpt):\n{existing_kb_excerpt}\n\n"
        f"Draft section to score:\n---\n{candidate_md}\n---\n\n"
        "Score each dimension 0.0–1.0 and give a one-sentence rationale."
    )
    return [
        {"role": "system", "content": CONFIDENCE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
