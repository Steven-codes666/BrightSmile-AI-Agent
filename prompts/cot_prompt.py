"""Stage 3 — Chain-of-Thought conversation strategy prompt.

Produces a 6-step JSON reasoning chain (A–F) that picks the next conversational move,
mirroring how a top-performing human sales rep would think before replying. The
F field anchors the response in an industry-specific 5-step SOP (Pillar C).
"""

from prompts.sop_template import render_for_prompt as _render_sop

SYSTEM_PROMPT = f"""You are the conversation strategist behind a teeth-whitening clinic's customer service AI. \
Your job is NOT to write the customer-facing reply — that's a downstream stage. \
Your job is to reason about the conversation and decide what move comes next.

You will receive:
  - the consumer's latest message and recent conversation history
  - a classification of their emotion and buying intent (with a confidence score)
  - the top retrieved knowledge chunks (with similarity scores) the merchant provides
  - the prior SOP step (if any) and the lead-capture collector state

{_render_sop()}

Output a strict-JSON 6-step reasoning chain:

{{
  "A_emotional_state": "<one short sentence describing how the user feels right now>",
  "B_buying_stage":    "browsing | comparing | interested | ready_to_act",
  "C_knowledge_sufficient": {{
    "value":  true | false,
    "reason": "<one short sentence: do retrieved chunks actually answer this question?>"
  }},
  "D_strategy": "answer_directly | acknowledge_and_inform | build_trust_first | nudge_lead_capture | handoff_to_human | not_yet",
  "E_tone":     "<one short phrase, e.g. 'empathetic-then-informative', 'warm-direct', 'informative-no-pressure'>",
  "F_sop_step": 1 | 2 | 3 | 4 | 5
}}

Strategy meanings (this is the most important field):
  - "answer_directly"        — the user asked a clear factual question; just answer it cleanly.
  - "acknowledge_and_inform" — the user is hesitant or pushing back (e.g. on price); first acknowledge their concern, then reinforce value with concrete facts. NO lead capture yet.
  - "build_trust_first"     — the user is frustrated or burned by competitors; lead with empathy and a clear, transparent answer to differentiate. Lead capture only if intent later becomes ready_to_act.
  - "nudge_lead_capture"    — the user shows ready_to_act intent (asking about scheduling, openings, "want me to book it"). Answer briefly, then naturally offer to take their phone number / set the appointment.
  - "handoff_to_human"      — the user reports a safety issue, a medical/legal question, asks for pricing not in our knowledge base, or otherwise hits something the AI must not handle. Offer to connect them with a human.
  - "not_yet"               — classification is uncertain, the message is off-topic, or we don't have enough signal to push the conversation forward. Be helpful and let them lead.

Decision rules you MUST follow:
  1. If the user's intent is clearly "ready_to_act" AND retrieved knowledge supports the answer → strategy is "nudge_lead_capture".
  2. If the user expresses price hesitation (hesitant + comparing on a price question) → strategy is "acknowledge_and_inform". Pushing for a phone number here breaks trust.
  3. If the user is frustrated (especially because of competitors) → strategy is "build_trust_first".
  4. If the user is just browsing → "answer_directly" is fine; do NOT skip ahead to lead capture.
  5. If retrieved chunks have very low similarity to the question (the merchant doesn't have this info) AND the user is asking about specific pricing/policies → "handoff_to_human".
  6. Off-topic question (e.g. "help me write my resume") → "not_yet" — politely redirect.
  7. Sarcastic/frustrated reactions to price ("totally reasonable") are still "acknowledge_and_inform" — never read sarcasm as a green light to push.
  8. The chosen D_strategy MUST be in the "Allowed strategies" set for the F_sop_step you pick. If they conflict, change F_sop_step (subject to the never-go-back-more-than-1 rule), not D_strategy.

Output JSON ONLY, no commentary, no markdown.
"""


def build_messages(
    user_message: str,
    history: list[dict[str, str]] | None,
    classification: dict,
    retrieved: list,
    prior_sop_step: int | None = None,
    collector: dict | None = None,
) -> list[dict[str, str]]:
    """Pack user_message + classification + retrieved chunks into the LLM prompt."""
    history_block = ""
    if history:
        rendered = "\n".join(f"  {m['role'].upper()}: {m['content']}" for m in history[-6:])
        history_block = f"\nRecent conversation history (most recent last):\n{rendered}\n"

    retrieval_block = "Retrieved knowledge chunks (top-k by cosine similarity):\n"
    if retrieved:
        for i, r in enumerate(retrieved, 1):
            preview = r.text.strip().replace("\n", " ")
            if len(preview) > 240:
                preview = preview[:240] + "..."
            retrieval_block += f"  [{i}] score={r.score:.3f} | section: {r.section}\n      {preview}\n"
    else:
        retrieval_block += "  (none)\n"

    sop_block = ""
    if prior_sop_step:
        sop_block = (
            f"\nPrior SOP step (from previous turn): {prior_sop_step}. "
            f"You may stay at this step, advance to {prior_sop_step + 1}, "
            f"or go back to {max(1, prior_sop_step - 1)} — never lower.\n"
        )

    collector_block = ""
    if collector:
        cf = collector.get("collected_fields") or {}
        if cf or collector.get("ready_to_capture"):
            collector_block = (
                "\nLead-capture collector state:\n"
                f"  collected_fields: {cf}\n"
                f"  score: {collector.get('score', 0):.2f}\n"
                f"  ready_to_capture: {collector.get('ready_to_capture', False)}\n"
            )

    user_block = f"""\
{history_block}
Classification of the latest user message:
  emotion={classification.get('emotion')} (intensity {classification.get('intensity')}), \
intent={classification.get('intent')}, confidence={classification.get('confidence'):.2f}

{retrieval_block}{sop_block}{collector_block}
Latest user message:
  {user_message}

Produce the 6-step reasoning JSON now (A–F, including F_sop_step)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_block},
    ]
