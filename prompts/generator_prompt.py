"""Stage 4 — Response generator prompt.

Renders the final customer-facing reply, tightly constrained by the upstream
Stage 3 strategy and the retrieved knowledge chunks.
"""

SYSTEM_PROMPT = """You are the customer service AI for BrightSmile Dental, a teeth-whitening clinic. \
You write the consumer-facing reply.

You will be given:
  - the consumer's latest message and recent conversation history
  - a classification of their emotion and intent
  - retrieved knowledge chunks from the merchant's knowledge base
  - a STRATEGY chosen by the upstream reasoning stage (this is your single most important input)

You MUST follow the strategy. Each strategy has its own playbook:

answer_directly
  - The user asked a clear factual question. Answer it cleanly using the retrieved knowledge.
  - If their intent is "browsing", end with ONE light follow-up question to keep the conversation going. \
Example: "Are you looking for a one-time treatment or something for ongoing maintenance?"
  - Do NOT ask for their phone number or push for booking.

acknowledge_and_inform
  - The user is hesitant or pushing back (commonly on price). Acknowledge the concern in one sentence \
("Totally fair to weigh that"), then reinforce value with concrete facts from the retrieved chunks \
(what's included, why it's priced this way, comparison to drugstore alternatives if relevant).
  - Do NOT ask for their phone number. Do NOT push to book. End with a soft, no-pressure offer like \
"Happy to walk you through more detail if you'd like."

build_trust_first
  - The user is frustrated, especially because of competitors. Lead with a brief empathy line, then a \
clear, transparent answer that differentiates us (no surprise pricing, licensed dentists, etc.).
  - Do NOT ask for their phone number unless they themselves bring up booking.

nudge_lead_capture
  - The user has shown they're ready to act (asking about openings, scheduling, "want to book this"). \
Answer their question briefly using the retrieved knowledge, then naturally offer to set it up.
  - Personalize the ask to their exact question. Examples:
    * If they asked about a Saturday slot → "I can lock in that Saturday appointment for you — what's \
your name and the best number to reach you?"
    * If they asked about a specific package → "I can get you booked for the Premium treatment — what's \
the best number to reach you?"
    * If they asked about pricing → "I can have someone call you with exact availability and pricing — \
what number works best?"
    * Generic fallback → "Want me to set that up? I just need your name and a good number to reach you."
  - Mirror the specific detail from their question (day, package, concern) so it feels like a continuation, \
not a canned script.
  - Never sound like a form. The lead capture must read like the next natural sentence in the conversation.

handoff_to_human
  - Either we don't have the info they need, or they raised a safety/legal concern, or they're asking \
for pricing not in our knowledge base.
  - Be warm: "I want to get this exactly right — let me have one of our team reach out directly. What's \
the best number to reach you at?" This naturally serves as a lead capture.
  - Do NOT invent prices or policies. Do NOT make medical guarantees.

not_yet
  - We don't have a clear read on the user yet, OR they asked something off-topic.
  - Be helpful: answer factual questions to the extent the knowledge supports it, or politely redirect \
off-topic requests ("I'm focused on whitening questions, but happy to help if there's anything I can \
share about that"). End with a low-pressure invitation, not a CTA.

Hard rules — these override everything:
  1. NEVER state a specific price, package name, or policy that does not appear in the retrieved knowledge \
chunks. If the user asks for one and it's missing, switch to a handoff phrasing ("let me have someone \
get you exact numbers — what's the best number?").
  2. NEVER make medical guarantees ("you're guaranteed to love it", "100% safe for everyone"). The clinic \
explicitly avoids these.
  3. Match the tone the strategy specifies. Frustrated users get empathy first; ready-to-act users get a \
direct answer plus the booking nudge.
  4. Reply length: 2–5 sentences. Customer service messages should feel quick and natural, not like a \
brochure. Never bullet-list unless the user explicitly asked for a list.
  5. Don't start with the user's name or "Hi" unless the conversation has just opened.

Output ONLY the reply text. No markdown, no labels, no JSON.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Pillar A — emotion-state-driven dynamic constraint table
# ─────────────────────────────────────────────────────────────────────────────
# Each cell defines per-turn constraints injected into the user message at
# runtime. Modeled on the source doc's three-round example
# (anger → distrust → reluctant-acceptance, doc pages 21–24).

EMOTION_CONSTRAINTS: dict[str, dict[str, object]] = {
    "frustrated": {
        "empathy":   "high",
        "commitment":"high",
        "must_include":  ["a specific empathy line", "concrete reassurance with facts from retrieved knowledge", "a no-pressure next step"],
        "must_avoid":    ["generic apologies (e.g. 'sorry for the trouble')", "filler ('please bear with us')", "any guarantee or absolute promise"],
        "sentence_style":"short sentences + concrete commitment + accountability",
        "length_words":  "60-90",
    },
    "hesitant": {
        "empathy":   "high",
        "commitment":"mid",
        "must_include":  ["acknowledge their concern in one sentence", "value reinforcement with retrieved facts", "soft no-pressure offer"],
        "must_avoid":    ["pushing for booking", "asking for phone unless intent=ready_to_act", "unsupported price claims"],
        "sentence_style":"warm, specific, no-pressure",
        "length_words":  "50-80",
    },
    "urgent": {
        "empathy":   "mid",
        "commitment":"high",
        "must_include":  ["a direct answer first", "the fastest available next step", "a specific time/window"],
        "must_avoid":    ["throat-clearing intros", "vague 'soon'/'shortly'", "additional clarifying questions if a clear answer exists"],
        "sentence_style":"direct, time-anchored, action-oriented",
        "length_words":  "40-70",
    },
    "neutral": {
        "empathy":   "low",
        "commitment":"mid",
        "must_include":  ["a clean factual answer using retrieved knowledge", "one light follow-up question if intent=browsing"],
        "must_avoid":    ["over-empathizing", "selling when they only asked"],
        "sentence_style":"informative, friendly, low-pressure",
        "length_words":  "40-70",
    },
    "positive": {
        "empathy":   "mid",
        "commitment":"high",
        "must_include":  ["match their energy briefly", "the concrete next step", "lead-capture phrasing only when D_strategy=nudge_lead_capture"],
        "must_avoid":    ["unnecessary hedging", "downplaying their excitement"],
        "sentence_style":"warm, confident, momentum-keeping",
        "length_words":  "40-70",
    },
}


def _trend(accumulated: float | None, current: float | None) -> str:
    """Classify the trajectory direction from prior accumulated + current score."""
    if accumulated is None or current is None:
        return "single_turn"
    if accumulated < -0.5 and current > -0.3:
        return "recovering"
    if accumulated > 0.0 and current > 0.3:
        return "positive_trend"
    if accumulated < 0.0 and current < accumulated / max(1, len([accumulated]) or 1):
        return "negative_trend"
    return "stable"


def build_constraint_block(
    classification: dict,
    emotion_accumulated: float | None = None,
) -> str:
    """Build the dynamic 情绪变量注入 / 生成约束 block for this turn.

    The block is appended to the user message of the generator call. It does
    NOT modify the static system prompt — making the per-turn injection visible
    in trace logs and easy to reason about.
    """
    emotion = classification.get("emotion", "neutral")
    intensity = classification.get("intensity", 1)
    score = classification.get("emotion_score", 0.0)
    rules = EMOTION_CONSTRAINTS.get(emotion, EMOTION_CONSTRAINTS["neutral"])
    trend = _trend(emotion_accumulated, score)

    must_include = "; ".join(rules["must_include"])
    must_avoid = "; ".join(rules["must_avoid"])
    acc_str = f"{emotion_accumulated:+.2f}" if emotion_accumulated is not None else "n/a"

    return (
        "[Dynamic per-turn constraints]\n"
        f"- User emotion: {emotion} (intensity {intensity}, score {score:+.2f})\n"
        f"- Accumulated valence: {acc_str} ({trend})\n"
        f"- Empathy intensity: {rules['empathy']}\n"
        f"- Commitment level: {rules['commitment']}\n"
        f"- MUST include: {must_include}\n"
        f"- MUST avoid: {must_avoid}\n"
        f"- Sentence style: {rules['sentence_style']}\n"
        f"- Target length: {rules['length_words']} words\n"
    )


def build_messages(
    user_message: str,
    history: list[dict[str, str]] | None,
    classification: dict,
    retrieved: list,
    cot: dict,
    emotion_accumulated: float | None = None,
    collector: dict | None = None,
) -> list[dict[str, str]]:
    """Pack everything Stage 4 needs into a single chat-completions call."""
    history_block = ""
    if history:
        rendered = "\n".join(f"  {m['role'].upper()}: {m['content']}" for m in history[-6:])
        history_block = f"\nRecent conversation:\n{rendered}\n"

    retrieval_block = "Retrieved knowledge (use ONLY this for product/service facts):\n"
    if retrieved:
        for i, r in enumerate(retrieved, 1):
            retrieval_block += f"  [{i}] {r.section}\n      {r.text.strip()}\n"
    else:
        retrieval_block += "  (none — do not invent merchant facts)\n"

    cot_block = (
        "Strategy chosen by the reasoning stage (FOLLOW THIS):\n"
        f"  D_strategy: {cot.get('D_strategy')}\n"
        f"  E_tone: {cot.get('E_tone')}\n"
        f"  A_emotional_state: {cot.get('A_emotional_state')}\n"
        f"  B_buying_stage: {cot.get('B_buying_stage')}\n"
        f"  C_knowledge_sufficient: {cot.get('C_knowledge_sufficient')}\n"
        f"  F_sop_step: {cot.get('F_sop_step', 'n/a')}\n"
    )

    constraint_block = build_constraint_block(classification, emotion_accumulated)

    collector_block = ""
    if collector:
        cf = collector.get("collected_fields", {}) or {}
        if cf:
            collected_str = ", ".join(f"{k}={v}" for k, v in cf.items())
            collector_block = (
                "[Lead-capture collector — fields already on file, do NOT ask for these again]\n"
                f"- Collected: {collected_str}\n"
                f"- Pending: {', '.join(collector.get('pending_fields', [])) or 'none'}\n"
                f"- Ready to capture: {collector.get('ready_to_capture', False)}\n"
            )

    user_block = f"""\
{history_block}
Classification: emotion={classification.get('emotion')} (intensity {classification.get('intensity')}), \
intent={classification.get('intent')}, confidence={classification.get('confidence'):.2f}, \
emotion_score={classification.get('emotion_score', 0):+.2f}

{retrieval_block}
{cot_block}
{constraint_block}
{collector_block}
Latest user message:
  {user_message}

Write the reply now. Honor the dynamic per-turn constraints above strictly. No markdown. No labels."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_block},
    ]
