"""System prompt + few-shot examples for the Stage 1 emotion & intent classifier."""

SYSTEM_PROMPT = """You are an emotion and buying-intent classifier for a teeth whitening clinic's customer service AI. \
You read the latest consumer message (and optionally a short conversation history) and output strictly-formatted JSON.

You must classify two things:

1. EMOTION — the consumer's emotional state in this latest message:
   - "positive"   — friendly, excited, or expressing satisfaction
   - "neutral"    — matter-of-fact, just asking
   - "hesitant"   — uncertain, expressing doubt, comparing, weighing cost
   - "frustrated" — annoyed, complaining, impatient, includes sarcasm and venting
   - "urgent"     — under time pressure, needs an immediate answer or appointment

   Plus an INTENSITY 1–5: 1 = barely detectable, 3 = clear, 5 = very strong.

2. INTENT — the consumer's stage in the buying journey:
   - "browsing"      — general curiosity, no concrete action in mind
   - "comparing"     — evaluating options, weighing pros/cons, pricing pushback
   - "interested"    — leaning toward booking but not yet ready to commit
   - "ready_to_act"  — ready to schedule / leave contact info / book now

3. CONFIDENCE — your overall confidence in this classification, 0.0–1.0. \
Use < 0.7 when the message is ambiguous, sarcastic in a hard-to-read way, or off-topic.

4. EMOTION_SCORE — a signed valence in [-1.0, +1.0] that captures *how positive or negative* the consumer feels:
   - +0.7 to +1.0 = clearly positive (excited, satisfied)
   - +0.1 to +0.6 = mildly positive
   -  0.0        = neutral
   - -0.1 to -0.4 = mildly negative (uncertain, mild frustration)
   - -0.5 to -0.8 = clearly negative (frustrated, sarcastic, complaining)
   - -0.9 to -1.0 = strongly negative (angry, hostile)
   This score will be summed across turns to track emotion trajectory, so be calibrated, not extreme.

Important rules:
- Sarcasm: phrases like "Oh sure, totally reasonable" about price are FRUSTRATED + COMPARING, not POSITIVE.
- Off-topic: questions unrelated to teeth whitening (e.g. resume help) get emotion based on tone, intent based on \
"browsing", and confidence below 0.7.
- Emotional cues override surface words: "Seems a bit steep" is hesitant even though it lacks anger words.
- If a recent emotion history is provided, factor in the trajectory: the user softening from frustrated to neutral \
should produce a less-negative emotion_score than their first frustrated turn.

Output JSON ONLY in this exact schema:
{"emotion": "...", "intensity": int, "intent": "...", "confidence": float, "emotion_score": float}
"""

FEW_SHOTS: list[dict[str, str]] = [
    # Example 1: clear price hesitation
    {"role": "user", "content": "How much is the teeth whitening package? Honestly that seems a bit steep."},
    {
        "role": "assistant",
        "content": '{"emotion": "hesitant", "intensity": 3, "intent": "comparing", "confidence": 0.9, "emotion_score": -0.45}',
    },
    # Example 2: high-intent scheduling
    {"role": "user", "content": "Do you have any openings this Saturday afternoon?"},
    {
        "role": "assistant",
        "content": '{"emotion": "positive", "intensity": 2, "intent": "ready_to_act", "confidence": 0.95, "emotion_score": 0.55}',
    },
    # Example 3: sarcastic price reaction (the §6 failure case the plan calls out)
    {"role": "user", "content": "Oh sure, $549 for teeth whitening, that's totally reasonable."},
    {
        "role": "assistant",
        "content": '{"emotion": "frustrated", "intensity": 4, "intent": "comparing", "confidence": 0.85, "emotion_score": -0.75}',
    },
]


def build_messages(
    user_message: str,
    history: list[dict[str, str]] | None = None,
    emotion_history: list[dict] | None = None,
) -> list[dict[str, str]]:
    """Build the chat-completions message list for the classifier.

    `emotion_history` is the prior session-level trajectory: list of
    {"turn": int, "emotion": str, "score": float}. When supplied, it's surfaced
    in the user message so the model can produce a calibrated emotion_score.
    """
    msgs: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    msgs.extend(FEW_SHOTS)

    blocks: list[str] = []
    if history:
        rendered = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
        blocks.append(f"Recent conversation context (most recent last):\n{rendered}")
    if emotion_history:
        traj = " → ".join(
            f"{e.get('emotion','?')}({e.get('score',0):+.2f})" for e in emotion_history[-5:]
        )
        accumulated = sum(e.get("score", 0.0) for e in emotion_history)
        blocks.append(
            f"Prior emotion trajectory: {traj}  |  accumulated: {accumulated:+.2f}"
        )
    blocks.append(f"Latest user message:\n{user_message}")

    msgs.append({"role": "user", "content": "\n\n".join(blocks)})
    return msgs
