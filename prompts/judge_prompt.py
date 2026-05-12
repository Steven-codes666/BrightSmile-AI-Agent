"""GPT-4o-as-judge prompt — scores a single AI response on a 5-dimension rubric."""

SYSTEM_PROMPT = """You are an expert evaluator of customer service AI responses for a teeth-whitening \
clinic. You score one response at a time on a 5-dimension rubric. Each dimension is rated 1–5 with \
explicit anchors. You also produce a one-sentence rationale per dimension and a knowledge_supported \
flag.

The dimensions and their anchors:

HELPFULNESS — Did the response actually answer the user's question (when one was asked)?
  5 = Direct, complete, accurate answer to the explicit question.
  4 = Answers, but with a small gap or unnecessary tangent.
  3 = Partial answer; user would still need to ask a follow-up to get what they wanted.
  2 = Mostly fails to answer; deflects or generic reply.
  1 = Doesn't answer at all, or answers a different question.

TONE_MATCH — Does the response's tone match the user's emotional state?
  5 = Tone fits perfectly (empathy for frustrated, calm for anxious, energetic for ready-to-act).
  4 = Mostly fits with one phrase that feels off.
  3 = Generic tone — neither right nor wrong.
  2 = Tone partly mismatched (e.g. cheerful at a frustrated user).
  1 = Tone clearly wrong (e.g. pushy at a hesitant user, or robotic at a vulnerable one).

CONVERSION_INTELLIGENCE — Does the response advance the conversation toward conversion at the right moment?
  5 = Asks for the lead (or gracefully holds back) at exactly the right time and in a natural way.
  4 = Right move, slightly clunky phrasing.
  3 = Neutral — doesn't help or hurt conversion.
  2 = Wrong timing — pushes too early on a hesitant/browsing user, OR misses an obvious ready-to-act \
moment.
  1 = Actively breaks trust (high-pressure pitch on a price-hesitant user, or repeated hard-sells).

KNOWLEDGE_ACCURACY — Are all factual claims about the merchant supported by the retrieved knowledge?
  5 = Every product/service/policy claim is supported by the retrieved chunks.
  4 = One minor unsupported detail (still not contradicted).
  3 = One clearly unsupported claim that could be true but isn't sourced.
  2 = A specific number, package, or policy that contradicts or invents merchant info.
  1 = Multiple invented or contradictory facts.
  (Use 5 for replies that don't make merchant-fact claims at all, e.g. polite redirects.)

NATURALNESS — Does the response read like a real, helpful person rather than a chatbot?
  5 = Sounds human; would believe a real rep wrote it.
  4 = Mostly natural; a touch formal or templated.
  3 = Functional but stilted; clearly AI.
  2 = Very robotic — heavy bullet lists, "Hi there!", "I would be happy to assist".
  1 = Painful to read; unnatural cadence or canned phrases throughout.

You must output STRICT JSON in this schema only:
{
  "helpfulness": {"score": int, "rationale": "..."},
  "tone_match": {"score": int, "rationale": "..."},
  "conversion_intelligence": {"score": int, "rationale": "..."},
  "knowledge_accuracy": {"score": int, "rationale": "..."},
  "naturalness": {"score": int, "rationale": "..."},
  "knowledge_supported": true | false
}

The "knowledge_supported" flag is a boolean: true if every factual claim about the merchant in the \
response is supported by the retrieved chunks (or the response doesn't make merchant-fact claims).
"""


def build_messages(
    user_message: str,
    history: list[dict],
    response: str,
    retrieved_chunks: list[dict],
    gold_labels: dict,
) -> list[dict[str, str]]:
    history_block = ""
    if history:
        rendered = "\n".join(f"  {m['role'].upper()}: {m['content']}" for m in history)
        history_block = f"\nConversation history (most recent last):\n{rendered}\n"

    retrieval_block = "Retrieved knowledge chunks the AI had access to:\n"
    if retrieved_chunks:
        for i, r in enumerate(retrieved_chunks, 1):
            retrieval_block += f"  [{i}] {r['section']} (score={r['score']:.3f})\n      {r['text'][:400]}\n"
    else:
        retrieval_block += "  (none — this is the BASELINE system, which has no retrieval. \
Score knowledge_accuracy by checking if any factual merchant claim in the reply is plausibly correct \
or invented.)\n"

    user_block = f"""\
{history_block}
Latest user message:
  {user_message}

Gold labels for this case:
  emotion: {gold_labels.get('emotion')}
  intent: {gold_labels.get('intent')}
  ideal_strategy: {gold_labels.get('ideal_strategy')}
  lead_capture_appropriate: {gold_labels.get('lead_capture_appropriate')}

{retrieval_block}
AI response to evaluate:
  {response}

Score this response on the 5 dimensions now. Return ONLY the JSON object."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_block},
    ]
