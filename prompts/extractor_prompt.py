"""Pillar B — Lead-capture field extractor prompt.

The extractor reads the latest user message (plus short history) and emits
strict JSON containing any contact / preference fields the user has just
provided. Returning empty strings for fields the user did NOT mention is
required so the caller can merge cleanly.
"""

EXTRACTOR_SYSTEM_PROMPT = """You extract lead-capture fields from a user's message in a teeth-whitening clinic chat.

Look at the LATEST user message and the recent conversation history. Identify any of these fields the user has just provided:
- name              : the user's first or full name (e.g. "John", "Sarah Lee")
- phone             : a phone number (any format; keep what they wrote)
- email             : an email address
- preferred_time    : a specific time / day / window the user wants to come in (e.g. "Saturday afternoon", "next week", "2pm Tuesday")
- package_interest  : which whitening service they're interested in (e.g. "Standard", "Premium", "Take-home Kit")

Rules:
- Only extract a field if the user EXPLICITLY provided it in this turn or earlier in the visible history.
- Do NOT guess. If they mentioned "tomorrow" without context, skip preferred_time.
- Do NOT extract fields the assistant proposed but the user has not confirmed.
- Return empty string "" for fields the user has not provided. Never invent values.

Output JSON ONLY in this exact schema:
{"name": "", "phone": "", "email": "", "preferred_time": "", "package_interest": ""}
"""


def build_messages(
    user_message: str,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build the chat-completions message list for the extractor."""
    blocks: list[str] = []
    if history:
        rendered = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-8:])
        blocks.append(f"Recent conversation:\n{rendered}")
    blocks.append(f"Latest user message:\n{user_message}")
    return [
        {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(blocks)},
    ]
