"""Thin wrapper around the OpenAI SDK with cost + latency tracking.

Supports two backends controlled by config.USE_LOCAL_MODEL:
  False (default) — OpenAI API (gpt-4o-mini pipeline, gpt-4o judge)
  True            — Ollama local model via OpenAI-compatible endpoint
                    Embeddings and judge always use OpenAI regardless.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

import config

load_dotenv()

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any]:
    """Parse JSON from model output; fall back to regex extraction for local models."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_RE.search(text)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
        return {"_raw": text, "_parse_error": True}


@dataclass
class CallStats:
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float


@dataclass
class LLMClient:
    """Single client used across the pipeline so cost/latency tracking is global."""

    client: OpenAI = field(default_factory=lambda: (
        OpenAI(base_url=config.LOCAL_BASE_URL, api_key=config.LOCAL_API_KEY)
        if config.USE_LOCAL_MODEL
        else OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    ))
    # Embeddings and judge always go through OpenAI
    _openai_client: OpenAI = field(default_factory=lambda: OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", "")
    ))
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    last_calls: list[CallStats] = field(default_factory=list)

    def _price(self, model: str, in_tok: int, out_tok: int) -> float:
        p = config.PRICING.get(model)
        if not p:
            return 0.0
        return (in_tok / 1_000_000) * p["input"] + (out_tok / 1_000_000) * p["output"]

    def _record(self, stats: CallStats) -> None:
        self.total_cost_usd += stats.cost_usd
        self.total_input_tokens += stats.input_tokens
        self.total_output_tokens += stats.output_tokens
        self.last_calls.append(stats)

    def reset(self) -> None:
        self.last_calls.clear()

    def _is_local(self, model: str) -> bool:
        return config.USE_LOCAL_MODEL and model == config.LOCAL_CHAT_MODEL

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.4,
        max_tokens: int = 800,
    ) -> tuple[str, CallStats]:
        model = model or config.CHAT_MODEL
        cl = self.client if self._is_local(model) else self._openai_client
        t0 = time.time()
        resp = cl.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = (time.time() - t0) * 1000
        usage = resp.usage
        in_tok  = usage.prompt_tokens     if usage else 0
        out_tok = usage.completion_tokens if usage else 0
        stats = CallStats(
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=self._price(model, in_tok, out_tok),
        )
        self._record(stats)
        return resp.choices[0].message.content or "", stats

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 800,
        _retries: int = 2,
    ) -> tuple[dict[str, Any], CallStats]:
        model = model or config.CHAT_MODEL
        cl = self.client if self._is_local(model) else self._openai_client

        # Local models: skip response_format (unreliable); inject JSON instruction instead
        use_json_mode = not self._is_local(model)
        if self._is_local(model):
            # Prepend a strong JSON instruction to the last user message
            msgs = list(messages)
            if msgs and msgs[-1]["role"] == "user":
                msgs[-1] = {**msgs[-1],
                            "content": msgs[-1]["content"]
                            + "\n\nRespond with ONLY valid JSON. No explanation, no markdown."}
        else:
            msgs = messages

        last_stats: CallStats | None = None
        for attempt in range(max(1, _retries)):
            t0 = time.time()
            kwargs: dict[str, Any] = dict(
                model=model, messages=msgs,
                temperature=temperature, max_tokens=max_tokens,
            )
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = cl.chat.completions.create(**kwargs)
            latency_ms = (time.time() - t0) * 1000
            usage = resp.usage
            in_tok  = usage.prompt_tokens     if usage else 0
            out_tok = usage.completion_tokens if usage else 0
            last_stats = CallStats(
                model=model, input_tokens=in_tok, output_tokens=out_tok,
                latency_ms=latency_ms,
                cost_usd=self._price(model, in_tok, out_tok),
            )
            self._record(last_stats)
            raw = resp.choices[0].message.content or "{}"
            data = _extract_json(raw)
            if "_parse_error" not in data:
                return data, last_stats
            # retry on parse failure
        return data, last_stats  # type: ignore[return-value]

    def embed(self, texts: list[str], *, model: str | None = None) -> tuple[list[list[float]], CallStats]:
        """Always uses OpenAI — FAISS index was built with OpenAI vectors."""
        model = model or config.EMBED_MODEL
        t0 = time.time()
        resp = self._openai_client.embeddings.create(model=model, input=texts)
        latency_ms = (time.time() - t0) * 1000
        in_tok = resp.usage.prompt_tokens
        stats = CallStats(
            model=model, input_tokens=in_tok, output_tokens=0,
            latency_ms=latency_ms,
            cost_usd=self._price(model, in_tok, 0),
        )
        self._record(stats)
        return [d.embedding for d in resp.data], stats


# Module-level singleton
_default: LLMClient | None = None


def get_client() -> LLMClient:
    global _default
    if _default is None:
        _default = LLMClient()
    return _default
