"""Append-only JSONL logging for conversations, pipeline traces, and costs."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import config


def _append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": time.time(), **record}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_conversation(record: dict[str, Any]) -> None:
    _append(config.CONVERSATION_LOG, record)


def log_cost(record: dict[str, Any]) -> None:
    _append(config.COST_LOG, record)
