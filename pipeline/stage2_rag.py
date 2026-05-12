"""Stage 2 — Knowledge Retrieval (RAG over the merchant knowledge base)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from threading import Lock
from typing import Any

import faiss
import numpy as np

import config
from utils.llm_client import CallStats, get_client


@dataclass
class RetrievedChunk:
    id: int
    section: str
    text: str
    score: float


_index: faiss.Index | None = None
_chunks: list[dict[str, Any]] | None = None
_load_lock = Lock()
_using_custom: bool = False   # True when a merchant-uploaded KB is active


def _ensure_loaded() -> tuple[faiss.Index, list[dict[str, Any]]]:
    global _index, _chunks
    with _load_lock:
        if _index is None or _chunks is None:
            if not config.FAISS_PATH.exists() or not config.CHUNKS_PATH.exists():
                raise FileNotFoundError(
                    "FAISS index not found. Run `python -m knowledge_base.build_index` first.\n"
                    f"Looked for: {config.FAISS_PATH} and {config.CHUNKS_PATH}"
                )
            _index = faiss.read_index(str(config.FAISS_PATH))
            with config.CHUNKS_PATH.open("r", encoding="utf-8") as f:
                _chunks = json.load(f)
    return _index, _chunks


def load_custom(index: "faiss.Index", chunks: list[dict[str, Any]]) -> None:
    """Hot-swap to a merchant-uploaded knowledge base (in-memory, no disk write)."""
    global _index, _chunks, _using_custom
    with _load_lock:
        _index = index
        _chunks = chunks
        _using_custom = True


def reset_to_default() -> None:
    """Discard the custom KB and fall back to the default on next retrieve() call."""
    global _index, _chunks, _using_custom
    with _load_lock:
        _index = None
        _chunks = None
        _using_custom = False


def is_custom() -> bool:
    return _using_custom


def _normalize(vec: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vec)
    return vec if n == 0 else vec / n


def retrieve(
    query: str,
    classification: dict[str, Any] | None = None,
    *,
    k: int = config.TOP_K,
) -> tuple[list[RetrievedChunk], CallStats]:
    """Retrieve top-k chunks for the given query.

    The classification's intent is injected into the embedding query so the retriever
    can bias toward intent-relevant sections (browsing vs. ready_to_act surfaces
    different content even for similar literal queries).
    """
    index, chunks = _ensure_loaded()
    if classification:
        intent = classification.get("intent", "")
        embed_query = f"{query} [intent:{intent}]" if intent else query
    else:
        embed_query = query

    client = get_client()
    vectors, stats = client.embed([embed_query])
    qvec = _normalize(np.array(vectors[0], dtype=np.float32)).reshape(1, -1)

    scores, idxs = index.search(qvec, k)
    results: list[RetrievedChunk] = []
    for score, idx in zip(scores[0].tolist(), idxs[0].tolist()):
        if idx < 0 or idx >= len(chunks):
            continue
        c = chunks[idx]
        results.append(RetrievedChunk(id=c["id"], section=c["section"], text=c["text"], score=float(score)))
    return results, stats
