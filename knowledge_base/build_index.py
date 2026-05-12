"""Section-based chunker + FAISS index builder.

Public API:
  build()                      — rebuild default KB index from KB_FILE (CLI entry point)
  build_from_text(text, name)  — build an in-memory index from arbitrary text;
                                 returns (faiss.Index, chunks_list) without touching disk
  build_fixed_window(text)     — same as build_from_text but forces fixed-window chunking
  extract_pdf(file_bytes)      — extract plain text from a PDF byte string
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

import config
from utils.llm_client import get_client


@dataclass
class Chunk:
    id: int
    section: str
    text: str


# ─────────────────────────────────────────────────────────────────────────────
# Chunkers
# ─────────────────────────────────────────────────────────────────────────────

def _split_sections(md: str) -> list[Chunk]:
    """H2-based chunker for Markdown files."""
    md = md.replace("\r\n", "\n")
    pattern = re.compile(r"^## (.+?)\n(.*?)(?=^## |\Z)", re.DOTALL | re.MULTILINE)
    chunks: list[Chunk] = []
    for i, m in enumerate(pattern.finditer(md)):
        title = m.group(1).strip()
        body = m.group(2).strip()
        if body:
            chunks.append(Chunk(id=i, section=title, text=f"{title}\n\n{body}"))
    return chunks


def _split_paragraphs(text: str, min_chars: int = 80) -> list[Chunk]:
    """Paragraph-based chunker for plain text and PDF content."""
    text = text.replace("\r\n", "\n")
    raw_paras = [p.strip() for p in re.split(r"\n{2,}", text)]
    # Filter very short paragraphs, then group consecutive short ones.
    paras: list[str] = []
    buf = ""
    for p in raw_paras:
        if not p:
            continue
        buf = (buf + "\n\n" + p).strip() if buf else p
        if len(buf) >= min_chars:
            paras.append(buf)
            buf = ""
    if buf and len(buf) >= min_chars // 2:
        paras.append(buf)

    chunks: list[Chunk] = []
    for i, para in enumerate(paras):
        first_line = para.split("\n")[0]
        title = first_line[:70] + ("…" if len(first_line) > 70 else "")
        chunks.append(Chunk(id=i, section=f"[{i+1}] {title}", text=para))
    return chunks


def _split_fixed_window(
    text: str,
    window_tokens: int = 300,
    overlap_tokens: int = 50,
) -> list[Chunk]:
    """Token-based sliding-window chunker using tiktoken (cl100k_base encoding).

    Splits the full text into overlapping windows of ~`window_tokens` tokens with
    `overlap_tokens` of context carried forward.  Unlike the section-based chunker
    this is content-agnostic and works well for dense plain text.
    """
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
    except ImportError:
        raise ImportError("tiktoken is required for fixed-window chunking. Run: pip install tiktoken")

    words = text.split()
    # Tokenize incrementally, keeping a word→token-count map for speed
    token_ids = enc.encode(text)
    # Decode word boundaries by re-encoding word-by-word is expensive; instead
    # we slide over the raw token list and decode windows back to text.
    chunks: list[Chunk] = []
    start = 0
    chunk_id = 0
    total = len(token_ids)
    while start < total:
        end = min(start + window_tokens, total)
        window_tokens_slice = token_ids[start:end]
        window_text = enc.decode(window_tokens_slice).strip()
        if window_text:
            first_line = window_text.split("\n")[0]
            title = first_line[:70] + ("…" if len(first_line) > 70 else "")
            chunks.append(Chunk(id=chunk_id, section=f"[W{chunk_id+1}] {title}", text=window_text))
            chunk_id += 1
        step = window_tokens - overlap_tokens
        if step <= 0:
            step = window_tokens  # guard against bad config
        start += step
    return chunks


def _auto_chunk(text: str) -> list[Chunk]:
    """Choose H2-based or paragraph-based depending on content."""
    has_h2 = bool(re.search(r"^## .+", text, re.MULTILINE))
    chunks = _split_sections(text) if has_h2 else []
    if not chunks:
        chunks = _split_paragraphs(text)
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# PDF extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_pdf(file_bytes: bytes) -> str:
    """Extract plain text from PDF bytes using pypdf (page-by-page)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("pypdf is required for PDF support. Run: pip install pypdf")

    reader = PdfReader(io.BytesIO(file_bytes))
    pages: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(page_text.strip())
    return "\n\n".join(pages)


# ─────────────────────────────────────────────────────────────────────────────
# Index builder
# ─────────────────────────────────────────────────────────────────────────────

def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def _embed_and_index(chunks: list[Chunk]) -> tuple[faiss.Index, list[dict[str, Any]], Any]:
    """Embed chunks and build a FAISS IndexFlatIP. Returns (index, chunk_dicts, stats)."""
    client = get_client()
    texts = [c.text for c in chunks]
    vectors, stats = client.embed(texts)
    arr = np.array(vectors, dtype=np.float32)
    arr = _normalize(arr)
    index = faiss.IndexFlatIP(arr.shape[1])
    index.add(arr)
    return index, [asdict(c) for c in chunks], stats


def build_from_text(
    text: str,
    source_name: str = "custom",
    save_paths: tuple[Path, Path] | None = None,
) -> tuple[faiss.Index, list[dict[str, Any]]]:
    """Build a FAISS index from arbitrary text. Returns (index, chunks).

    Args:
        text:        Raw text content of the knowledge base.
        source_name: Human-readable label (e.g. the filename).
        save_paths:  Optional (index_path, chunks_path) to persist to disk.
                     Pass None to keep everything in memory only.
    """
    chunks = _auto_chunk(text)
    if not chunks:
        raise ValueError(f"No usable content extracted from '{source_name}'. "
                         "Check that the file is not empty or image-only.")

    index, chunk_dicts, stats = _embed_and_index(chunks)

    if save_paths:
        idx_path, chunks_path = save_paths
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(idx_path))
        with chunks_path.open("w", encoding="utf-8") as f:
            json.dump(chunk_dicts, f, ensure_ascii=False, indent=2)

    return index, chunk_dicts


def build_fixed_window(
    text: str,
    source_name: str = "custom-fixed",
    window_tokens: int = 300,
    overlap_tokens: int = 50,
) -> tuple[faiss.Index, list[dict[str, Any]]]:
    """Build a FAISS index using fixed-window token chunking (no H2 dependency).

    Useful for comparing retrieval quality against the section-based default.
    Returns (index, chunks) — nothing is written to disk.
    """
    chunks = _split_fixed_window(text, window_tokens=window_tokens, overlap_tokens=overlap_tokens)
    if not chunks:
        raise ValueError(f"No usable content extracted from '{source_name}'.")
    index, chunk_dicts, _ = _embed_and_index(chunks)
    return index, chunk_dicts


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point (default KB)
# ─────────────────────────────────────────────────────────────────────────────

def build() -> None:
    text = Path(config.KB_FILE).read_text(encoding="utf-8")
    chunks = _split_sections(text)
    if not chunks:
        raise RuntimeError(f"No chunks parsed from {config.KB_FILE}. Check the H2 headings.")

    print(f"Parsed {len(chunks)} chunks from {config.KB_FILE.name}")
    print(f"  first: {chunks[0].section!r}")
    print(f"  last:  {chunks[-1].section!r}")

    index, chunk_dicts, stats = _embed_and_index(chunks)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.FAISS_PATH))
    with config.CHUNKS_PATH.open("w", encoding="utf-8") as f:
        json.dump(chunk_dicts, f, ensure_ascii=False, indent=2)

    print(f"\nWrote FAISS index → {config.FAISS_PATH} ({len(chunks)} vectors)")
    print(f"Wrote chunks JSON → {config.CHUNKS_PATH}")
    print(f"Embedding cost: ${stats.cost_usd:.4f} ({stats.input_tokens} tokens)")


if __name__ == "__main__":
    build()
