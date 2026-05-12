"""Compare section-based vs. fixed-window chunking on the 30-case test set.

Usage:
  python scripts/compare_chunking.py

Requires:
  - FAISS index already built (python -m knowledge_base.build_index)
  - eval test set at data/test_set.json
  - OPENAI_API_KEY in environment

Outputs:
  - Console table: per-strategy P@3 comparison
  - data/chunking_comparison.json: raw results for the dashboard
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from knowledge_base.build_index import build_fixed_window, build_from_text
from pipeline.stage2_rag import load_custom, reset_to_default, retrieve


def _precision_at_k(retrieved_sections: list[str], gold_sections: list[str], k: int = 3) -> float:
    """Fraction of top-k retrieved chunks whose section matches any gold section."""
    hits = sum(1 for s in retrieved_sections[:k] if s in gold_sections)
    return hits / min(k, len(retrieved_sections)) if retrieved_sections else 0.0


def _run_strategy(
    cases: list[dict],
    label: str,
) -> dict:
    """Run retrieval for all cases under whichever KB is currently loaded."""
    results = []
    for case in cases:
        query = case["user_message"]
        gold_sections = case["labels"].get("knowledge_sections", [])
        retrieved, _ = retrieve(query, classification=None, k=3)
        retrieved_sections = [r.section for r in retrieved]
        p3 = _precision_at_k(retrieved_sections, gold_sections)
        results.append({
            "case_id": case["id"],
            "category": case.get("category", ""),
            "precision_at_3": p3,
            "retrieved_sections": retrieved_sections,
            "gold_sections": gold_sections,
        })
    avg_p3 = sum(r["precision_at_3"] for r in results) / len(results) if results else 0.0
    return {"label": label, "avg_precision_at_3": avg_p3, "per_case": results}


def main() -> None:
    test_path = config.DATA_DIR / "test_set.json"
    if not test_path.exists():
        sys.exit("test_set.json not found. Make sure data/test_set.json exists.")

    with test_path.open("r", encoding="utf-8") as f:
        test_cases = json.load(f)

    kb_text = Path(config.KB_FILE).read_text(encoding="utf-8")

    print("=" * 65)
    print("Chunking Strategy Comparison — Precision@3 on 30-case test set")
    print("=" * 65)

    # ── Strategy A: section-based (default) ──────────────────────────────
    print("\n[1/2] Building section-based index (default)…", flush=True)
    section_index, section_chunks = build_from_text(kb_text, source_name="section-based")
    load_custom(section_index, section_chunks)
    section_results = _run_strategy(test_cases, "section-based")
    reset_to_default()

    # ── Strategy B: fixed-window (300 tokens, 50 overlap) ────────────────
    print("[2/2] Building fixed-window index (300 tok, 50 overlap)…", flush=True)
    fw_index, fw_chunks = build_fixed_window(kb_text, window_tokens=300, overlap_tokens=50)
    load_custom(fw_index, fw_chunks)
    fw_results = _run_strategy(test_cases, "fixed-window-300-50")
    reset_to_default()

    # ── Print comparison table ────────────────────────────────────────────
    print()
    print(f"{'Strategy':<30} {'Avg P@3':>10} {'# chunks':>10}")
    print("-" * 55)
    print(f"{'section-based':<30} {section_results['avg_precision_at_3']:>10.3f} {len(section_chunks):>10}")
    print(f"{'fixed-window-300-50':<30} {fw_results['avg_precision_at_3']:>10.3f} {len(fw_chunks):>10}")

    # Per-category breakdown
    categories = sorted({c.get("category", "unknown") for c in test_cases})
    print("\nPer-category P@3:")
    print(f"{'Category':<22} {'Section':>10} {'Fixed-win':>10} {'Delta':>8}")
    print("-" * 55)
    for cat in categories:
        sec_cat = [r for r in section_results["per_case"] if r["category"] == cat]
        fw_cat = [r for r in fw_results["per_case"] if r["category"] == cat]
        sec_avg = sum(r["precision_at_3"] for r in sec_cat) / len(sec_cat) if sec_cat else 0
        fw_avg = sum(r["precision_at_3"] for r in fw_cat) / len(fw_cat) if fw_cat else 0
        delta = fw_avg - sec_avg
        sign = "+" if delta >= 0 else ""
        print(f"{cat:<22} {sec_avg:>10.3f} {fw_avg:>10.3f} {sign}{delta:>7.3f}")

    # ── Save JSON for dashboard ───────────────────────────────────────────
    out = {
        "section_based": section_results,
        "fixed_window": fw_results,
        "section_chunk_count": len(section_chunks),
        "fixed_window_chunk_count": len(fw_chunks),
    }
    out_path = config.DATA_DIR / "chunking_comparison.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResults written → {out_path}")
    print("\nConclusion: use whichever strategy shows higher P@3 on this KB.")


if __name__ == "__main__":
    main()
