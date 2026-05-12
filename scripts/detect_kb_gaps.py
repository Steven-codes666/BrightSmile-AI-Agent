"""Pillar D — KB Gap Detection workflow (CLI).

Usage:
  python scripts/detect_kb_gaps.py

Reads `data/synthetic_logs.json`, runs every query through the active FAISS
index (Stage 2), then performs the doc's 4-stage 知识库更新 workflow:

  1. Gap detection      — flag queries with top retrieval score below threshold
  2. Clustering         — LLM groups gap candidates by core_intent
  3. Candidate answer   — LLM drafts a Markdown KB section per cluster
  4. Confidence eval    — LLM judge scores 4 sub-dimensions; aggregate weighted

High-confidence drafts (>= KB_AUTO_PUBLISH_CONFIDENCE) are written to
`data/kb_proposed.md` for human append into the live KB. Everything is
recorded in `data/kb_gap_results.json` and `data/kb_gap_report.md`.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from pipeline.stage2_rag import retrieve
from prompts.kb_gap_prompt import (
    answer_messages,
    cluster_messages,
    confidence_messages,
)
from utils.llm_client import get_client

# Confidence weighting (matches doc page 18)
CONFIDENCE_WEIGHTS = {
    "policy_accuracy": 0.30,
    "completeness": 0.25,
    "compliance": 0.25,
    "similarity_to_existing": 0.20,
}


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Gap detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_gaps(queries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Returns (covered, gaps) — partition queries by top retrieval score."""
    covered, gaps = [], []
    for q in queries:
        chunks, _ = retrieve(q["text"], classification=None, k=3)
        top_score = max((c.score for c in chunks), default=0.0)
        record = {
            **q,
            "top_score": round(float(top_score), 3),
            "top_section": chunks[0].section if chunks else "",
        }
        (gaps if top_score < config.KB_GAP_RETRIEVAL_THRESHOLD else covered).append(record)
    return covered, gaps


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Clustering
# ─────────────────────────────────────────────────────────────────────────────

def cluster_gaps(gaps: list[dict]) -> list[dict]:
    if not gaps:
        return []
    client = get_client()
    msgs = cluster_messages(gaps)
    raw, _ = client.chat_json(msgs, temperature=0.1, max_tokens=600)
    clusters = raw.get("clusters", []) if isinstance(raw, dict) else []
    # Validate + attach text
    by_id = {q["id"]: q for q in gaps}
    out: list[dict] = []
    for i, c in enumerate(clusters):
        members = [mid for mid in c.get("member_question_ids", []) if mid in by_id]
        if not members:
            continue
        out.append({
            "cluster_id": c.get("cluster_id") or f"C{i+1}",
            "core_intent": str(c.get("core_intent", "unspecified")).strip()[:80],
            "member_questions": [by_id[mid]["text"] for mid in members],
            "member_question_ids": members,
            "frequency": len(members),
        })
    return sorted(out, key=lambda c: -c["frequency"])


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Candidate answer generation
# ─────────────────────────────────────────────────────────────────────────────

def _existing_kb_excerpt() -> str:
    """Render up to 30 H2 section titles from the active KB for style anchoring."""
    if not config.KB_FILE.exists():
        return "(none)"
    text = config.KB_FILE.read_text(encoding="utf-8")
    titles = re.findall(r"^## (.+)$", text, flags=re.MULTILINE)
    return "\n".join(f"  - {t.strip()}" for t in titles[:30]) or "(none)"


def generate_candidate(cluster: dict, kb_excerpt: str) -> str:
    client = get_client()
    msgs = answer_messages(cluster["core_intent"], cluster["member_questions"], kb_excerpt)
    text, _ = client.chat(msgs, temperature=0.3, max_tokens=500)
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — Confidence layered evaluation
# ─────────────────────────────────────────────────────────────────────────────

def score_candidate(candidate_md: str, cluster: dict, kb_excerpt: str) -> dict[str, Any]:
    client = get_client()
    msgs = confidence_messages(candidate_md, cluster["member_questions"], kb_excerpt)
    raw, _ = client.chat_json(msgs, model=config.JUDGE_MODEL, temperature=0.0, max_tokens=300)

    sub: dict[str, float] = {}
    for k in CONFIDENCE_WEIGHTS:
        try:
            sub[k] = max(0.0, min(1.0, float(raw.get(k, 0.0))))
        except (TypeError, ValueError):
            sub[k] = 0.0
    confidence = round(
        sum(sub[k] * CONFIDENCE_WEIGHTS[k] for k in CONFIDENCE_WEIGHTS), 4
    )
    return {
        "subscores": sub,
        "confidence": confidence,
        "rationale": str(raw.get("rationale", ""))[:300],
        "auto_published": confidence >= config.KB_AUTO_PUBLISH_CONFIDENCE,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Output writers
# ─────────────────────────────────────────────────────────────────────────────

def write_report(
    covered: list[dict],
    gaps: list[dict],
    enriched_clusters: list[dict],
) -> None:
    lines = [
        "# KB Gap Detection Report",
        "",
        f"- Total queries scanned: {len(covered) + len(gaps)}",
        f"- Covered (top retrieval ≥ {config.KB_GAP_RETRIEVAL_THRESHOLD}): {len(covered)}",
        f"- Gap candidates: {len(gaps)}",
        f"- Distinct gap clusters: {len(enriched_clusters)}",
        "",
        "## Cluster summary",
        "",
        "| Cluster | Core intent | Freq | Confidence | Tier |",
        "|---|---|---|---|---|",
    ]
    for c in enriched_clusters:
        tier = "✅ auto-publish" if c["score"]["auto_published"] else "🟡 needs review"
        lines.append(
            f"| {c['cluster_id']} | {c['core_intent']} | {c['frequency']} | "
            f"{c['score']['confidence']:.3f} | {tier} |"
        )

    lines.append("")
    lines.append("## Per-cluster details")
    lines.append("")
    for c in enriched_clusters:
        lines.append(f"### {c['cluster_id']} — {c['core_intent']}")
        lines.append(f"- Frequency: {c['frequency']}")
        lines.append(f"- Confidence: **{c['score']['confidence']:.3f}** "
                     f"(policy {c['score']['subscores']['policy_accuracy']:.2f}, "
                     f"completeness {c['score']['subscores']['completeness']:.2f}, "
                     f"compliance {c['score']['subscores']['compliance']:.2f}, "
                     f"style {c['score']['subscores']['similarity_to_existing']:.2f})")
        lines.append(f"- Rationale: {c['score']['rationale']}")
        lines.append("- Member questions:")
        for q in c["member_questions"]:
            lines.append(f"  - {q}")
        lines.append("")
        lines.append("Draft KB section:")
        lines.append("")
        lines.append("```markdown")
        lines.append(c["candidate_md"])
        lines.append("```")
        lines.append("")

    config.KB_GAP_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def write_proposed(enriched_clusters: list[dict]) -> int:
    auto = [c for c in enriched_clusters if c["score"]["auto_published"]]
    if not auto:
        # Still write an empty file with a header so the dashboard can render its absence cleanly
        config.KB_PROPOSED_PATH.write_text(
            "<!-- No auto-publish candidates this run. -->\n", encoding="utf-8"
        )
        return 0
    blocks = [
        "<!-- Auto-publish candidates from scripts/detect_kb_gaps.py.\n"
        f"     Confidence threshold: {config.KB_AUTO_PUBLISH_CONFIDENCE}.\n"
        "     Review and append the entries you want to keep into knowledge_base/teeth_whitening_clinic.md,\n"
        "     then re-run `python -m knowledge_base.build_index`. -->\n",
    ]
    for c in auto:
        blocks.append(
            f"<!-- Cluster {c['cluster_id']} | confidence {c['score']['confidence']:.3f} | "
            f"members: {', '.join(c['member_question_ids'])} -->"
        )
        blocks.append(c["candidate_md"])
        blocks.append("")
    config.KB_PROPOSED_PATH.write_text("\n".join(blocks), encoding="utf-8")
    return len(auto)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    if not config.SYNTHETIC_LOGS_PATH.exists():
        sys.exit(f"Synthetic logs not found: {config.SYNTHETIC_LOGS_PATH}")
    with config.SYNTHETIC_LOGS_PATH.open("r", encoding="utf-8") as f:
        queries = json.load(f)["queries"]

    print(f"Loaded {len(queries)} queries from {config.SYNTHETIC_LOGS_PATH.name}\n")

    # Stage 1
    print("[1/4] Gap detection (running each query through Stage 2 retrieval)…", flush=True)
    covered, gaps = detect_gaps(queries)
    print(f"      covered={len(covered)}  gaps={len(gaps)}")
    if not gaps:
        print("\nNo gaps found — nothing to do. Exiting.")
        return

    # Stage 2
    print("[2/4] Clustering gap candidates by core intent…", flush=True)
    clusters = cluster_gaps(gaps)
    print(f"      → {len(clusters)} clusters")

    # Stage 3 + 4
    kb_excerpt = _existing_kb_excerpt()
    enriched: list[dict] = []
    for i, c in enumerate(clusters, 1):
        print(f"[3/4] Generating candidate answer for {c['cluster_id']} ({c['core_intent']})…", flush=True)
        candidate_md = generate_candidate(c, kb_excerpt)
        print(f"[4/4] Scoring confidence for {c['cluster_id']}…", flush=True)
        score = score_candidate(candidate_md, c, kb_excerpt)
        enriched.append({**c, "candidate_md": candidate_md, "score": score})
        tier = "AUTO-PUBLISH" if score["auto_published"] else "needs review"
        print(f"       confidence={score['confidence']:.3f} → {tier}")

    # Output
    config.KB_GAP_RESULTS_PATH.write_text(
        json.dumps({
            "thresholds": {
                "retrieval": config.KB_GAP_RETRIEVAL_THRESHOLD,
                "auto_publish": config.KB_AUTO_PUBLISH_CONFIDENCE,
            },
            "covered_count": len(covered),
            "gap_count": len(gaps),
            "clusters": enriched,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(covered, gaps, enriched)
    n_auto = write_proposed(enriched)

    client = get_client()
    print()
    print(f"Wrote {config.KB_GAP_REPORT_PATH}")
    print(f"Wrote {config.KB_PROPOSED_PATH}  ({n_auto} auto-publish candidates)")
    print(f"Wrote {config.KB_GAP_RESULTS_PATH}")
    print(f"Total API cost this run: ${client.total_cost_usd:.4f}")


if __name__ == "__main__":
    main()
