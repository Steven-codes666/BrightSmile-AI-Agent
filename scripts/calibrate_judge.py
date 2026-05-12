"""Judge calibration — compares GPT-4o judge scores against manual human scores.

Workflow:
  1. Run python -m evaluation.run_eval first (creates eval_results.json).
  2. Open data/manual_scores_template.json and fill in your own scores for 10 cases.
     Save as data/manual_scores.json.
  3. Run this script: python scripts/calibrate_judge.py

Reports per-dimension Spearman correlation and exact-match rate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config

DIMS = ["helpfulness", "tone_match", "conversion_intelligence", "knowledge_accuracy", "naturalness"]


def _spearman(xs: list[float], ys: list[float]) -> float:
    """Simple Spearman correlation without scipy dependency."""
    n = len(xs)
    if n < 2:
        return float("nan")

    def _rank(vals: list[float]) -> list[float]:
        sorted_idx = sorted(range(n), key=lambda i: vals[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j < n and vals[sorted_idx[j]] == vals[sorted_idx[i]]:
                j += 1
            avg_rank = (i + j - 1) / 2 + 1
            for k in range(i, j):
                ranks[sorted_idx[k]] = avg_rank
            i = j
        return ranks

    rx = _rank(xs)
    ry = _rank(ys)
    d2 = sum((a - b) ** 2 for a, b in zip(rx, ry))
    return 1 - (6 * d2) / (n * (n * n - 1))


def _write_template(full_results: list[dict]) -> None:
    """Write a template for manual scoring of the first 10 full-pipeline results."""
    template = []
    for r in full_results[:10]:
        entry = {
            "case_id": r["case_id"],
            "user_message": r["user_message"],
            "response": r["response"],
            "manual_scores": {dim: None for dim in DIMS},
            "_instructions": "Fill in each score 1-5 then save as data/manual_scores.json",
        }
        template.append(entry)
    out = config.DATA_DIR / "manual_scores_template.json"
    out.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Template written → {out}")
    print("Fill in manual scores and save as data/manual_scores.json, then re-run.")


def main() -> None:
    if not config.EVAL_RESULTS_PATH.exists():
        sys.exit(f"eval_results.json not found. Run `python -m evaluation.run_eval` first.")

    with config.EVAL_RESULTS_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    full_results: list[dict] = data["full"]

    manual_path = config.DATA_DIR / "manual_scores.json"
    if not manual_path.exists():
        print("manual_scores.json not found — writing template for you to fill in.")
        _write_template(full_results)
        return

    with manual_path.open("r", encoding="utf-8") as f:
        manual = json.load(f)

    # Index judge scores by case_id
    judge_by_id = {r["case_id"]: r["metrics"]["rubric_detail"] for r in full_results}

    print("=" * 70)
    print("Judge vs. Manual Agreement (Spearman ρ + exact match rate)")
    print("=" * 70)
    print(f"{'Dimension':<30} {'Spearman ρ':>12} {'Exact match':>12}")
    print("-" * 70)

    for dim in DIMS:
        judge_scores, manual_scores = [], []
        for entry in manual:
            cid = entry["case_id"]
            m_score = entry.get("manual_scores", {}).get(dim)
            if m_score is None:
                continue
            j_entry = judge_by_id.get(cid, {}).get(dim, {})
            j_score = j_entry.get("score") if isinstance(j_entry, dict) else None
            if j_score is None:
                continue
            judge_scores.append(float(j_score))
            manual_scores.append(float(m_score))

        if len(judge_scores) < 2:
            print(f"{dim:<30} {'N/A':>12} {'N/A':>12}")
            continue
        rho = _spearman(judge_scores, manual_scores)
        exact = sum(j == m for j, m in zip(judge_scores, manual_scores)) / len(judge_scores)
        print(f"{dim:<30} {rho:>12.3f} {exact:>11.1%}")

    print("\nNote: ρ > 0.8 = strong agreement. ρ 0.6–0.8 = moderate.")
    print("If ρ < 0.6 for a dimension, refine the judge prompt anchors for that dimension.")


if __name__ == "__main__":
    main()
