"""Evaluation runner — runs all 39 test cases through both systems, computes all
7 metrics, and writes eval_results.json + eval_report.md.

Run from the project root:
    python3 -m evaluation.run_eval
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import config
from evaluation import judge as judge_mod
from evaluation import metrics as metrics_mod
from pipeline import baseline as baseline_runner
from pipeline import orchestrator
from utils.llm_client import get_client


# ---------------------------------------------------------------------------
# Load test set
# ---------------------------------------------------------------------------

def _load_test_set() -> list[dict[str, Any]]:
    if not config.TEST_SET_PATH.exists():
        sys.exit(f"Test set not found: {config.TEST_SET_PATH}")
    with config.TEST_SET_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Run one case
# ---------------------------------------------------------------------------

def _run_case(case: dict[str, Any], mode: str) -> dict[str, Any]:
    user_message = case["user_message"]
    history = list(case.get("history") or [])
    gold = case["labels"]
    additional_turns = case.get("additional_turns") or []  # multi-turn extension

    t0 = time.time()

    # Session state is shared across turns for multi-turn cases (full mode only).
    session_state: dict[str, Any] | None = {} if mode == "full" else None
    pred_emotion_trajectory: list[float] = []

    # Turn 1 — the explicit user_message
    if mode == "full":
        trace = orchestrator.run(user_message, history or None, session_state=session_state)
    else:
        trace = baseline_runner.run(user_message, history or None)
    pred_emotion_trajectory.append(getattr(trace, "emotion_accumulated", 0.0) or 0.0)

    # Subsequent turns (if any) — feed prior reply back as assistant history.
    for next_user in additional_turns:
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": trace.response})
        user_message = next_user
        if mode == "full":
            trace = orchestrator.run(user_message, history, session_state=session_state)
        else:
            trace = baseline_runner.run(user_message, history)
        pred_emotion_trajectory.append(getattr(trace, "emotion_accumulated", 0.0) or 0.0)

    # Score the FINAL turn's response (eval scope: terminal-turn rubric).
    judge_scores = judge_mod.score_response(
        user_message=user_message,
        history=history,
        response=trace.response,
        retrieved_chunks=trace.retrieved,
        gold_labels=gold,
    )

    pred_collector_fields = (getattr(trace, "collector", None) or {}).get("collected_fields") if mode == "full" else None
    pred_sop_step = getattr(trace, "sop_step", None) if mode == "full" else None

    m = metrics_mod.compute_all(
        classification=trace.classification,
        retrieved=trace.retrieved,
        cot=trace.cot,
        judge_scores=judge_scores,
        gold=gold,
        pred_collector_fields=pred_collector_fields,
        pred_sop_step=pred_sop_step,
        pred_emotion_trajectory=pred_emotion_trajectory if len(pred_emotion_trajectory) >= 2 else None,
    )

    return {
        "case_id": case["id"],
        "category": case["category"],
        "mode": mode,
        "user_message": user_message,
        "response": trace.response,
        "classification": trace.classification,
        "cot_strategy": (trace.cot or {}).get("D_strategy"),
        # Gold labels stored alongside predictions for confusion matrix / analysis
        "gold_emotion": gold.get("emotion"),
        "gold_intent": gold.get("intent"),
        "gold_strategy": gold["ideal_strategy"],
        "pred_emotion": (trace.classification or {}).get("emotion"),
        "pred_intent": (trace.classification or {}).get("intent"),
        # Pillar-specific predictions (None for baseline)
        "pred_collector_fields": pred_collector_fields,
        "gold_collector_fields": gold.get("expected_collector_state"),
        "pred_sop_step": pred_sop_step,
        "gold_sop_step": gold.get("expected_terminal_sop_step"),
        "pred_emotion_trajectory": pred_emotion_trajectory,
        "gold_emotion_trajectory": gold.get("expected_emotion_trajectory"),
        "is_multi_turn": bool(additional_turns),
        "retrieved_sections": [r["section"] for r in trace.retrieved],
        "latency_ms": trace.latency_ms,
        "cost_usd": trace.cost_usd,
        "judge_scores": judge_scores,
        "metrics": m,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------

METRIC_KEYS = [
    "emotion_accuracy",
    "intent_accuracy",
    "retrieval_precision_at_3",
    "strategy_appropriateness",
    "conversion_timing",
    "knowledge_accuracy",
    "avg_rubric_score",
]

# Pillar metrics aggregated separately (NaN-aware).
PILLAR_METRIC_KEYS = [
    "collector_accuracy",
    "sop_step_accuracy",
    "emotion_trajectory_corr",
]

TARGETS = {
    "emotion_accuracy": 0.80,
    "intent_accuracy": 0.80,
    "retrieval_precision_at_3": 0.85,
    "strategy_appropriateness": 0.75,
    "conversion_timing": 0.70,
    "knowledge_accuracy": 0.90,
    "avg_rubric_score": 3.5,
}


def _agg(results: list[dict[str, Any]]) -> dict[str, float]:
    import math

    n = len(results)
    if n == 0:
        return {}
    out: dict[str, float] = {}
    for k in METRIC_KEYS:
        vals = [r["metrics"][k] for r in results]
        out[k] = round(sum(vals) / n, 4)
    # Per rubric dimension averages
    dims = ["helpfulness", "tone_match", "conversion_intelligence", "knowledge_accuracy", "naturalness"]
    for dim in dims:
        vals = [r["metrics"]["rubric_detail"][dim]["score"] for r in results if dim in r["metrics"].get("rubric_detail", {})]
        out[f"rubric_{dim}"] = round(sum(vals) / len(vals), 4) if vals else 0.0
    # Pillar metrics — skip NaN values
    for k in PILLAR_METRIC_KEYS:
        vals = [r["metrics"].get(k) for r in results]
        vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
        out[k] = round(sum(vals) / len(vals), 4) if vals else float("nan")
        out[f"{k}_n"] = len(vals)  # how many cases contributed (for NaN-aware reading)
    return out


def _win_tie_lose(
    full_results: list[dict], base_results: list[dict], metric: str
) -> tuple[int, int, int]:
    full_by_id = {r["case_id"]: r["metrics"].get(metric, 0) for r in full_results}
    base_by_id = {r["case_id"]: r["metrics"].get(metric, 0) for r in base_results}
    w, t, l = 0, 0, 0
    for cid in full_by_id:
        f, b = full_by_id[cid], base_by_id.get(cid, 0)
        if f > b:
            w += 1
        elif f == b:
            t += 1
        else:
            l += 1
    return w, t, l


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def _write_report(
    full_results: list[dict],
    base_results: list[dict],
    full_agg: dict[str, float],
    base_agg: dict[str, float],
) -> None:
    lines = []
    lines.append("# Evaluation Report — Emotion-Aware Agent vs. Baseline\n")
    lines.append(f"**Cases evaluated:** {len(full_results)} full / {len(base_results)} baseline\n")
    lines.append(f"**Models:** `{config.CHAT_MODEL}` (pipeline/baseline), `{config.JUDGE_MODEL}` (judge)\n")

    lines.append("\n## Per-Metric Summary\n")
    lines.append("| Metric | Full Pipeline | Baseline | Target | Full Meets Target? |")
    lines.append("|--------|--------------|----------|--------|--------------------|")
    for k in METRIC_KEYS:
        f_val = full_agg.get(k, 0)
        b_val = base_agg.get(k, 0)
        target = TARGETS[k]
        suffix = "/5" if k == "avg_rubric_score" else "%"
        display_f = f"{f_val*100:.1f}%" if suffix == "%" else f"{f_val:.2f}/5"
        display_b = f"{b_val*100:.1f}%" if suffix == "%" else f"{b_val:.2f}/5"
        display_t = f"≥{target*100:.0f}%" if suffix == "%" else f"≥{target}/5"
        meets = "✅" if f_val >= target else "❌"
        lines.append(f"| {k} | {display_f} | {display_b} | {display_t} | {meets} |")

    lines.append("\n## Rubric Dimension Averages (1–5)\n")
    lines.append("| Dimension | Full Pipeline | Baseline | Winner |")
    lines.append("|-----------|--------------|----------|--------|")
    dims = ["helpfulness", "tone_match", "conversion_intelligence", "knowledge_accuracy", "naturalness"]
    for dim in dims:
        f_val = full_agg.get(f"rubric_{dim}", 0)
        b_val = base_agg.get(f"rubric_{dim}", 0)
        winner = "Full ✅" if f_val > b_val else ("Baseline" if b_val > f_val else "Tie")
        lines.append(f"| {dim} | {f_val:.2f} | {b_val:.2f} | {winner} |")

    lines.append("\n## Win / Tie / Lose per Rubric Dimension\n")
    lines.append("| Dimension | Full Wins | Ties | Baseline Wins |")
    lines.append("|-----------|-----------|------|---------------|")
    for dim in dims:
        w, t, l = _win_tie_lose(full_results, base_results, f"rubric_{dim}")
        lines.append(f"| rubric_{dim} | {w} | {t} | {l} |")

    lines.append("\n## Conversion Timing: Lead Capture Moment Quality\n")
    correct_full = sum(r["metrics"]["conversion_timing"] for r in full_results)
    correct_base = sum(r["metrics"]["conversion_timing"] for r in base_results)
    lines.append(f"- Full pipeline correct: {correct_full}/{len(full_results)} "
                 f"({correct_full/len(full_results)*100:.1f}%)")
    lines.append(f"- Baseline correct: {correct_base}/{len(base_results)} "
                 f"({correct_base/len(base_results)*100:.1f}%)")

    lines.append("\n## Representative Failure Cases\n")
    lines.append("*(Worst-performing cases per failure mode)*\n")

    # Premature lead capture: full pipeline nudged when gold says not appropriate
    premature = [
        r for r in full_results
        if r["cot_strategy"] == "nudge_lead_capture" and not r["gold_strategy"] == "nudge_lead_capture"
    ]
    if premature:
        ex = premature[0]
        lines.append(f"### Premature lead capture — case `{ex['case_id']}`")
        lines.append(f"- User: *{ex['user_message']}*")
        lines.append(f"- Gold strategy: `{ex['gold_strategy']}` · Predicted: `{ex['cot_strategy']}`")
        lines.append(f"- Response: *{ex['response'][:200]}...*\n")

    # Worst knowledge accuracy (lowest avg_rubric_score in full results)
    worst_know = min(full_results, key=lambda r: r["metrics"]["rubric_detail"].get("knowledge_accuracy", {}).get("score", 5), default=None)
    if worst_know and worst_know["metrics"]["rubric_detail"].get("knowledge_accuracy", {}).get("score", 5) < 4:
        lines.append(f"### Knowledge accuracy issue — case `{worst_know['case_id']}`")
        lines.append(f"- User: *{worst_know['user_message']}*")
        lines.append(f"- Response: *{worst_know['response'][:200]}...*")
        lines.append(f"- Judge rationale: {worst_know['metrics']['rubric_detail']['knowledge_accuracy']['rationale']}\n")

    # Edge case off-topic check
    off_topic = [r for r in full_results if r["category"].startswith("edge_off")]
    if off_topic:
        lines.append("### Off-topic / edge case handling")
        for r in off_topic:
            lines.append(f"- `{r['case_id']}` strategy=`{r['cot_strategy']}` gold=`{r['gold_strategy']}` "
                         f"match={'✅' if r['metrics']['strategy_appropriateness'] else '❌'}")
        lines.append("")

    lines.append("## Per-Case Details (Full Pipeline)\n")
    lines.append("| ID | Category | Gold Strategy | Pred Strategy | ✓ | Avg Rubric | Lead OK |")
    lines.append("|----|----------|---------------|---------------|---|------------|---------|")
    for r in sorted(full_results, key=lambda x: x["case_id"]):
        match = "✅" if r["metrics"]["strategy_appropriateness"] else "❌"
        lead_ok = "✅" if r["metrics"]["conversion_timing"] else "❌"
        lines.append(f"| {r['case_id']} | {r['category']} | {r['gold_strategy']} | "
                     f"{r['cot_strategy'] or 'N/A'} | {match} | "
                     f"{r['metrics']['avg_rubric_score']:.2f} | {lead_ok} |")

    config.EVAL_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written → {config.EVAL_REPORT_PATH}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    cases = _load_test_set()
    client = get_client()

    print(f"Running evaluation on {len(cases)} cases × 2 modes = {len(cases)*2} pipeline runs")
    print(f"Plus {len(cases)*2} judge calls (GPT-4o). Estimated cost: ~$0.50–$1.50\n")

    full_results: list[dict] = []
    base_results: list[dict] = []

    for i, case in enumerate(cases, 1):
        cid = case["id"]
        print(f"[{i:02d}/{len(cases)}] {cid} ({case['category']})  ", end="", flush=True)

        full_cost = 0.0
        try:
            fr = _run_case(case, "full")
            full_results.append(fr)
            full_cost = fr["cost_usd"]
            print(f"full={fr['latency_ms']:.0f}ms  ", end="", flush=True)
        except Exception as e:
            print(f"FULL ERROR: {e}  ", end="", flush=True)

        try:
            br = _run_case(case, "baseline")
            base_results.append(br)
            print(f"base={br['latency_ms']:.0f}ms  cost=${full_cost+br['cost_usd']:.4f}")
        except Exception as e:
            print(f"BASE ERROR: {e}")

    if len(full_results) != len(cases) or len(base_results) != len(cases):
        print(
            "\nEvaluation incomplete: "
            f"{len(full_results)}/{len(cases)} full runs and "
            f"{len(base_results)}/{len(cases)} baseline runs succeeded."
        )
        print(
            "Existing eval_results.json / eval_report.md were not overwritten. "
            "Check your API key and network connection, then rerun."
        )
        sys.exit(1)

    full_agg = _agg(full_results)
    base_agg = _agg(base_results)

    all_results = {
        "full": full_results,
        "baseline": base_results,
        "aggregates": {"full": full_agg, "baseline": base_agg},
        "pipeline_model": config.CHAT_MODEL,   # recorded so dashboard can show eval vs demo model
        "judge_model": config.JUDGE_MODEL,
    }
    config.EVAL_RESULTS_PATH.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nRaw results written → {config.EVAL_RESULTS_PATH}")

    _write_report(full_results, base_results, full_agg, base_agg)

    print("\n=== AGGREGATE SUMMARY ===")
    print(f"{'Metric':<35} {'Full':>10} {'Base':>10} {'Target':>10} {'Pass?':>6}")
    print("-" * 75)
    for k in METRIC_KEYS:
        f_v = full_agg.get(k, 0)
        b_v = base_agg.get(k, 0)
        target = TARGETS[k]
        if k == "avg_rubric_score":
            print(f"{k:<35} {f_v:>9.2f}  {b_v:>9.2f}  {target:>9}  {'✅' if f_v >= target else '❌':>5}")
        else:
            print(f"{k:<35} {f_v*100:>8.1f}%  {b_v*100:>8.1f}%  {target*100:>8.0f}%  {'✅' if f_v >= target else '❌':>5}")

    # Pillar metrics (no fixed targets; report observed values + sample counts)
    import math
    print("\n=== PILLAR METRICS (full pipeline) ===")
    for k in PILLAR_METRIC_KEYS:
        v = full_agg.get(k)
        n = full_agg.get(f"{k}_n", 0)
        v_str = "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"
        print(f"  {k:<32} {v_str:>8}   (n={n})")

    print(f"\nTotal API cost this eval run: ${client.total_cost_usd:.4f}")


if __name__ == "__main__":
    main()
