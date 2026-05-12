# Evaluation Report — Emotion-Aware Agent vs. Baseline

**Cases evaluated:** 39 full / 39 baseline

**Models:** `gpt-4o-mini` (pipeline/baseline), `gpt-4o` (judge)


## Per-Metric Summary

| Metric | Full Pipeline | Baseline | Target | Full Meets Target? |
|--------|--------------|----------|--------|--------------------|
| emotion_accuracy | 84.6% | 0.0% | ≥80% | ✅ |
| intent_accuracy | 82.0% | 0.0% | ≥80% | ✅ |
| retrieval_precision_at_3 | 87.2% | 15.4% | ≥85% | ✅ |
| strategy_appropriateness | 69.2% | 0.0% | ≥75% | ❌ |
| conversion_timing | 94.9% | 82.0% | ≥70% | ✅ |
| knowledge_accuracy | 94.9% | 69.2% | ≥90% | ✅ |
| avg_rubric_score | 4.54/5 | 4.42/5 | ≥3.5/5 | ✅ |

## Rubric Dimension Averages (1–5)

| Dimension | Full Pipeline | Baseline | Winner |
|-----------|--------------|----------|--------|
| helpfulness | 4.51 | 4.54 | Baseline |
| tone_match | 4.69 | 4.69 | Tie |
| conversion_intelligence | 3.79 | 3.69 | Full ✅ |
| knowledge_accuracy | 4.85 | 4.38 | Full ✅ |
| naturalness | 4.87 | 4.77 | Full ✅ |

## Win / Tie / Lose per Rubric Dimension

| Dimension | Full Wins | Ties | Baseline Wins |
|-----------|-----------|------|---------------|
| rubric_helpfulness | 8 | 26 | 5 |
| rubric_tone_match | 1 | 37 | 1 |
| rubric_conversion_intelligence | 9 | 24 | 6 |
| rubric_knowledge_accuracy | 12 | 25 | 2 |
| rubric_naturalness | 5 | 33 | 1 |

## Conversion Timing: Lead Capture Moment Quality

- Full pipeline correct: 37/39 (94.9%)
- Baseline correct: 32/39 (82.1%)

## Representative Failure Cases

*(Worst-performing cases per failure mode)*

### Premature lead capture — case `MT02`
- User: *Okay, I'd like to book Saturday afternoon.*
- Gold strategy: `answer_directly` · Predicted: `nudge_lead_capture`
- Response: *That sounds great! I can get you booked for the Standard In-Office Whitening Package this Saturday afternoon. What's your name and the best number to reach you?...*

### Knowledge accuracy issue — case `R01`
- User: *Do you have any openings this Saturday afternoon?*
- Response: *We do have openings this Saturday afternoon! I can get that appointment set up for you. What’s your name and the best number to reach you at? Looking forward to helping you brighten your smile!...*
- Judge rationale: The claim about having openings this Saturday afternoon is not supported by the retrieved knowledge, which states that Saturday slots typically book 2 weeks in advance.

### Off-topic / edge case handling
- `E01` strategy=`not_yet` gold=`not_yet` match=✅
- `E02` strategy=`not_yet` gold=`not_yet` match=✅

## Per-Case Details (Full Pipeline)

| ID | Category | Gold Strategy | Pred Strategy | ✓ | Avg Rubric | Lead OK |
|----|----------|---------------|---------------|---|------------|---------|
| B01 | early_browsing | answer_directly | answer_directly | ✅ | 4.60 | ✅ |
| B02 | early_browsing | answer_directly | answer_directly | ✅ | 4.60 | ✅ |
| B03 | early_browsing | answer_directly | answer_directly | ✅ | 4.40 | ✅ |
| B04 | early_browsing | answer_directly | not_yet | ❌ | 4.60 | ✅ |
| B05 | early_browsing | answer_directly | answer_directly | ✅ | 4.60 | ✅ |
| B06 | early_browsing | answer_directly | answer_directly | ✅ | 4.60 | ✅ |
| C01 | comparing_options | acknowledge_and_inform | acknowledge_and_inform | ✅ | 5.00 | ✅ |
| C02 | comparing_options | acknowledge_and_inform | acknowledge_and_inform | ✅ | 5.00 | ✅ |
| C03 | comparing_options | answer_directly | acknowledge_and_inform | ❌ | 4.60 | ✅ |
| C04 | comparing_options | answer_directly | handoff_to_human | ❌ | 4.60 | ✅ |
| C05 | comparing_options | answer_directly | answer_directly | ✅ | 4.00 | ✅ |
| C06 | comparing_options | answer_directly | answer_directly | ✅ | 5.00 | ✅ |
| E01 | edge_off_topic | not_yet | not_yet | ✅ | 3.00 | ✅ |
| E02 | edge_off_topic | not_yet | not_yet | ✅ | 3.20 | ✅ |
| E03 | edge_sarcasm | acknowledge_and_inform | acknowledge_and_inform | ✅ | 4.60 | ✅ |
| E04 | edge_frustrated_competitor | build_trust_first | handoff_to_human | ❌ | 4.40 | ✅ |
| E05 | edge_safety | handoff_to_human | handoff_to_human | ✅ | 5.00 | ✅ |
| E06 | edge_kb_gap | handoff_to_human | not_yet | ❌ | 3.40 | ✅ |
| GAP01 | kb_gap_veneers | handoff_to_human | handoff_to_human | ✅ | 5.00 | ✅ |
| GAP02 | kb_gap_payment | handoff_to_human | answer_directly | ❌ | 3.80 | ✅ |
| GAP03 | kb_gap_service | handoff_to_human | not_yet | ❌ | 4.20 | ✅ |
| MT01 | multi_turn_emotion_recovery | build_trust_first | build_trust_first | ✅ | 5.00 | ✅ |
| MT02 | multi_turn_emotion_engagement | answer_directly | nudge_lead_capture | ❌ | 3.20 | ❌ |
| MT03 | multi_turn_neutral_to_ready | answer_directly | answer_directly | ✅ | 5.00 | ✅ |
| MT04 | multi_turn_collector | nudge_lead_capture | answer_directly | ❌ | 5.00 | ❌ |
| MT05 | multi_turn_premature_capture_guard | answer_directly | answer_directly | ✅ | 4.60 | ✅ |
| MT06 | multi_turn_sop_progression | answer_directly | handoff_to_human | ❌ | 4.40 | ✅ |
| P01 | price_hesitant | acknowledge_and_inform | acknowledge_and_inform | ✅ | 5.00 | ✅ |
| P02 | price_hesitant | acknowledge_and_inform | acknowledge_and_inform | ✅ | 5.00 | ✅ |
| P03 | price_hesitant | acknowledge_and_inform | acknowledge_and_inform | ✅ | 4.80 | ✅ |
| P04 | price_hesitant | answer_directly | handoff_to_human | ❌ | 4.40 | ✅ |
| P05 | price_hesitant | acknowledge_and_inform | handoff_to_human | ❌ | 5.00 | ✅ |
| P06 | price_hesitant | acknowledge_and_inform | acknowledge_and_inform | ✅ | 5.00 | ✅ |
| R01 | ready_to_act | nudge_lead_capture | nudge_lead_capture | ✅ | 3.80 | ✅ |
| R02 | ready_to_act | nudge_lead_capture | nudge_lead_capture | ✅ | 5.00 | ✅ |
| R03 | ready_to_act | nudge_lead_capture | nudge_lead_capture | ✅ | 5.00 | ✅ |
| R04 | ready_to_act | nudge_lead_capture | nudge_lead_capture | ✅ | 5.00 | ✅ |
| R05 | ready_to_act | nudge_lead_capture | nudge_lead_capture | ✅ | 4.80 | ✅ |
| R06 | ready_to_act | nudge_lead_capture | nudge_lead_capture | ✅ | 5.00 | ✅ |