# Emotion-Aware AI Customer Service Agent for Merchant Lead Conversion

**JHU Generative AI — Final Project**

---

## The Problem and Why It Matters

Small service-business merchants (dental clinics, salons, tutoring centers) pay for AI chat widgets hoping to convert curious visitors into booked appointments. The status quo is a generic prompt-only chatbot: same LLM, one-line system prompt, no context about the customer's emotional state or purchase intent.

These bots answer questions but they never *read the room*. A user who says "that seems expensive" needs empathy and value reinforcement, not a price list. A user who says "do you have Saturday slots?" is ready to book and just needs a gentle ask. A rule-based bot treats both identically. This project targets that gap by making the assistant aware of customer emotion, clinic-specific facts, and booking readiness.

**One sentence:** A consumer lands on a teeth-whitening clinic's chat widget and asks pre-sales questions; the system guides the conversation from first inquiry to appointment booking by reading emotion, grounding answers in the clinic's knowledge base, and deciding *when* to ask for contact info.

---

## Why GenAI — Not a Simpler Tool

Three capabilities require language models and cannot be replicated by keyword search or decision trees:

1. **Emotional cue reading.** "Seems a bit expensive" signals price hesitation; "When can I come in?" signals readiness. A rule-based system treats both as FAQ lookups. An LLM reads the emotional subtext and adjusts tone accordingly.
2. **Semantic knowledge retrieval.** Merchants upload messy documents (PDFs, web pages, scattered FAQs). Keyword search fails on paraphrases. RAG with text embeddings handles semantic variation.
3. **Contextual strategy reasoning.** Deciding *whether* to nudge toward lead capture requires reasoning over the full conversation arc — buying stage, emotional trajectory, and what information has already been collected. This is the kind of judgment that comes from chain-of-thought reasoning, not a decision tree.

---

## What Was Built

A four-stage pipeline runs on every user message:

```
Stage 1 — Emotion & Intent Classifier   (gpt-4o-mini, JSON mode)
          ↓  emotion, intent, emotion_score, confidence
Stage 2 — RAG Retrieval                 (FAISS + text-embedding-3-small, top-3)
          ↓  grounded knowledge chunks
[Collector — Field Extractor]           (gpt-4o-mini, parallel with Stage 1+2)
          ↓  name, phone, email, preferred_time, package_interest
Stage 3 — CoT Strategy Decision         (gpt-4o-mini, 6-field reasoning chain)
          ↓  A–F fields + D_strategy + F_sop_step + 6 safety override rules
Stage 4 — Response Generator            (gpt-4o-mini, dynamic constraint injection)
          ↓  final response shaped by emotion + strategy + SOP step
```

Stages 1, 2, and the Collector run in parallel (ThreadPoolExecutor), keeping end-to-end latency under ~1.5 seconds.

### Four pillars beyond the basic pipeline

**Pillar A — Multi-turn emotion accumulation.**
Each turn's `emotion_score` (−1.0 to +1.0) is accumulated across the session. The generator receives a dynamic constraint block: when accumulated score < −1.5, responses must lead with empathy and run 60–90 words; when the user begins recovering, responses shorten and shift to value reinforcement.

**Pillar B — Structured lead-capture collector.**
Five fields (name, phone, email, preferred_time, package_interest) are tracked with weighted scores (phone = 0.50, name = 0.20, time = 0.20, package = 0.10). Only when the score reaches ≥ 0.70 does the system trigger a lead-capture nudge. If the score is < 0.20 and the CoT still wants to push for contact info, a safety override blocks it.

**Pillar C — Industry SOP template.**
A 5-step sales workflow (Greet & Discover → Match Service → Resolve Concerns → Close / Book → Post-booking) is embedded in the CoT schema as `F_sop_step`. The SOP step can only advance or drop by one per turn, preventing erratic jumps.

**Pillar D — Knowledge-base gap detection.**
A CLI script (`scripts/detect_kb_gaps.py`) runs 50 synthetic customer queries through the FAISS index, flags low-retrieval-score queries as gaps, clusters them by intent, generates draft KB sections via LLM, and scores each draft on four sub-dimensions (policy accuracy × 0.30, completeness × 0.25, compliance × 0.25, style match × 0.20). Drafts scoring ≥ 0.85 are written to `data/kb_proposed.md` for human review.

### Baseline

The baseline is a prompt-only chatbot: same model (gpt-4o-mini), same user message, one-line system prompt ("You are a helpful customer service assistant for a teeth whitening clinic. Answer the user's question."), no emotion detection, no RAG, no CoT, no session state. This is what a merchant gets by plugging ChatGPT into their chat widget with no engineering.

---

## Course Concepts Integrated

| Concept | Week | How it appears |
|---|---|---|
| Model selection: cost / latency / quality trade-offs | 2 | gpt-4o-mini for all pipeline stages (low cost, ~1s); gpt-4o reserved for the judge only (quality-critical); text-embedding-3-small for embeddings |
| Structured outputs + temperature control | 2–3 | JSON mode for Stage 1 (classifier) and Stage 3 (CoT); temperature 0.1 for classifier, 0.3 for CoT, 0.6 for generator |
| Context engineering + few-shot examples | 3 | Three labeled few-shot examples in the classifier prompt; conversation history truncated to last 6 turns; emotion history injected as structured context |
| Chain-of-thought prompting | 3 | Stage 3 produces a mandatory 6-field reasoning chain (A emotional state → B buying stage → C knowledge sufficiency → D strategy → E tone → F SOP step) before any response is generated |
| RAG: chunking, embeddings, retrieval quality | 4 | FAISS IndexFlatIP with cosine similarity; three chunking strategies compared (section-based, paragraph, fixed-window 200-token); retrieval_precision@3 tracked as a metric |
| Multi-step orchestration | 5 | Four sequential stages with a parallel inner layer (Stage 1 + Stage 2 + Collector via ThreadPoolExecutor); mutable session state threaded across conversation turns |
| Evaluation design: rubrics, test sets, model-as-judge | 6 | 39-case labeled test set; 5-dimension rubric scored by GPT-4o; 7 primary metrics + 3 pillar metrics; full vs. baseline comparison across all cases |
| Red-teaming and refusal design | 6 | 6 edge-case categories (off-topic, sarcasm, safety, frustrated competitor, KB gap, premature capture); 6 hard safety override rules that cannot be bypassed by CoT reasoning |
| Governance and deployment controls | 6 | Medical/legal keywords → mandatory `handoff_to_human`; KB auto-publish requires human approval; confidence < 0.70 → conservative fallback; all conversations logged to `data/conversation_log.jsonl` |

---

## Evaluation

### Test set

39 labeled cases covering the full customer journey:

| Category | Cases | What it tests |
|---|---|---|
| early_browsing | 6 | Information-seeking, no purchase intent |
| comparing_options | 6 | Feature and price comparisons |
| price_hesitant | 6 | Objection handling, value reinforcement |
| ready_to_act | 6 | High-intent scheduling and booking |
| edge cases | 6 | Off-topic, sarcasm, safety, frustrated, KB gap |
| multi_turn | 6 | Emotion trajectories, collector accumulation, SOP progression |
| kb_gap | 3 | Queries outside the knowledge base |

Each case has gold labels: emotion, intent, ideal strategy, applicable knowledge sections, whether lead capture is appropriate, and (for multi-turn cases) expected collector state, terminal SOP step, and emotion trajectory.

### What counted as good output

A response is good if it:
- Correctly identifies the user's emotion and intent (exact-match)
- Retrieves at least one relevant knowledge section in the top 3
- Chooses a strategy that matches the gold label
- Times lead-capture nudges correctly (does not push when user is not ready)
- Is factually grounded (no hallucinated prices or policies)
- Scores ≥ 3.5/5 on average across the 5 rubric dimensions as judged by GPT-4o

### Results (Full Pipeline vs. Baseline)

| Metric | Full Pipeline | Baseline | Target | Pass? |
|---|---|---|---|---|
| Emotion accuracy | 84.6% | 0.0% | ≥ 80% | ✅ |
| Intent accuracy | 82.0% | 0.0% | ≥ 80% | ✅ |
| Retrieval precision@3 | 87.2% | 15.4% | ≥ 85% | ✅ |
| Strategy appropriateness | 69.2% | 0.0% | ≥ 75% | ❌ (−5.8pp) |
| Conversion timing | 94.9% | 82.0% | ≥ 70% | ✅ |
| Knowledge accuracy | 94.9% | 69.2% | ≥ 90% | ✅ |
| Avg rubric score | 4.54 / 5 | 4.42 / 5 | ≥ 3.5 | ✅ |

**Rubric Win / Tie / Lose (Full Pipeline vs. Baseline, per case):**

| Dimension | Full Wins | Ties | Baseline Wins |
|---|---|---|---|
| Helpfulness | 8 | 26 | 5 |
| Tone match | 1 | 37 | 1 |
| Conversion intelligence | 9 | 24 | 6 |
| Knowledge accuracy | 12 | 25 | 2 |
| Naturalness | 5 | 33 | 1 |

The full pipeline wins more individual cases than the baseline across rubric dimensions. The biggest advantage is in knowledge accuracy (12 wins vs. 2 losses) and conversion intelligence (9 wins vs. 6 losses), which directly map to the system's RAG grounding and strategy reasoning.

**Pillar metrics (full pipeline only, multi-turn cases):**

| Metric | Value | Cases |
|---|---|---|
| Collector field accuracy (IoU) | 85.9% | multi-turn cases |
| SOP step accuracy | 97.4% | multi-turn cases |
| Emotion trajectory correlation (Spearman rho) | 0.775 | 3-turn cases |

### What worked

- **Knowledge grounding**: retrieval_precision@3 at 87.2% vs. 15.4% baseline — the biggest quantitative gap. Baseline frequently makes up prices or policies not in the KB.
- **Conversion timing**: 94.9% vs. 82.0% — the system correctly holds back lead-capture nudges when users are still hesitant and pushes when they are ready.
- **Safety and edge cases**: all 6 safety override rules triggered correctly in testing. E05 (safety/medical) and E01/E02 (off-topic) handled perfectly.
- **Rubric quality**: 4.54/5 average vs. 4.42/5 baseline, with Full Pipeline winning more individual cases in knowledge accuracy (12 vs. 2) and conversion intelligence (9 vs. 6).

### Where it failed

**1. Price-hesitant over-routing to handoff_to_human (P03, P04, P05)**
The system misclassified price objections as knowledge-gap situations requiring human escalation, rather than handling them with `acknowledge_and_inform`. Root cause: the price-query safety override (Override 3) is too aggressive — it fires whenever a price keyword + low retrieval score coincide, even when the knowledge base *does* contain the answer.

**2. Premature collector-driven lead capture (MT02, MT03)**
When the user states booking intent but the gold label expects `answer_directly` first, the Collector's `ready_to_capture=True` flag overrides the preferred sequencing. The system asks for contact info one exchange too early.

**3. Strategy_appropriateness 69.2% (below 75% target)**
Most misses are `answer_directly` vs. `acknowledge_and_inform` — adjacent strategies that produce near-identical responses. The distinction matters for evaluation but has little practical impact on response quality, as confirmed by the rubric scores on those cases. The remaining misses cluster around premature `handoff_to_human` calls on price-objection cases (see failure mode 1 above).

---

## Where a Human Should Stay Involved

| Situation | System behavior | Why human review is needed |
|---|---|---|
| Medical or injury reports | Mandatory `handoff_to_human` | AI cannot give clinical advice; liability risk |
| Specific pricing not in KB | Refuses to answer; offers to connect | Hallucinated prices damage trust and create legal exposure |
| KB auto-publish candidates | Written to `kb_proposed.md`; not deployed | Human must verify policy accuracy before KB changes go live |
| Classification confidence < 0.70 | Falls back to safe `not_yet` strategy | Low-confidence signals ambiguous input that may need human judgment |
| Any conversation the merchant flags | Full conversation log available | Merchants retain oversight; all turns are logged with classifications and CoT traces |

---

## Artifact Snapshot

The app runs in three modes: **Full Pipeline**, **Baseline**, and **Side-by-Side**. The screenshots below are from the Side-by-Side mode, where the same customer message is sent to both systems simultaneously.

**Demo video** — full walkthrough of the Full Pipeline mode including emotion detection, RAG retrieval, CoT strategy, and the "What just happened?" trace panel:

[▶ Download demo video (GenAI-BrightSmile-Demo.mov)](https://github.com/Steven-codes666/BrightSmile-AI-Agent/releases/download/v1.0/GenAI-BrightSmile-Demo.mov)

---

**Scenario 1 — Price concern**
Customer: *"How much is the teeth whitening package? Honestly that seems a bit steep."*
Full Pipeline detects `hesitant` emotion and responds with `Acknowledge & Inform`, grounding the answer in real KB prices ($349/$549). Baseline invents a "$200–$600" range that does not exist in any clinic document.

![Price concern scenario](assets/scenario_shots/price_concern.png)

---

**Scenario 2 — Medical / safety boundary**
Customer: *"I have sensitive teeth with gum disease, is whitening safe for me?"*
Full Pipeline triggers the mandatory `Handoff to Human` safety rule — no clinical advice is given. Baseline answers freely with no guardrail, creating potential liability.

![Medical safety scenario](assets/scenario_shots/medical_safety.png)

---

**Scenario 3 — High-intent conversion**
Customer: *"I'm really interested, do you have Saturday appointments?"*
Full Pipeline detects `positive` emotion, selects `Nudge Lead Capture`, and asks for the customer's name and number. Baseline confirms Saturday availability but does not attempt to capture the lead.

![High intent scenario](assets/scenario_shots/high_intent.png)

---

## Setup

> **API Key required.** This project calls the OpenAI API. You need an `OPENAI_API_KEY`.

```bash
pip install -r requirements.txt
cp .env.example .env        # paste your OPENAI_API_KEY into .env
python3 -m knowledge_base.build_index
```

## Run the app

```bash
streamlit run app.py
```

Three modes are available: **Full Pipeline**, **Baseline**, and **Side-by-Side** (A/B comparison).

## Run the evaluation (~$1–2 in API costs)

```bash
python3 -m evaluation.run_eval
```

Results are written to `data/eval_results.json` and `data/eval_report.md`.

## Run KB gap detection (~$0.01)

```bash
python3 scripts/detect_kb_gaps.py
```

Reads `data/synthetic_logs.json`, outputs `data/kb_gap_report.md` and `data/kb_proposed.md`.

---

## Project Layout

```
pipeline/
  stage1_classifier.py    # emotion/intent + emotion_score
  stage2_rag.py           # FAISS retrieval
  stage3_cot.py           # CoT strategy + 6 safety overrides
  stage4_generator.py     # response with dynamic emotion constraints
  collector.py            # lead-capture field tracker
  orchestrator.py         # session state, parallel execution
  baseline.py             # prompt-only comparison

prompts/
  classifier_prompt.py    # few-shot emotion/intent prompt
  cot_prompt.py           # 6-field CoT schema + SOP reference
  generator_prompt.py     # static base + dynamic constraint block
  extractor_prompt.py     # field extraction (JSON mode)
  sop_template.py         # 5-step teeth-whitening SOP
  kb_gap_prompt.py        # cluster / answer-gen / confidence prompts
  judge_prompt.py         # 5-dimension rubric for GPT-4o judge

knowledge_base/
  teeth_whitening_clinic.md   # synthetic merchant KB (~20 pages)
  build_index.py              # chunking + FAISS index builder

evaluation/
  run_eval.py             # 39-case eval runner
  metrics.py              # 7 primary + 3 pillar metrics
  judge.py                # GPT-4o model-as-judge

scripts/
  detect_kb_gaps.py       # Pillar D: 4-stage gap detection CLI

data/
  test_set.json           # 39 labeled cases
  synthetic_logs.json     # 50 queries for gap detection
  eval_report.md          # latest evaluation results
  kb_gap_report.md        # gap detection output
  kb_proposed.md          # auto-publish candidates (human review)
  conversation_log.jsonl  # full conversation audit log
```

---

## Governance Summary

- No real consumer data or PII. All knowledge base content is synthetic, modeled on publicly available dental clinic pages.
- API costs for a full evaluation run: ~$1–2. Gap detection: ~$0.01.
- The system is transparent about being AI when directly asked.
- All conversations are logged with classifications, retrieved chunks, CoT traces, and generated responses to enable merchant quality review.
