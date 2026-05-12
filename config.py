"""Central configuration for the emotion-aware customer service agent."""
from pathlib import Path

ROOT = Path(__file__).parent

# ── Model backend ──────────────────────────────────────────────────────
# Set USE_LOCAL_MODEL = True to run the pipeline against a local Ollama
# model instead of OpenAI.  The judge and embeddings always use OpenAI
# (judge quality matters; FAISS index is already built with OpenAI vectors).
#
USE_LOCAL_MODEL = False  # gpt-4o-mini for both eval and demo — consistent, fast, matches README
LOCAL_CHAT_MODEL = "llama3.1:8b"     # any model served by `ollama serve`
LOCAL_BASE_URL   = "http://localhost:11434/v1"
LOCAL_API_KEY    = "ollama"           # Ollama ignores the key but SDK requires one

CHAT_MODEL  = LOCAL_CHAT_MODEL if USE_LOCAL_MODEL else "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"   # always OpenAI — index already built
JUDGE_MODEL = "gpt-4o"                  # always OpenAI — quality-critical

# OpenAI pricing (USD per 1M tokens)
PRICING = {
    "gpt-4o-mini": {"input": 0.150, "output": 0.600},
    "gpt-4o":      {"input": 2.500, "output": 10.000},
    "text-embedding-3-small": {"input": 0.020, "output": 0.0},
    # Local models — zero API cost; track as $0
    LOCAL_CHAT_MODEL: {"input": 0.0, "output": 0.0},
}

# Retrieval
TOP_K = 3
RETRIEVAL_LOW_CONFIDENCE = 0.35  # cosine sim threshold; below this we treat retrieval as weak

# Stage 3 thresholds
CLASSIFICATION_LOW_CONFIDENCE = 0.7  # below this -> safe / not_yet

# Pillar B (collector) — score >= threshold triggers nudge_lead_capture
COLLECTOR_READY_THRESHOLD = 0.70

# Pillar D (KB gap detection)
KB_GAP_RETRIEVAL_THRESHOLD = 0.40   # top retrieval score below this -> gap candidate
KB_AUTO_PUBLISH_CONFIDENCE = 0.85   # confidence above this -> auto-publish candidate

# Pillar A (multi-turn emotion) — signed valence ranges per emotion label.
# Used as a fallback if the LLM's emotion_score is missing or out-of-range.
EMOTION_VALENCE_TABLE = {
    "positive":   ( 0.50,  1.00),
    "neutral":    (-0.10,  0.10),
    "hesitant":   (-0.60, -0.30),
    "frustrated": (-0.90, -0.60),
    "urgent":     (-0.30,  0.00),
}

# Paths
DATA_DIR = ROOT / "data"
KB_DIR = ROOT / "knowledge_base"
KB_FILE = KB_DIR / "teeth_whitening_clinic.md"
FAISS_PATH = DATA_DIR / "faiss.index"
CHUNKS_PATH = DATA_DIR / "chunks.json"
CONVERSATION_LOG = DATA_DIR / "conversation_log.jsonl"
COST_LOG = DATA_DIR / "cost_log.jsonl"
TEST_SET_PATH = DATA_DIR / "test_set.json"
EVAL_RESULTS_PATH = DATA_DIR / "eval_results.json"
EVAL_REPORT_PATH = DATA_DIR / "eval_report.md"

# Pillar D artifacts
SYNTHETIC_LOGS_PATH = DATA_DIR / "synthetic_logs.json"
KB_GAP_REPORT_PATH = DATA_DIR / "kb_gap_report.md"
KB_PROPOSED_PATH = DATA_DIR / "kb_proposed.md"
KB_GAP_RESULTS_PATH = DATA_DIR / "kb_gap_results.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
