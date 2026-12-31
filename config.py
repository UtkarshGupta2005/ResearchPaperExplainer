import logging
import os
from pathlib import Path

log = logging.getLogger("rag")
if not log.handlers:                       # make the timing lines visible under uvicorn
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s rag: %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False

# ── Config ────────────────────────────────────────────────────────────────────

def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def env_flag(name: str, default: bool = True) -> bool:
    value=os.environ.get(name)
    return default if value is None else value.strip().lower() not in ("0", "false", "off", "no")


BASE_DIR=Path(__file__).resolve().parent
DATA_DIR=Path(os.environ.get("RAG_DATA_DIR", str(BASE_DIR))).expanduser().resolve()


def env_path(name: str, default: Path) -> str:
    """Env override or default. Relative values resolve against the app folder, not the cwd."""
    raw=os.environ.get(name)
    path=Path(raw).expanduser() if raw else default
    return str(path if path.is_absolute() else BASE_DIR / path)


CHROMA_DIR=str(DATA_DIR / "Chroma_db")
REGISTRY=DATA_DIR / "doc_registry.json"   # which indexes exist (pages/chunks/last used)
LLM_DIR=env_path("OV_LLM_DIR",    BASE_DIR / "ov_models" / "llm")
EMBED_DIR=env_path("OV_EMBED_DIR",  BASE_DIR / "ov_models" / "embedding")
RERANK_DIR=env_path("OV_RERANK_DIR", BASE_DIR / "ov_models" / "reranker")
OV_CACHE_DIR=str(DATA_DIR / "ov_cache")        # persists compiled kernels to disk across restarts
STATIC_DIR=BASE_DIR / "static"

OV_DEVICE=os.environ.get("OV_DEVICE", "AUTO")
LLM_DEVICE=os.environ.get("OV_LLM_DEVICE", OV_DEVICE)        # each model can run on its own device
EMBED_DEVICE=os.environ.get("OV_EMBED_DEVICE", OV_DEVICE)
RERANK_DEVICE=os.environ.get("OV_RERANK_DEVICE", OV_DEVICE)

EMBED_POOLING=os.environ.get("OV_EMBED_POOLING", "CLS").upper()   # BGE = CLS; Qwen3-Embedding = LAST_TOKEN
EMBED_BATCH=env_int("OV_EMBED_BATCH", 16)
QUERY_INSTRUCTION=os.environ.get("OV_QUERY_INSTRUCTION", "Represent this sentence for searching relevant passages: ")
QUERY_CACHE_SIZE=1024

HYBRID=env_flag("RAG_HYBRID", True)      # False = dense search only (for A/B tests)
MARKDOWN_EXTRACT=env_flag("RAG_MARKDOWN", True)    # False = plain PyMuPDF text (for A/B tests)
ROUTING=env_flag("RAG_ROUTING", True)     # False = factual prompt for everything
SECTION_PREFIX=env_flag("RAG_SECTION_PREFIX", True)
RERANK_MODE=os.environ.get("RERANK_MODE", "all").strip().lower()   # off | selective | all

DENSE_K=env_int("DENSE_K", 10)
SPARSE_K=env_int("SPARSE_K", 10)
FINAL_K=env_int("FINAL_K", 5)             # chunks that reach the prompt
RERANK_CANDIDATES=env_int("RERANK_CANDIDATES", 10)  # fused candidates handed to the reranker
RRF_K=60                                # reciprocal-rank-fusion smoothing constant
SUMMARY_CHUNKS=env_int("SUMMARY_CHUNKS", 10)     # chunks sampled across the paper for summaries

ROUTE_MIN_SIM=env_float("ROUTE_MIN_SIM", 0.5)        # below this, fall back to the factual prompt
ROUTE_SUMMARY_BOOST=env_float("ROUTE_SUMMARY_BOOST", 0.1)  # added when the wording is an explicit summary request
ROUTE_CONCEPTUAL_BOOST=env_float("ROUTE_CONCEPTUAL_BOOST",0.04)

MAX_HISTORY_TURNS=3         # earlier Q/A pairs shown to the model
HISTORY_ANSWER_CHARS=300       # each earlier answer is trimmed to this
MAX_NEW_TOKENS=env_int("MAX_NEW_TOKENS", 160)                       # factual answers
MAX_NEW_TOKENS_CONCEPTUAL=env_int("MAX_NEW_TOKENS_CONCEPTUAL", 384)
MAX_NEW_TOKENS_SUMMARY=env_int("MAX_NEW_TOKENS_SUMMARY", 576)
MAX_INPUT_TOKENS=env_int("MAX_INPUT_TOKENS", 3072)    # whole prompt: template + history + question + evidence
HISTORY_MAX_TOKENS=env_int("HISTORY_MAX_TOKENS", 256)   # oldest turns are dropped first
MIN_EVIDENCE_TOKENS=256       # evidence always gets at least this much room
MAX_INDEXES=30        # cached PDF indexes kept on disk (oldest evicted)
MIN_CHUNK_CHARS=25
MAX_HEADING_CHARS=120       # longer "headings" are really bold paragraphs
INDEX_VERSION="hybrid5" # bump to force every PDF to be re-indexed (hybrid3: + document_id/chunk_id/page_start/page_end)

# Input limits, bounded execution, access control
MAX_UPLOAD_MB=env_int("MAX_UPLOAD_MB", 50)
MAX_PDF_PAGES=env_int("MAX_PDF_PAGES", 300)
MAX_QUESTION_CHARS=env_int("MAX_QUESTION_CHARS", 2000)
MIN_CHARS_PER_PAGE=200                               # average below this suggests a scan (OCR is not enabled)
MAX_SESSIONS=env_int("MAX_SESSIONS", 16)
MAX_PENDING=env_int("MAX_PENDING", 2)         # answers running or waiting; more get 429
QUEUE_TIMEOUT_S=env_float("QUEUE_TIMEOUT_S", 90.0)    # longest wait for the model
GEN_TIMEOUT_S=env_float("GEN_TIMEOUT_S", 180.0)     # longest time spent generating one answer
LLM_TEMPERATURE=env_float("LLM_TEMPERATURE", 0.0)     # 0 = greedy decoding
API_KEY=os.environ.get("RAG_API_KEY", "").strip()   # empty = no auth (local use only)
CORS_ORIGINS=[o.strip() for o in os.environ.get("RAG_CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",") if o.strip()]