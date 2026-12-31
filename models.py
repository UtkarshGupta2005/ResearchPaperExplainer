import hashlib
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from time import perf_counter
import openvino_genai as ov_genai
from fastapi import HTTPException
from langchain_core.embeddings import Embeddings
from config import CHROMA_DIR, EMBED_BATCH, EMBED_DEVICE, EMBED_DIR, EMBED_POOLING, LLM_DEVICE, LLM_DIR, OV_CACHE_DIR, QUERY_CACHE_SIZE, QUERY_INSTRUCTION, REGISTRY, RERANK_CANDIDATES, RERANK_DEVICE, RERANK_DIR, log

models: dict = {}
errors: dict = {}         # model key -> last load error (shown by /status)
load_seconds: dict = {}   # model key -> how long loading/compiling took
load_lock   = threading.Lock()
router_lock = threading.Lock()
gen_lock    = threading.Lock()   # LLMPipeline isn't safe to call concurrently
emb_lock    = threading.Lock()
rerank_lock = threading.Lock()

startup: dict = {"checks": {}}           # filled by preload(); read by /ready


def hash_model_files(model_dir: str) -> str:
    """Content hash of every file in the model folder. Computed once per loaded
    model (see OVEmbeddings), never per upload: it reads the whole .bin file."""
    h = hashlib.sha256()
    for f in sorted(Path(model_dir).iterdir()):
        if not f.is_file():
            continue
        h.update(f.name.encode())
        h.update(str(f.stat().st_size).encode())
        with open(f, "rb") as handle:
            while True:
                block = handle.read(4 << 20)
                if not block:
                    break
                h.update(block)
    return h.hexdigest()[:16]


class OVEmbeddings(Embeddings):
    """
    LangChain-compatible wrapper around openvino_genai.TextEmbeddingPipeline.

    - queries get an instruction prefix (BGE's recommended one by default),
      documents do not;
    - batch size, pooling and device are configurable;
    - query vectors are cached (follow-ups, routing and retrieval often embed
      the same string);
    - every call is timed — see performance();
    - `fingerprint` is a hash of the model files, computed once here.
    """

    def __init__(self, model_dir: str, device: str, batch_size: int = EMBED_BATCH,
                 pooling: str = EMBED_POOLING, query_instruction: str = QUERY_INSTRUCTION,
                 cache_size: int = QUERY_CACHE_SIZE):
        pooling_type = getattr(ov_genai.TextEmbeddingPipeline.PoolingType, pooling)
        self.pipe = ov_genai.TextEmbeddingPipeline(model_dir, device, pooling_type=pooling_type, normalize=True)
        self.device = device
        self.batch_size = max(1, batch_size)
        self.query_instruction = query_instruction
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.stats = {"doc_calls": 0, "docs": 0, "doc_seconds": 0.0, "query_calls": 0, "query_hits": 0, "query_seconds": 0.0}
        self.dim = len(self.pipe.embed_query("dimension probe"))    # stored in each index manifest

        if self.dim <= 0:
            raise RuntimeError("embedding model returned an empty vector")
        
        started = perf_counter()
        self.fingerprint = f"{hash_model_files(model_dir)}:{pooling}:norm"
        self.fingerprint_seconds = round(perf_counter() - started, 3)
        log.info("Embedding model fingerprint %s (hashed in %.2fs)", self.fingerprint, self.fingerprint_seconds)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        started = perf_counter()
        out: list[list[float]] = []
        with emb_lock:
            for i in range(0, len(texts), self.batch_size):   # keeps memory flat on long PDFs
                out.extend(self.pipe.embed_documents(texts[i:i + self.batch_size]))
        elapsed = perf_counter() - started
        self.stats["doc_calls"] += 1
        self.stats["docs"] += len(texts)
        self.stats["doc_seconds"] += elapsed
        if texts:
            log.info("Embedded %d chunks in %.2fs (%.1f chunks/s, batch=%d, %s)",
                     len(texts), elapsed, len(texts) / max(elapsed, 1e-9), self.batch_size, self.device)
        return out

    def embed_query(self, text: str) -> list[float]:
        key = self.query_instruction + text
        with emb_lock:
            self.stats["query_calls"] += 1
            if key in self.cache:
                self.cache.move_to_end(key)
                self.stats["query_hits"] += 1
                return list(self.cache[key])
            started = perf_counter()
            vector = self.pipe.embed_query(key)
            self.stats["query_seconds"] += perf_counter() - started
            self.cache[key] = list(vector)
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
            return list(vector)

    def performance(self) -> dict:
        s = self.stats
        misses = s["query_calls"] - s["query_hits"]
        return {
            "device": self.device,
            "batch_size": self.batch_size,
            "chunks_embedded": s["docs"],
            "chunks_per_second": round(s["docs"] / s["doc_seconds"], 1) if s["doc_seconds"] else None,
            "queries": s["query_calls"],
            "query_cache_hit_rate": round(s["query_hits"] / s["query_calls"], 2) if s["query_calls"] else None,
            "avg_query_ms": round(1000 * s["query_seconds"] / misses, 1) if misses else None,
            "fingerprint_seconds": self.fingerprint_seconds,
        }


def load_model(key: str, what: str, directory: str, factory, device: str):
    """Load a model once. `device` is only used for reporting here (the factory
    already knows it) so errors name the device that model was meant to run on."""
    with load_lock:
        if key not in models:
            if not Path(directory).is_dir():
                msg = (f"{what} model directory not found: '{directory}'. "
                       f"Export it once with optimum-cli — see the module docstring.")
                errors[key] = msg
                raise HTTPException(503, msg)
            try:
                started = perf_counter()
                models[key] = factory()
                load_seconds[key] = round(perf_counter() - started, 2)
                errors.pop(key, None)
                log.info("%s model loaded in %.2fs on %s", what, load_seconds[key], device)
            except Exception as e:
                log.exception("%s load failed", what)
                msg = f"Failed to load {what} model from '{directory}' on {device}: {e}"
                errors[key] = msg
                raise HTTPException(503, msg)
        return models[key]


def get_llm():
    return load_model("llm", "LLM", LLM_DIR,
                      lambda: ov_genai.LLMPipeline(LLM_DIR, LLM_DEVICE, CACHE_DIR=OV_CACHE_DIR),
                      LLM_DEVICE)


def get_embeddings() -> OVEmbeddings:
    return load_model("emb", "Embedding", EMBED_DIR,
                      lambda: OVEmbeddings(EMBED_DIR, EMBED_DEVICE), EMBED_DEVICE)


def get_reranker():
    return load_model("rerank", "Reranker", RERANK_DIR,
                      lambda: ov_genai.TextRerankPipeline(RERANK_DIR, RERANK_DEVICE, top_n=RERANK_CANDIDATES),
                      RERANK_DEVICE)


def check_storage() -> dict:
    """True/False per writable data folder. Failures are recorded in `errors`."""
    result = {}
    for label, path in (("chroma", CHROMA_DIR), ("ov_cache", OV_CACHE_DIR), ("registry", str(REGISTRY.parent))):
        try:
            folder = Path(path)
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / f".write_test_{uuid.uuid4().hex[:8]}"
            probe.write_text("ok")
            probe.unlink()
            result[label] = True
        except Exception as e:
            result[label] = False
            errors[f"storage:{label}"] = f"'{path}' is not writable: {e}"
    return result


def readiness() -> tuple[bool, dict]:
    """Ready = storage writable and both required models loaded. Optional parts only degrade."""
    storage = startup["checks"].get("storage")
    checks = {
        "storage": storage,
        "llm_loaded": "llm" in models,
        "embeddings_loaded": "emb" in models,
        "embedding_dim": startup["checks"].get("embedding_dim"),
        "router": "router" in models,
    }
    ok = bool(storage) and all(storage.values()) and checks["llm_loaded"] and checks["embeddings_loaded"]
    return ok, checks