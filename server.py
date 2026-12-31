"""
RAG Agent — FastAPI + OpenVINO GenAI, serving the PaperMind page.

The page keeps chat history (and the PDFs themselves) in the browser and talks
to this server with four calls:

    POST   /upload   multipart: file, chunk_size, chunk_overlap (+ ignored llm_model, embed_model)
    POST   /chat     {"question": "..."}  -> streamed plain text
    DELETE /memory   forget the conversation, keep the document
    DELETE /reset    unload the document

Pipeline per question:  intent routing (embedding similarity, no LLM call)
  -> factual / conceptual: hybrid retrieval (dense + BM25, fused with RRF),
     optional cross-encoder reranking -> task-specific prompt -> LLM
  -> summary: chunks sampled across the whole paper -> summary prompt -> LLM

Indexes are keyed on (PDF bytes + chunk settings + extractor + embedding-model
hash), so re-uploading the same PDF (which the page does on every chat switch)
reuses the stored index instead of re-embedding.

One-time setup — export the models to OpenVINO IR format (needs a few GB of
disk and pulls torch/transformers, but those aren't needed to *run* the server):

    pip install --upgrade-strategy eager "optimum[openvino,nncf]"

    optimum-cli export openvino --model Qwen/Qwen3-4B-Instruct-2507 --weight-format int4 ./ov_models/llm
    optimum-cli export openvino --model BAAI/bge-small-en-v1.5 --task feature-extraction ./ov_models/embedding

    # optional, only if you enable reranking (RERANK_MODE=selective|all):
    optimum-cli export openvino --model cross-encoder/ms-marco-MiniLM-L6-v2 --task text-classification ./ov_models/reranker

Run with:  uvicorn server:app --reload --port 8000
Open:      http://localhost:8000

Environment variables (all optional):
  Models / devices   OV_LLM_DIR OV_EMBED_DIR OV_RERANK_DIR
                     OV_DEVICE (default AUTO), OV_LLM_DEVICE, OV_EMBED_DEVICE, OV_RERANK_DEVICE
  Embeddings         OV_EMBED_POOLING (CLS|MEAN|LAST_TOKEN, default CLS), OV_EMBED_BATCH (32),
                     OV_QUERY_INSTRUCTION (BGE's default query instruction)
  A/B switches       RAG_HYBRID=1 (0 = dense only), RAG_MARKDOWN=1 (0 = plain PDF text),
                     RAG_ROUTING=1 (0 = every question uses the factual prompt),
                     RERANK_MODE=off|selective|all (default off)
  Paths              RAG_DATA_DIR (Chroma_db, registry, ov_cache; default: this folder).
                     Relative paths always resolve against this file, never the cwd.
  Token budgets      MAX_INPUT_TOKENS (3072), HISTORY_MAX_TOKENS (500),
                     MAX_NEW_TOKENS (256, factual), MAX_NEW_TOKENS_CONCEPTUAL (512),
                     MAX_NEW_TOKENS_SUMMARY (640), LLM_TEMPERATURE (0 = greedy)
  Limits             MAX_UPLOAD_MB (50), MAX_PDF_PAGES (300), MAX_QUESTION_CHARS (2000),
                     MAX_SESSIONS (32), MAX_PENDING (3), QUEUE_TIMEOUT_S (90), GEN_TIMEOUT_S (180)
  Access             RAG_API_KEY (if set, every call except /health, /ready, / needs X-API-Key),
                     RAG_CORS_ORIGINS (comma list; default localhost:8000 only)
  Sessions           Optional X-Session-Id header (A-Z a-z 0-9 _ -, <=64 chars). Without it every
                     client shares the "default" session, exactly as before.

Probes: GET /health (process is up), GET /ready (models loaded + storage writable, else 503).

Hardware note: OpenVINO's GPU plugin only talks to Intel GPUs. "AUTO" picks the
best Intel GPU it finds and falls back to CPU.
"""

import hmac
import threading
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from config import API_KEY, CORS_ORIGINS, EMBED_DEVICE, HYBRID, LLM_DEVICE, MARKDOWN_EXTRACT, MAX_INPUT_TOKENS, MAX_PENDING, MAX_QUESTION_CHARS, MAX_UPLOAD_MB, OV_DEVICE, RERANK_DEVICE, RERANK_MODE, ROUTING, STATIC_DIR, log
from context import build_prompt, count_tokens
from generation import StreamError, stream_ov
from indexing import build_index, doc_key, evict_old, load_registry, reuse_index
from metrics import latency, latency_summary, metrics
from models import check_storage, errors, gen_lock, get_embeddings, get_llm, get_reranker, load_seconds, models, readiness, startup
from prompts import NEW_TOKENS
from reranker import select_context
from retrieval import HybridRetriever
from router import classify_intent, get_router
from session import SESSION_RE, State, contextualize_query, get_session, index_lock, inflight, inflight_lock, reading, sessions, state_lock
from validation import PDF_MIME_TYPES, validate_citations, validate_pdf

def preload():
    """Compile and warm every model at startup so the first question isn't the
    one that pays for it. A failure is logged; it surfaces properly on first use
    and keeps /ready at 503."""
    startup["checks"]["storage"] = check_storage()
    try:
        embedding = get_embeddings()
        embedding.embed_query("Research paper")
        startup["checks"]["embedding_dim"] = embedding.dim
        get_router()

        llm = get_llm()
        with gen_lock:
            llm.generate(
                "Reply with OK.",
                max_new_tokens=4,
                do_sample=False
            )

        if RERANK_MODE != "off":
            get_reranker().rerank("warm-up", ["warm-up passage one", "warm-up passage two"])

        log.info("Model warm-up completed")

    except Exception:
        log.exception("Model warm-up failed")

# ── App ───────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=preload, daemon=True).start()
    yield

load_registry()
app = FastAPI(title="RAG Agent", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"],
                   allow_headers=["*"], expose_headers=["X-Intent", "X-Conversation-Id"])

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def require_key(x_api_key: Optional[str] = Header(None)):
    """No-op unless RAG_API_KEY is set."""
    if API_KEY and not (x_api_key and hmac.compare_digest(x_api_key.encode(), API_KEY.encode())):
        raise HTTPException(401, "Missing or invalid API key.")


def session_dep(x_session_id: Optional[str] = Header(None)) -> State:
    """The caller's session. Clients that send no X-Session-Id share 'default' (the old behaviour)."""
    session_id = x_session_id or "default"
    if not SESSION_RE.match(session_id):
        raise HTTPException(400, "Invalid X-Session-Id (use up to 64 letters, digits, '_' or '-').")
    return get_session(session_id)


@app.get("/", response_class=HTMLResponse)
def serve_gui():
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h2>index.html not found in /static</h2>", 404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    """Liveness: the process is up and serving."""
    return {"status": "alive"}


@app.get("/ready")
def ready():
    """Readiness: 200 only when storage is writable and the LLM and embedding models are loaded."""
    ok, checks = readiness()
    return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)

@app.get("/status", dependencies=[Depends(require_key)])
def status(state: State = Depends(session_dep)):
    embedding = models.get("emb")
    ok, checks = readiness()
    return {
        "loaded": state.retriever is not None,
        "ready": ok,
        "pdf_name": state.pdf_name,
        "pages": state.pages,
        "chunk_count": state.chunks,
        "turn_count": len(state.history),
        "conversation_id": state.conversation_id,
        "device": OV_DEVICE,
        "devices": {"llm": LLM_DEVICE, "embedding": EMBED_DEVICE, "reranker": RERANK_DEVICE},
        "llm_loaded": "llm" in models,
        "embeddings_loaded": "emb" in models,
        "checks": checks,
        "sessions": len(sessions),
        "errors": dict(errors),
        "load_seconds": dict(load_seconds),
        "embedding_performance": embedding.performance() if embedding else None,
        "latency": latency_summary(),
        "settings": {"hybrid": HYBRID, "markdown_extraction": MARKDOWN_EXTRACT, "routing": ROUTING,
                     "rerank_mode": RERANK_MODE, "max_input_tokens": MAX_INPUT_TOKENS,
                     "max_new_tokens": NEW_TOKENS},
        "last_request": metrics["last_request"],
    }


class RouteRequest(BaseModel):
    question: str = Field(..., max_length=MAX_QUESTION_CHARS)


@app.post("/route", dependencies=[Depends(require_key)])
def route(req: RouteRequest):
    """Which prompt a question would get, and the similarity scores — for calibrating the router."""
    intent, scores = classify_intent(req.question)
    return {"intent": intent, "scores": scores}

# Plain `def`, not `async def`: FastAPI runs it in a worker thread, so a long
# indexing job doesn't freeze every other request.
@app.post("/upload", dependencies=[Depends(require_key)])
def upload(
    file: UploadFile = File(...),
    llm_model: str = Form(""),          # sent by the page's dropdowns; the models are fixed by
    embed_model: str = Form(""),        # OV_LLM_DIR / OV_EMBED_DIR, so these two are ignored
    chunk_size: int = Form(800),
    chunk_overlap: int = Form(100),
    state: State = Depends(session_dep),
):
    name = file.filename or ""
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    if (file.content_type or "").lower() not in PDF_MIME_TYPES:
        raise HTTPException(415, f"Unsupported content type '{file.content_type}'.")
    if not 100 <= chunk_size <= 4000:
        raise HTTPException(400, "Chunk size must be between 100 and 4000 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise HTTPException(400, "Chunk overlap must be at least 0 and smaller than chunk size.")

    limit = MAX_UPLOAD_MB << 20
    content = file.file.read(limit + 1)             # never reads more than limit + 1 bytes
    if not content:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(content) > limit:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    validate_pdf(content)

    embedding = get_embeddings()
    key = doc_key(content, chunk_size, chunk_overlap, embedding)
    with index_lock:
        entry = reuse_index(key, embedding)
        cached = entry is not None
        if entry is None:
            entry = build_index(key, content, chunk_size, chunk_overlap, embedding)
        retriever = HybridRetriever(key)
        with state_lock:                 # only now does this session's document change
            state.retriever = retriever
            state.key = key
            state.pdf_name = name
            state.pages = entry["pages"]
            state.chunks = entry["chunks"]
            state.new_conversation()
            conversation_id = state.conversation_id
        evict_old(keep=key)

    return {"status": "ok", "pdf_name": name, "pages": entry["pages"],
            "chunks": entry["chunks"], "cached": cached, "conversation_id": conversation_id}


@app.delete("/reset", dependencies=[Depends(require_key)])
def reset(state: State = Depends(session_dep)):
    """Unload this session's document. Its index stays on disk, so opening that chat again
    (which re-uploads the same PDF) is instant."""
    with state_lock:
        state.unload()
    return {"status": "reset"}


@app.delete("/memory", dependencies=[Depends(require_key)])
def clear_memory(state: State = Depends(session_dep)):
    """Forget this session's conversation, keep its document loaded."""
    with state_lock:
        if state.retriever is not None:
            state.new_conversation()
        else:
            state.history.clear()
        conversation_id = state.conversation_id
    return {"status": "memory cleared", "conversation_id": conversation_id}

# ── Chat ──────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(..., max_length=MAX_QUESTION_CHARS)
    remember: bool = True      # False = stateless: no history in, nothing saved (eval_rag.py)


@app.post("/chat", dependencies=[Depends(require_key)])
def chat(req: ChatRequest, state: State = Depends(session_dep)):
    question = req.question.strip()
    if not question:
        raise HTTPException(400, "Question is empty.")
    with state_lock:
        retriever, conv_id = state.retriever, state.conversation_id
        history_snapshot = list(state.history) if req.remember else []
    if retriever is None:
        raise HTTPException(400, "No document loaded. Upload a PDF first.")
    with inflight_lock:
        busy = inflight["n"] >= MAX_PENDING
    if busy:
        raise HTTPException(429, "Too many questions in progress. Try again shortly.",
                            headers={"Retry-After": "10"})

    started = perf_counter()
    llm = get_llm()
    intent, scores = classify_intent(question)
    search_query = contextualize_query(question, history_snapshot)
    try:
        with reading(retriever.key):
            docs, info = select_context(retriever, intent, search_query)
    except HTTPException:
        raise
    except Exception as e:
        log.exception("Retrieval failed")
        raise HTTPException(500, f"Retrieval failed: {e}")

    prompt, used_docs, prompt_info = build_prompt(llm, intent, docs, history_snapshot, question)
    info.update(prompt_info)
    max_new = NEW_TOKENS[intent]
    retrieval_s = perf_counter() - started
    log.info("Question routed to %s %s; %d/%d chunks in %d/%d input tokens; setup %.2fs",
             intent, scores, len(used_docs), len(docs), prompt_info["input_tokens"], MAX_INPUT_TOKENS, retrieval_s)

    def stream():
        with inflight_lock:
            inflight["n"] += 1
        full, first_token_s = "", None
        try:
            try:
                for chunk in stream_ov(llm, prompt, max_new):
                    if first_token_s is None:
                        first_token_s = perf_counter() - started
                    full += chunk
                    yield chunk.encode("utf-8")
            except StreamError as e:
                yield f"\n\n[Error from OpenVINO: {e}]".encode("utf-8")
                return
            total_s = perf_counter() - started
            out_tokens = count_tokens(llm, full) if full else 0
            decode_s = (total_s - first_token_s if first_token_s is not None else 0.0)
            tokens_per_s = (round((out_tokens - 1) / decode_s, 2) if decode_s > 0 and out_tokens > 1 else None)
            citations = validate_citations(full, used_docs)
            if citations["unsupported"]:
                log.warning("Answer cites pages that were not in its evidence: %s",citations["unsupported"])
            record = {
                    "ttft_s": round(first_token_s if first_token_s is not None else total_s, 3),
                    "total_s": round(total_s, 3),
                    "decode_s": round(decode_s, 3),
                    "tokens_per_s": tokens_per_s
                    }
            latency.append(record)
            metrics["last_request"] = {
                "intent": intent, 
                "scores": scores, 
                "retrieval": info,
                "setup_s": round(retrieval_s, 3), 
                "output_tokens": out_tokens,
                "max_new_tokens": max_new, 
                "citations": citations, 
                **record
            }
            log.info("Answer done: ttft %.2fs total %.2fs, %d tokens", record["ttft_s"], total_s, out_tokens)
            if req.remember and full.strip():
                with state_lock:
                    if state.conversation_id == conv_id:     # not cleared, reset or replaced mid-answer
                        state.history.append((question, full))
        finally:
            with inflight_lock:
                inflight["n"] -= 1

    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8", headers={"X-Intent": intent, "X-Conversation-Id": conv_id or ""})