from time import perf_counter
from config import FINAL_K, HYBRID, RERANK_CANDIDATES, RERANK_MODE, SUMMARY_CHUNKS, log
from models import get_reranker, rerank_lock
from prompts import CONCEPTUAL, SUMMARY
from retrieval import HybridRetriever

# ── Reranking (optional, conditional) ────────────────────────────────────────

def should_rerank(intent: str, info: dict) -> bool:
    if RERANK_MODE == "all":
        return True
    if RERANK_MODE == "selective":
        return intent == CONCEPTUAL or bool(info.get("disagree"))
    return False


def rerank_docs(question: str, docs, limit: int):
    """Cross-encoder rerank of the fused candidates; the reranker is created once.
    If it can't be used the request still succeeds with the fused order."""
    if not docs:
        return [], False
    try:
        reranker = get_reranker()
        started = perf_counter()
        with rerank_lock:
            ranked = reranker.rerank(question, [d.page_content for d in docs])

        if not ranked:
            return docs[:limit], False

        selected=[docs[i] for i,score in ranked[:limit]]
        log.info("Rerank: %d -> %d chunks in %.3fs", len(docs), len(selected), perf_counter() - started)
        return selected, True
    except Exception as e:
        log.warning("Reranking skipped: %s", getattr(e, "detail", e))
        return docs[:limit], False


def select_context(retriever: HybridRetriever, intent: str, search_query: str):
    """Chunks for the prompt, plus what happened (for logs and /status)."""
    if intent == SUMMARY:
        docs = retriever.summary_docs(SUMMARY_CHUNKS)
        return docs, {"strategy": "summary-sample", "chunks": len(docs)}
    candidates, info = retriever.search(search_query, limit=RERANK_CANDIDATES)
    if should_rerank(intent, info):
        docs, info["reranked"] = rerank_docs(search_query, candidates, FINAL_K)
    else:
        docs, info["reranked"] = candidates[:FINAL_K], False
    info["strategy"] = "hybrid" if HYBRID else "dense"
    info["chunks"] = len(docs)
    return docs, info