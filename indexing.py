import hashlib
import json
import os
import tempfile
import threading
import time
import chromadb
from fastapi import HTTPException
from langchain_chroma import Chroma
from langchain_core.documents import Document
from chunking import extract_pages, split_documents
from config import CHROMA_DIR, INDEX_VERSION, MARKDOWN_EXTRACT, MAX_INDEXES, MIN_CHARS_PER_PAGE, REGISTRY, SECTION_PREFIX, log
from models import OVEmbeddings, get_embeddings
from session import active_keys, readers, readers_lock

# ── PDF indexes (one Chroma collection per distinct PDF + settings) ──────────
# Everything goes through Chroma's public client: no private attributes, and
# collections are dropped by name, never by deleting the folder (which fails on
# Windows while Chroma holds its sqlite file open).

chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
registry: dict = {}
registry_lock = threading.Lock()


def coll_name(key: str) -> str:
    return f"doc_{key}"


def drop_index(key: str):
    try:
        chroma_client.delete_collection(coll_name(key))
    except Exception:
        log.debug("No collection %s to delete", key)


def save_registry():
    with registry_lock:
        tmp = REGISTRY.with_suffix(".tmp")
        tmp.write_text(json.dumps(registry), encoding="utf-8")
        os.replace(tmp, REGISTRY)       # atomic: a crash can't leave half a file


def load_registry():
    registry.clear()
    try:
        if REGISTRY.exists():
            registry.update(json.loads(REGISTRY.read_text(encoding="utf-8")))
    except Exception:
        log.warning("Ignoring unreadable %s", REGISTRY)
    stale = [k for k, v in registry.items() if v.get("version") != INDEX_VERSION]
    for k in stale:                      # indexes built by an older pipeline are never reused
        drop_index(k)
        registry.pop(k, None)
    if stale:
        log.info("Dropped %d index(es) built by an older pipeline version", len(stale))
        save_registry()


def doc_key(content: bytes, chunk_size: int, chunk_overlap: int, embedding: OVEmbeddings) -> str:
    h = hashlib.sha256(content)
    extractor = "md" if MARKDOWN_EXTRACT else "plain"
    # embedding.fingerprint was hashed once when the model loaded — not per upload
    h.update(f"|{chunk_size}|{chunk_overlap}|{INDEX_VERSION}|{extractor}|{SECTION_PREFIX}|{embedding.fingerprint}".encode())
    return h.hexdigest()[:24]


def open_store(key: str) -> Chroma:
    return Chroma(client=chroma_client, collection_name=coll_name(key),
                  embedding_function=get_embeddings())


def load_indexed_documents(key: str):
    """Chunks of an existing index, straight from Chroma — no PDF parsing."""
    data = chroma_client.get_collection(coll_name(key)).get(include=["documents", "metadatas"])
    docs = [Document(page_content=text, metadata=meta or {})
            for text, meta in zip(data["documents"], data["metadatas"])]
    docs.sort(key=lambda d: d.metadata.get("chunk_index", 0))
    return docs

def reuse_index(key: str, embedding=None):
    """Registry entry if this exact PDF + settings is already indexed *and intact*:
    the collection must hold exactly the number of chunks that were indexed."""
    entry = registry.get(key)
    if not entry or entry.get("status") != "ready":
        return None
    if embedding is not None and entry.get("embed_dim") != embedding.dim:
        log.warning("Cached index %s has embedding dimension %s, model gives %s; rebuilding",
                    key, entry.get("embed_dim"), embedding.dim)
        return None
    try:
        count = chroma_client.get_collection(coll_name(key)).count()
    except Exception:
        log.warning("Cached index %s is missing; rebuilding", key)
        return None
    if count != entry["chunks"]:
        log.warning("Cached index %s holds %d chunks, expected %d; rebuilding", key, count, entry["chunks"])
        return None
    entry["last_used"] = time.time()
    save_registry()
    return entry


def build_index(key: str, content: bytes, chunk_size: int, chunk_overlap: int, embedding) -> dict:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        pages, page_count = extract_pages(tmp_path)
    except Exception as e:
        raise HTTPException(500, f"Failed to read PDF: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    if not pages:
        raise HTTPException(400, "PDF appears to be empty or unreadable.")
    avg_chars = sum(len(p.page_content) for p in pages) / max(page_count, 1)
    if avg_chars < MIN_CHARS_PER_PAGE:
        log.warning("Only %.0f characters per page extracted: this looks like a scanned PDF "
                    "and OCR is not enabled, so answers will be poor.", avg_chars)

    chunks = split_documents(pages, chunk_size, chunk_overlap, document_id=key)
    if not chunks:
        raise HTTPException(400, "PDF contains no extractable text.")

    drop_index(key)                       # clear any partial leftovers under this key
    try:
        Chroma.from_documents(
            documents=chunks,
            embedding=embedding,
            ids=[c.metadata["chunk_id"] for c in chunks],
            collection_name=coll_name(key),
            client=chroma_client,
        )
        stored = chroma_client.get_collection(coll_name(key)).count()
        if stored != len(chunks):
            raise RuntimeError(f"stored {stored} of {len(chunks)} chunks")
    except Exception as e:
        log.exception("Indexing failed")
        drop_index(key)
        raise HTTPException(500, f"Indexing failed: {e}")

    now = time.time()
    registry[key] = {"pages": page_count, "chunks": len(chunks), "created": now,
                     "last_used": now, "version": INDEX_VERSION,
                     "embed_dim": embedding.dim, "status": "ready"}   # manifest: written only after validation
    save_registry()
    return registry[key]


def evict_old(keep: str):
    """Oldest-first eviction beyond MAX_INDEXES. Never touches the index being
    built, any session's active document, or an index a retrieval is reading."""
    extra = len(registry) - MAX_INDEXES
    if extra <= 0:
        return
    with readers_lock:
        busy = {k for k, n in readers.items() if n > 0}
    protected = busy | active_keys() | {keep}
    for k, meta in sorted(registry.items(), key=lambda kv: kv[1]["last_used"]):
        if extra <= 0:
            break
        if k in protected:
            continue
        drop_index(k)
        registry.pop(k, None)
        extra -= 1
    save_registry()