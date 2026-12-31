import math
import re
from collections import Counter
from time import perf_counter
import numpy as np
from config import DENSE_K, FINAL_K, HYBRID, RRF_K, SPARSE_K, SUMMARY_CHUNKS, log
from indexing import load_indexed_documents, open_store

# ── Sparse retrieval (BM25) + fusion ─────────────────────────────────────────

TOKEN_RE = re.compile(r"\w+(?:[.,\-−/]\w+)*", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens that keep numbers and symbols intact ("28.4",
    "10−9", "d_k", "n²") and also emit the parts of hyphenated / comma-grouped
    tokens ("self-attention" -> self, attention; "37,000" -> 37000)."""
    tokens = []
    for tok in TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", tok):
            tokens.append(tok.replace(",", ""))
        if any(c in tok for c in "-−/"):
            tokens.extend(p for p in re.split(r"[-−/]", tok) if p)
    return tokens


class SparseRetriever:
    """Okapi BM25 over the indexed chunks (idf in the always-positive form)."""

    def __init__(self, documents, k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(d.page_content)) for d in documents]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        doc_freq = Counter()
        for c in self.counts:
            doc_freq.update(c.keys())
        n = len(documents)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def invoke(self, question: str, k: int = 10):
        query = tokenize(question)
        scored = []
        for i, counts in enumerate(self.counts):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length) if self.avg_length else self.k1
            score = 0.0
            for term in query:
                f = counts.get(term)
                if f:
                    score += self.idf[term] * f * (self.k1 + 1) / (f + norm)
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [self.documents[i] for score, i in scored[:k]]


def reciprocal_rank_fusion(*rankings, limit: int, k: int = RRF_K):
    """score(d) = sum over rankings R of 1 / (k + rank_R(d)), rank starting at 1.
    Fuses positions, so dense similarities and BM25 scores never need to share a scale."""
    scores, first = {}, {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            cid = doc.metadata.get("chunk_id", doc.metadata.get("chunk_index"))
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            first.setdefault(cid, doc)
    ordered = sorted(scores, key=lambda c: scores[c], reverse=True)
    return [first[c] for c in ordered[:limit]]

def looks_like_references(doc) -> bool:
    return (len(re.findall(r"\[\d{1,3}\]", doc.page_content)) >= 4
            or doc.metadata.get("section", "").lower().startswith("references"))


class HybridRetriever:
    """Dense similarity + BM25, fused with reciprocal rank fusion."""

    def __init__(self, key: str):
        self.key = key
        self.store = open_store(key)
        self.documents = load_indexed_documents(key)    # persisted index -> BM25, no re-parse
        started = perf_counter()
        self.sparse = SparseRetriever(self.documents)
        log.info("BM25 built over %d chunks in %.3fs", len(self.documents), perf_counter() - started)

    def search(self, question: str, limit: int = FINAL_K):
        start = perf_counter()
        dense_docs = self.store.similarity_search(question, k=DENSE_K)
        dense_s = perf_counter() - start

        sparse_docs, sparse_s = [], 0.0
        if HYBRID:
            t = perf_counter()
            sparse_docs = self.sparse.invoke(question, k=SPARSE_K)
            sparse_s = perf_counter() - t

        t = perf_counter()
        results = reciprocal_rank_fusion(dense_docs, sparse_docs, limit=limit)
        fuse_s = perf_counter() - t

        top_dense = {d.metadata.get("chunk_index") for d in dense_docs[:3]}
        top_sparse = {d.metadata.get("chunk_index") for d in sparse_docs[:3]}
        info = {"dense_s": round(dense_s, 3), "sparse_s": round(sparse_s, 3), "fuse_s": round(fuse_s, 3),
                # dense and BM25 agree on nothing in their top 3 -> the question is "difficult"
                "disagree": bool(HYBRID and top_dense and top_sparse and not (top_dense & top_sparse))}
        log.info("Hybrid retrieval: %.3fs (dense %.3fs, sparse %.3fs, fuse %.4fs)",
                 perf_counter() - start, dense_s, sparse_s, fuse_s)
        return results, info

    def invoke(self, question: str, k: int = FINAL_K):
        return self.search(question, limit=k)[0]

    def summary_docs(self, max_chunks: int = SUMMARY_CHUNKS):
        """Chunks sampled evenly across the whole paper, in reading order."""
        if max_chunks<0:
            return []
        usable = [d for d in self.documents if not re.search(
            r"(?:^|>\s*)(?:\d+\.?\s*)?"
            r"(?:references|bibliography)\b",
            d.metadata.get("section", ""),
            re.I)
        ] or self.documents

        usable=sorted(usable,key=lambda d: d.metadata["chunk_index"])
        if len(usable) <= max_chunks:
            return usable

        patterns=[
            r"\babstract\b",
            r"\bintroduction\b",
            r"\b(?:method|methods|methodology|architecture)\b",
            r"\b(?:experiments?|experimental setup)\b",
            r"\b(?:results?|evaluation|performance)\b",
            r"\b(?:discussion|analysis)\b",
            r"\blimitations?\b",
            r"\b(?:conclusions?|future work)\b"
        ]

        selected={}
        for pattern in patterns:
            for doc in usable:
                index=doc.metadata["chunk_index"]
                if index in selected:
                    continue
                section=doc.metadata.get("section","")
                if re.search(pattern,section,re.I):
                    selected[index]=doc
                    break

            if len(selected)>=max_chunks:
                break

        remaining=[d for d in usable if d.metadata["chunk_index"] not in selected]
        slots=min(max_chunks-len(selected),len(remaining))
        if slots>0:
            positions=np.linspace(0,len(remaining)-1,slots,dtype=int)
            for pos in positions:
                doc=remaining[pos]
                selected[doc.metadata["chunk_index"]]=doc

        return [selected[i] for i in sorted(selected)]