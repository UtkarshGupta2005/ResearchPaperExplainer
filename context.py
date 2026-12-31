import re
import threading
from fastapi import HTTPException
from langchain_core.documents import Document
from config import MAX_INPUT_TOKENS, MIN_EVIDENCE_TOKENS
from models import models
from prompts import SUMMARY, TEMPLATES
from session import format_history

tokenizer_lock = threading.Lock()

def count_tokens(llm, text: str) -> int:
    """Real token count from the LLM's own tokenizer; a conservative character
    estimate if the tokenizer can't be used."""
    try:
        with tokenizer_lock:
            if "tokenizer" not in models:
                models["tokenizer"] = llm.get_tokenizer()
            return int(models["tokenizer"].encode(text).input_ids.data.size)
    except Exception:
        return max(1, len(text) // 3)


EXCERPT_TAG_RE = re.compile(r"</?\s*excerpt\b[^>]*>?", re.I)


def render_excerpt(number: int, doc) -> str:
    """One delimited excerpt. Stray <excerpt> tags in the PDF are removed so a
    document can't close the block and write its own instructions."""
    text = EXCERPT_TAG_RE.sub("", doc.page_content)
    section = EXCERPT_TAG_RE.sub("", doc.metadata.get("section", "") or "").replace('"', "'")
    attrs = f'id="{number}" page="{doc.metadata.get("page_label", "?")}"'
    if section:
        attrs += f' section="{section}"'
    return f"<excerpt {attrs}>\n{text}\n</excerpt>"


def shingles(text: str, n: int = 8) -> set:
    words = text.lower().split()
    return {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def dedupe_docs(docs):
    """Drops repeated chunk ids and chunks that are (nearly) contained in one already kept."""
    seen, kept, kept_shingles = set(), [], []
    for d in docs:
        cid = d.metadata.get("chunk_id", d.metadata.get("chunk_index"))
        if cid in seen:
            continue
        sh = shingles(d.page_content)
        if any(len(sh & other) / len(sh) > 0.8 for other in kept_shingles):
            continue
        seen.add(cid)
        kept.append(d)
        kept_shingles.append(sh)
    return kept


def pack_context(llm, docs, budget: int, reading_order: bool):
    """(context text, docs actually used). `budget` is in tokens.
    Relevance order (factual/conceptual): add chunks best-first, skipping any that
    don't fit. Reading order (summary): thin the sample evenly, so the beginning
    and the conclusion both survive."""
    docs = dedupe_docs(docs)
    if not docs:
        return "", []
    costs = [count_tokens(llm, render_excerpt(i + 1, d)) + 2 for i, d in enumerate(docs)]
    if reading_order:
        idx = list(range(len(docs)))
        while len(idx) > 1 and sum(costs[i] for i in idx) > budget:
            n = len(idx) - 1
            idx = [idx[round(j * (len(idx) - 1) / (n - 1))] for j in range(n)] if n > 1 else [idx[0]]
        chosen = [docs[i] for i in idx]
    else:
        chosen, used = [], 0
        for d, cost in zip(docs, costs):
            if used + cost <= budget:
                chosen.append(d)
                used += cost
        if not chosen:                                   # even the best chunk is too long: cut it to fit
            limit = max(budget, MIN_EVIDENCE_TOKENS)
            text = docs[0].page_content[: limit * 3]
            while len(text) > 200 and count_tokens(llm, render_excerpt(1, Document(page_content=text, metadata=docs[0].metadata))) > limit:
                text = text[: int(len(text) * 0.8)]
            chosen = [Document(page_content=text, metadata=docs[0].metadata)]
    return "\n\n".join(render_excerpt(i + 1, d) for i, d in enumerate(chosen)), chosen


def build_prompt(llm, intent: str, docs, history, question: str):
    """(prompt, docs used, info). The whole prompt is held to MAX_INPUT_TOKENS;
    output tokens are reserved separately by the per-intent generation cap."""
    counter = lambda t: count_tokens(llm, t)
    template = TEMPLATES[intent]
    history_text = format_history(history, counter)
    overhead = counter(template.format(context="", history=history_text, question=question))
    budget = MAX_INPUT_TOKENS - overhead
    if budget < MIN_EVIDENCE_TOKENS and history_text != "(none)":    # history crowds out evidence: drop it
        history_text = "(none)"
        overhead = counter(template.format(context="", history=history_text, question=question))
        budget = MAX_INPUT_TOKENS - overhead
    if budget<MIN_EVIDENCE_TOKENS:
        raise HTTPException(status_code=400,detail="Question exceeds the available prompt budget")
    context, used = pack_context(llm, docs, budget, reading_order=(intent == SUMMARY))
    prompt=template.format(context=context or "(no evidence was retrieved)", history=history_text, question=question)
    input_tokens = counter(prompt)
    while input_tokens > MAX_INPUT_TOKENS and used:
        used = used[:-1]
        context = "\n\n".join(render_excerpt(i + 1, doc) for i, doc in enumerate(used))
        prompt = template.format(
        context=context or "(no evidence was retrieved)",
        history=history_text,
        question=question)
        input_tokens = counter(prompt)

    if input_tokens > MAX_INPUT_TOKENS or not used:
        raise HTTPException(
            status_code=400,
            detail="Insufficient prompt space for supporting evidence."
        )
    return prompt, used, {
        "input_tokens": counter(prompt), 
        "input_budget": MAX_INPUT_TOKENS,
        "evidence_budget": budget, 
        "chunks_retrieved": len(docs), 
        "chunks_used": len(used),
        "packed_context":context
    }