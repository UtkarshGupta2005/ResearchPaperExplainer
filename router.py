import re
from time import perf_counter
import numpy as np
from config import ROUTE_CONCEPTUAL_BOOST, ROUTE_MIN_SIM, ROUTE_SUMMARY_BOOST, ROUTING, log
from models import OVEmbeddings, get_embeddings, load_seconds, models, router_lock
from prompts import CONCEPTUAL, FACTUAL, SUMMARY

# Example questions per intent. The router embeds these once and classifies a
# new question by cosine similarity — no extra LLM call. The three suggestion
# chips on the page are included on purpose.
INTENT_PROTOTYPES = {

    FACTUAL: [
        "How many layers does the model contain?",
        "What score did the model achieve on the test dataset?",
        "Which optimizer was used during training?",
        "What learning rate was selected?",
        "Which dataset was used for evaluation?",
        "What is the dropout probability?",
        "How many trainable parameters does the model have?",
        "What batch size was used during training?",
        "What is the hidden representation dimension?",
        "How long did training take?",
        "Which hardware was used for training?",
        "Who are the authors of the paper?",
        "What value is reported in the experimental results table?",
        "What is the computational complexity of this operation?",
        "What mathematical formula is used to calculate the score?",
        "Which encoding technique was used in the proposed model?",
        "What numerical result was obtained by the baseline model?",
        "Which experimental configuration achieved the highest accuracy?",
    ],

    CONCEPTUAL: [
        "Explain the architecture.",
        "What are the main contributions and why are they important?",
        "Explain how the proposed mechanism works.",
        "Why did the authors choose this approach?",
        "How does the proposed method differ from previous approaches?",
        "What is the intuition behind this technique?",
        "Explain how the training procedure works.",
        "What problem does the paper address and why does it matter?",
        "How do the different components interact with each other?",
        "Why is this mathematical operation necessary?",
        "Explain the meaning of the variables in this equation.",
        "How does this technique improve computational efficiency?",
        "What are the advantages and disadvantages of this approach?",
        "Why does this method perform better than the baseline?",
        "Explain the relationship between these two mechanisms.",
        "What limitations affect the proposed methodology?",
        "How does this approach handle long-range dependencies?",
        "Explain the reasoning behind the experimental findings.",
    ],

    SUMMARY: [
        "Summarize this paper.",
        "Give me an overview of the entire research paper.",
        "Summarize the key points of the paper.",
        "What is this paper about?",
        "Provide a brief summary of the complete document.",
        "Explain the entire paper from start to finish.",
        "Give me a TL;DR of this research paper.",
        "Summarize the contributions, methodology and findings.",
        "Write a concise research briefing covering the entire study.",
        "Condense the complete paper into five key takeaways.",
        "Prepare an abstract of the research article.",
        "Provide a comprehensive overview of the research study.",
        "Synthesize the research problem, approach and conclusions.",
        "Give an executive summary of the document.",
        "Summarize the paper for someone unfamiliar with the research.",
        "Prepare a structured summary of the complete research article.",
        "What should a reader remember after reading this paper?",
        "Summarize the motivation, experiments, results and limitations.",
    ],
}

SUMMARY_RE = re.compile(
    r"\b(?:"
    r"summari[sz]e|"
    r"summary|"
    r"overview|"
    r"tl;?\s*dr|"
    r"condense|"
    r"synthesi[sz]e|"
    r"key takeaways|"
    r"research briefing|"
    r"executive summary|"
    r"(?:whole|entire|complete|full)\s+"
    r"(?:paper|document|article|study)"
    r")\b",
    re.I
)

CONCEPTUAL_RE = re.compile(
    r"^\s*(?:"
    r"why\b|"
    r"explain\b|"
    r"describe how\b|"
    r"how (?:does|do|is|are)\b|"
    r"what is the purpose\b|"
    r"what is the role\b|"
    r"what is the intuition\b|"
    r"compare\b|"
    r"contrast\b|"
    r"distinguish\b|"
    r"what is the difference\b|"
    r"what is the distinction\b"
    r")",
    re.I
)

# ── Intent routing (embedding similarity — no LLM call) ──────────────────────

def cosine(a, b) -> float:
    a=np.asarray(a,dtype=np.float64)
    b=np.asarray(b,dtype=np.float64)

    if a.ndim!=1 or b.ndim!=1:
        raise ValueError("Expected one-dimensional embeddings")

    if a.ndim==0 or b.ndim==0:
        raise ValueError("Empty embeddings are not allowed")

    if a.shape!=b.shape:
        raise ValueError(f"Embedding dimension mismatch: {a.shape} and {b.shape}")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Embedding contains NaN or infinity")

    na=np.linalg.norm(a)
    nb=np.linalg.norm(b)

    if na==0 or nb==0:
        return 0.0

    similarity=np.dot(a/na, b/nb)
    return float(np.clip(similarity,-1.0,1.0))

TARGETED_RE=re.compile(r"\b(?:tables?|figures?|fig|sections?|eq|"
    r"appendix|pages?|algorithms?|theorems?)\b|§",
    re.I)

WHOLE_SUMMARY_RE=re.compile(r"(?:please\s+)?"
    r"(?:summari[sz]e|summary|overview|tl;?dr|"
    r"(?:give|provide)(?: me)? (?:a )?(?:brief )?"
    r"(?:summary|overview))"
    r"(?: (?:of )?(?:(?:the|this) )?"
    r"(?:(?:whole|entire) )?"
    r"(?:paper|document|article|study))?[.!?]*",
    re.I)

FOCUSED_SUMMARY_RE=re.compile(r"\b(?:results?|experiments?|methodology|limitations?|"
    r"ablation|datasets?|conclusions?|architecture|"
    r"training procedure|hyperparameters?)\b",
    re.I)

DOCUMENT_SCOPE_RE = re.compile(
    r"\b(?:"
    r"(?:whole|entire|complete|full|this|the)\s+"
    r"(?:research\s+)?(?:paper|document|article|study)|"
    r"from start to finish|"
    r"from introduction to conclusion"
    r")\b",
    re.I
)

class IntentRouter:
    """Classifies a question as factual / conceptual / summary by comparing its
    embedding with the embeddings of example questions (built once)."""

    def __init__(self, embedding: OVEmbeddings):
        started = perf_counter()

        self.embedding = embedding
        self.vectors = {}
        self.dimension=None

        for intent,protos in INTENT_PROTOTYPES.items():
            if not protos:
                raise ValueError(f"No prototypes configured for {intent}")
            vectors=np.asarray([embedding.embed_query(p) for p in protos],dtype=np.float32)

            if vectors.ndim!=2 or vectors.shape[1]==0:
                raise ValueError(f"Invalid prototype embeddings for {intent}")

            if not np.isfinite(vectors).all():
                raise ValueError(f"Invalid numerical values for {intent}")

            if self.dimension is None:
                self.dimension=vectors.shape[1]

            elif vectors.shape[1]!=self.dimension:
                raise ValueError("Prototype dimension mismatch")

            norms=np.linalg.norm(vectors,axis=1,keepdims=True)

            if np.any(norms==0) or not np.isfinite(norms).all():
                raise ValueError(f"Invalid prototype norm for {intent}")

            self.vectors[intent]=vectors/norms

        if not {FACTUAL,CONCEPTUAL,SUMMARY}.issubset(self.vectors):
            raise ValueError("Missing required intent prototypes")

        log.info("Intent router ready (%d prototypes, %.2fs)",
                sum(len(v) for v in self.vectors.values()),
                perf_counter()-started)

    def classify(self, question: str):
        question=question.strip()

        if not question:
            return FACTUAL,{}

        if WHOLE_SUMMARY_RE.fullmatch(question):
            return SUMMARY,{}

        q=np.asarray(self.embedding.embed_query(question),dtype=np.float32)

        if q.shape!=(self.dimension,):
            raise ValueError("Query embedding dimension mismatch")

        if not np.isfinite(q).all():
            raise ValueError("Invalid query embedding")

        norm=np.linalg.norm(q)

        if norm==0 or not np.isfinite(norm):
            return FACTUAL,{}

        q=q/norm

        scores = {}

        for intent, vectors in self.vectors.items():
            similarities=vectors@q
            k=min(2,(len(similarities)))
            best=np.partition(similarities,len(similarities)-k)[-k:]
            scores[intent] = float(np.mean(best))

        targeted=bool(TARGETED_RE.search(question))
        document_scope=bool(DOCUMENT_SCOPE_RE.search(question))
        focused_summary=bool(SUMMARY_RE.search(question) and FOCUSED_SUMMARY_RE.search(question) and not document_scope)
        if targeted or focused_summary:
            candidates=(FACTUAL,CONCEPTUAL)
        else:
            candidates=(FACTUAL,CONCEPTUAL,SUMMARY)
            if SUMMARY_RE.search(question):
                scores[SUMMARY]+=ROUTE_SUMMARY_BOOST

        if (CONCEPTUAL_RE.search(question) and not SUMMARY_RE.search(question) and abs(scores[CONCEPTUAL]-scores[FACTUAL])<0.08):
            scores[CONCEPTUAL]+=ROUTE_CONCEPTUAL_BOOST
        intent = max(candidates, key=scores.get)
        if scores[intent] < ROUTE_MIN_SIM:
            intent = FACTUAL
        return intent, {k: round(v, 3) for k, v in scores.items()}


def get_router():
    with router_lock:
        if "router" not in models:
            try:
                started = perf_counter()
                models["router"] = IntentRouter(get_embeddings())
                load_seconds["router"] = round(perf_counter() - started, 2)
            except Exception:
                log.exception("Intent router unavailable; using the factual prompt")
                return None
        return models["router"]


def classify_intent(question: str):
    if not ROUTING:
        return FACTUAL, {}
    
    router = get_router()

    if router is None:
        return FACTUAL, {}
    
    try:
        return router.classify(question)

    except Exception:
        log.exception("Intent classification failed; using factual routing")
        return FACTUAL,{}