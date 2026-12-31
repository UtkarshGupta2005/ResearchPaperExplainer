import re
import threading
import uuid
from collections import Counter, OrderedDict, deque
from contextlib import contextmanager
from config import HISTORY_ANSWER_CHARS, HISTORY_MAX_TOKENS, MAX_HISTORY_TURNS, MAX_SESSIONS

# ── Active document + conversation ───────────────────────────────────────────

class State:
    """What one session is currently talking about. One document at a time."""

    def __init__(self):
        self.retriever = None
        self.key = None
        self.conversation_id = None
        self.pdf_name = None
        self.pages = 0
        self.chunks = 0
        self.history = deque(maxlen=MAX_HISTORY_TURNS)    # (question, answer) pairs

    def new_conversation(self):
        """The document key only identifies a PDF + settings; two chats about the
        same PDF share it. This id identifies one conversation, and changes
        whenever the conversation is cleared, reset, or a document is uploaded,
        so an answer that finishes late can't land in the wrong history."""
        self.conversation_id = uuid.uuid4().hex[:12]
        self.history.clear()

    def unload(self):
        self.retriever = None
        self.key = None
        self.conversation_id = None
        self.pdf_name = None
        self.pages = 0
        self.chunks = 0
        self.history.clear()


state_lock = threading.RLock()
index_lock = threading.Lock()       # one indexing job at a time
sessions: "OrderedDict[str, State]" = OrderedDict()     # session id -> State (least recently used first)
readers: Counter = Counter()        # index key -> retrievals in progress (eviction must not touch these)
readers_lock = threading.Lock()
inflight = {"n": 0}                 # answers currently streaming or waiting for the model
inflight_lock = threading.Lock()
SESSION_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def get_session(session_id: str) -> State:
    with state_lock:
        session = sessions.get(session_id)
        if session is None:
            session = sessions[session_id] = State()
            while len(sessions) > MAX_SESSIONS:
                sessions.popitem(last=False)         # drop the least recently used session
        sessions.move_to_end(session_id)
        return session


def active_keys() -> set:
    with state_lock:
        return {s.key for s in sessions.values() if s.key}


@contextmanager
def reading(key: str):
    """Marks an index as in use while a question is being retrieved from it."""
    with readers_lock:
        readers[key] += 1
    try:
        yield
    finally:
        with readers_lock:
            readers[key] -= 1
            if readers[key] <= 0:
                del readers[key]


def format_history(snapshot, count=None) -> str:
    """Last few Q/A pairs, long answers trimmed — feeding back whole
    1000-word answers bloats the prompt and makes the model echo itself.
    With a token counter, the oldest turns are also dropped until the
    history fits HISTORY_MAX_TOKENS."""
    turns = []
    for q, a in snapshot:
        if len(a) > HISTORY_ANSWER_CHARS:
            a = a[:HISTORY_ANSWER_CHARS].rstrip() + " …"
        if len(q) > HISTORY_ANSWER_CHARS:
            q = q[:HISTORY_ANSWER_CHARS].rstrip() + " …"
        turns.append(f"User: {q}\nAssistant: {a}")
    if count is not None:
        while turns and sum(count(t) for t in turns) > HISTORY_MAX_TOKENS:
            turns.pop(0)
    return "\n".join(turns) or "(none)"


def contextualize_query(question, history):

    references=re.search(r"\b(it|its|they|their|this|that|these|those)\b",question.lower())

    if references and history:

        previous_question=history[-1][0]

        return (
            f"{previous_question}\n"
            f"Follow-up question: {question}"
        )

    return question