import queue
import threading
from time import perf_counter
from config import GEN_TIMEOUT_S, LLM_TEMPERATURE, QUEUE_TIMEOUT_S, log
from models import gen_lock
# ── Generation ────────────────────────────────────────────────────────────────

class StreamError(Exception):
    """Raised into the consuming generator if generation fails, so the turn is not remembered."""


def stream_ov(pipe, prompt: str, max_new_tokens: int):
    """
    openvino_genai's generate() blocks and calls back per chunk. Run it on a
    worker thread and relay chunks through a queue so FastAPI can stream them.
    If the client goes away, the generator is closed, `stop` is set, and the
    next callback returns True so the model stops instead of burning the
    GPU/CPU on an answer nobody will read. Waiting for the model is bounded by
    QUEUE_TIMEOUT_S and generating by GEN_TIMEOUT_S.
    """
    q: queue.Queue = queue.Queue()
    error: dict = {}
    stop = threading.Event()
    deadline = {"t": float("inf")}
    options = {"do_sample": False} if LLM_TEMPERATURE <= 0 else {"do_sample": True, "temperature": LLM_TEMPERATURE}

    def on_token(chunk: str) -> bool:
        q.put(chunk)
        return stop.is_set() or perf_counter() > deadline["t"]      # True == stop generating

    def worker():
        acquired = False
        try:
            acquired = gen_lock.acquire(timeout=QUEUE_TIMEOUT_S)
            if not acquired:
                error["e"] = TimeoutError(f"the model stayed busy for {QUEUE_TIMEOUT_S:.0f}s; try again shortly")
                return
            if stop.is_set():                 # client left while this request was queued
                return
            deadline["t"] = perf_counter() + GEN_TIMEOUT_S
            pipe.generate(prompt, max_new_tokens=max_new_tokens, streamer=on_token, **options)
            if perf_counter() > deadline["t"]:
                log.warning("Generation stopped at the %.0fs limit", GEN_TIMEOUT_S)
        except Exception as e:
            log.exception("generate() failed")
            error["e"] = e
        finally:
            if acquired:
                gen_lock.release()
            q.put(None)           # sentinel: finished or failed

    threading.Thread(target=worker, daemon=True).start()
    try:
        while True:
            chunk = q.get()
            if chunk is None:
                break
            yield chunk
    finally:
        stop.set()
    if "e" in error:
        raise StreamError(f"{type(error['e']).__name__}: {error['e']}")