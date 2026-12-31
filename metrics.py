from collections import deque

metrics: dict = {"last_request": None}
latency: deque = deque(maxlen=200)       # per-answer ttft / total / tokens-per-second, for /status

def percentile(values, p: float):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, round(p * (len(ordered) - 1)))], 3)


def latency_summary() -> dict:
    rows = list(latency)
    ttft = [r["ttft_s"] for r in rows]
    total = [r["total_s"] for r in rows]
    speed = [r["tokens_per_s"] for r in rows if r.get("tokens_per_s")]
    return {"answers": len(rows), "ttft_p50": percentile(ttft, 0.5), "ttft_p95": percentile(ttft, 0.95),
            "total_p50": percentile(total, 0.5), "total_p95": percentile(total, 0.95),
            "tokens_per_s_p50": percentile(speed, 0.5)}