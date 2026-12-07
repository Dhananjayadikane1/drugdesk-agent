"""FastAPI service + demo app.

Run:  python api.py              -> opens the app in your browser (http://localhost:8000)
      python api.py --lan        -> also reachable from other devices on your Wi-Fi (prints the link)
      uvicorn api:app --host 0.0.0.0 --port 8000      (servers / Docker)
API docs at /docs.
"""
import json
import os
import socket
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

import agent
import history
import llm
import router

UI = Path(__file__).with_name("static") / "index.html"


@asynccontextmanager
async def lifespan(app):
    # Warm the router in the background so the first visitor doesn't wait ~30 s for the model to load.
    adapter = agent.ADAPTER if Path(agent.ADAPTER).exists() else None
    threading.Thread(target=router.load, args=(adapter,), daemon=True).start()
    yield


app = FastAPI(title="DrugDesk", description="Medicine Q&A agent grounded in openFDA labels and patient reviews",
              lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["Can I take ibuprofen with warfarin?"])


# ---------- pages ----------
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(UI)


@app.get("/health")
def health():
    """Cheap readiness checks for each moving part (no LLM call, no model load)."""
    db = os.getenv("REVIEWS_DB", "reviews.db")
    reviews = 0
    if os.path.exists(db):
        try:
            with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
                reviews = con.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
        except sqlite3.Error:
            reviews = 0
    checks = {
        "router_adapter": Path(agent.ADAPTER).exists(),
        "reviews_db": reviews > 0,
        "llm_key": bool(os.getenv("LLM_API_KEY")),
    }
    return {
        "status": "ok" if all(checks.values()) else "degraded",
        "checks": checks,
        "reviews": reviews,
        "router": "Qwen2.5-0.5B + LoRA" if checks["router_adapter"] else "Qwen2.5-0.5B zero-shot (no adapter)",
        "router_loaded": router._load.cache_info().currsize > 0,
        "llm": llm.model_name(),
    }


# ---------- asking ----------
def _detail(node: str, u: dict) -> str:
    """One human-readable log line per pipeline step."""
    if node == "route":
        return f"intent: {u.get('intent')} · drugs: {', '.join(u.get('drugs') or []) or 'none found'}"
    if node == "fetch":
        n = len([b for b in (u.get("context") or "").split("\n\n[") if b.strip()])
        return f"{n} source{'s' if n != 1 else ''} retrieved via MCP"
    if node == "answer":
        return f"draft {u.get('attempts')} written"
    if node == "check":
        return ("supported" if u.get("supported") else "NOT supported") + (f": {u['feedback']}" if u.get("feedback") else "")
    if node == "no_drug":
        return "no medicine named; asked the user to name one"
    return ""


def _run_events(question: str):
    """Run the graph, yielding UI events, and save the finished chat (or the error) to history."""
    t0, last = time.time(), 0
    state, events, usage = {"question": question}, [], []
    try:
        for ev in agent.stream(question):
            u = dict(ev["update"])
            node_usage = u.pop("usage", [])
            usage += node_usage
            state.update(u)
            step = {"node": ev["node"], "ms": ev["ms"], "step_ms": ev["ms"] - last, "detail": _detail(ev["node"], u)}
            last = ev["ms"]
            events.append(step)
            yield {**step, "update": {**u, "usage": node_usage}}
    except Exception as e:  # surface the failure to the UI instead of a silently cut stream
        err = f"{type(e).__name__}: {e}"
        chat_id = history.save({**state, "ts": t0, "events": events, "usage": usage, "error": err,
                                "total_ms": round((time.time() - t0) * 1000)})
        yield {"error": err, "id": chat_id}
        return
    total_ms = round((time.time() - t0) * 1000)
    chat_id = history.save({**state, "ts": t0, "events": events, "usage": usage, "total_ms": total_ms})
    yield {"done": True, "id": chat_id, "total_ms": total_ms, "usage": usage,
           "prompt_tokens": sum(c["prompt_tokens"] for c in usage),
           "completion_tokens": sum(c["completion_tokens"] for c in usage),
           "cost_usd": sum(c["cost_usd"] for c in usage)}


@app.post("/ask")
def ask(body: Ask):  # sync def: FastAPI runs it in a thread, so the agent's asyncio.run is safe
    final = None
    for ev in _run_events(body.question):
        final = ev
    if "error" in final:
        raise HTTPException(500, final["error"])
    chat = history.get(final["id"])
    return {k: chat[k] for k in ["id", "answer", "intent", "drugs", "supported", "attempts", "total_ms",
                                 "prompt_tokens", "completion_tokens", "cost_usd"]} | {"trace": chat["events"]}


@app.post("/ask/stream")
def ask_stream(body: Ask):
    """Newline-delimited JSON: one event per LangGraph node, then {"done": true, id, tokens, cost}."""
    return StreamingResponse((json.dumps(ev) + "\n" for ev in _run_events(body.question)),
                             media_type="application/x-ndjson")


# ---------- history, logs, usage ----------
@app.get("/api/history")
def api_history(limit: int = 50, offset: int = 0, q: str = ""):
    return history.list_chats(min(limit, 200), offset, q)


@app.get("/api/history/{chat_id}")
def api_chat(chat_id: int):
    chat = history.get(chat_id)
    if not chat:
        raise HTTPException(404, "chat not found")
    return chat


@app.delete("/api/history/{chat_id}")
def api_delete(chat_id: int):
    if not history.delete(chat_id):
        raise HTTPException(404, "chat not found")
    return {"deleted": chat_id}


@app.delete("/api/history")
def api_clear():
    return {"deleted": history.clear()}


@app.get("/api/logs")
def api_logs(limit: int = 200):
    return history.logs(min(limit, 1000))


@app.get("/api/stats")
def api_stats():
    return history.stats()


def lan_ips() -> list[str]:
    ips = set()
    try:  # the OS picks the outgoing interface; no packet is actually sent
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        ips.update(i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127.") and not ip.startswith("169.254."))


@app.get("/api/info")
def api_info(request: Request):
    port = request.url.port or 80
    return {
        "lan_mode": os.getenv("DRUGDESK_LAN") == "1",
        "share_urls": [f"http://{ip}:{port}" for ip in lan_ips()],
        "llm": llm.model_name(), "judge": os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b"),
        "prices": {m: {"input_per_m": p[0], "output_per_m": p[1]} for m, p in llm.PRICES.items()},
        "billing_note": "Groq free tier: $0 billed. Costs shown are list-price equivalents.",
    }


if __name__ == "__main__":
    import argparse
    import webbrowser

    import uvicorn
    ap = argparse.ArgumentParser(description="Run the DrugDesk app")
    ap.add_argument("--lan", action="store_true", help="let other devices on your network open the app")
    ap.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    if args.lan:
        os.environ["DRUGDESK_LAN"] = "1"
        print("\n  DrugDesk is shared on your network. Open on any phone/laptop on the same Wi-Fi:")
        for ip in lan_ips():
            print(f"    http://{ip}:{args.port}")
        print("  (If Windows Firewall asks, allow Python on PRIVATE networks.)\n", flush=True)
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{args.port}")).start()
    uvicorn.run(app, host=host, port=args.port)
