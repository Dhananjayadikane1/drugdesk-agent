"""FastAPI service + demo UI.

Run:  python api.py            -> opens the UI in your browser (http://localhost:8000)
      uvicorn api:app --host 0.0.0.0 --port 8000      (servers / Docker)
API docs at /docs. Endpoints: POST /ask (JSON), POST /ask/stream (NDJSON, one event per graph node), GET /health.
"""
import json
import os
import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

import agent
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
        "llm": os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
    }


@app.post("/ask")
def ask(body: Ask):  # sync def: FastAPI runs it in a thread, so the agent's asyncio.run is safe
    res = agent.run(body.question)
    res.pop("context", None)
    return res


@app.post("/ask/stream")
def ask_stream(body: Ask):
    """Newline-delimited JSON: one event per LangGraph node, then {"done": true}. Drives the live pipeline view."""
    def events():
        try:
            for ev in agent.stream(body.question):
                yield json.dumps(ev) + "\n"
            yield json.dumps({"done": True}) + "\n"
        except Exception as e:  # surface the failure to the UI instead of a silently cut stream
            yield json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n"
    return StreamingResponse(events(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import webbrowser

    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=port)
