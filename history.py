"""Chat history + pipeline logs + usage, stored in a local SQLite file (HISTORY_DB, default history.db).

One row per question asked through the app. Powers the History, Logs and Usage & Cost pages.
"""
import json
import os
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,              -- unix time the question was asked
    question TEXT NOT NULL,
    intent TEXT, drugs TEXT,       -- drugs: JSON list
    answer TEXT, supported INTEGER, attempts INTEGER, feedback TEXT,
    status TEXT NOT NULL,          -- ok | error
    error TEXT,
    total_ms INTEGER,
    events TEXT,                   -- JSON list: {node, ms, detail}
    sources TEXT,                  -- retrieved context
    usage TEXT,                    -- JSON list: {step, model, prompt_tokens, completion_tokens, cost_usd}
    prompt_tokens INTEGER DEFAULT 0, completion_tokens INTEGER DEFAULT 0, cost_usd REAL DEFAULT 0
);
"""
JSON_COLS = ("drugs", "events", "usage")


def _db() -> str:
    return os.getenv("HISTORY_DB", "history.db")


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(_db())
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    for c in JSON_COLS:
        if c in d:
            d[c] = json.loads(d[c] or "[]")
    if "supported" in d and d["supported"] is not None:
        d["supported"] = bool(d["supported"])
    return d


def save(rec: dict) -> int:
    usage = rec.get("usage") or []
    row = {
        "ts": rec.get("ts", time.time()), "question": rec["question"], "intent": rec.get("intent"),
        "drugs": json.dumps(rec.get("drugs") or []), "answer": rec.get("answer"),
        "supported": None if rec.get("supported") is None else int(bool(rec["supported"])),
        "attempts": rec.get("attempts"), "feedback": rec.get("feedback"),
        "status": "error" if rec.get("error") else "ok", "error": rec.get("error"),
        "total_ms": rec.get("total_ms"), "events": json.dumps(rec.get("events") or []),
        "sources": rec.get("context") or "", "usage": json.dumps(usage),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
        "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage),
        "cost_usd": sum(u.get("cost_usd", 0.0) for u in usage),
    }
    with _connect() as con:
        cur = con.execute(f"INSERT INTO chats ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
        return cur.lastrowid


LIST_COLS = "id, ts, question, intent, drugs, supported, attempts, status, total_ms, prompt_tokens, completion_tokens, cost_usd"


def list_chats(limit: int = 50, offset: int = 0, q: str = "") -> dict:
    where, args = "", []
    if q:
        where, args = "WHERE question LIKE ? OR answer LIKE ? OR drugs LIKE ?", [f"%{q}%"] * 3
    with _connect() as con:
        total = con.execute(f"SELECT COUNT(*) FROM chats {where}", args).fetchone()[0]
        rows = con.execute(f"SELECT {LIST_COLS} FROM chats {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                           [*args, limit, offset]).fetchall()
    return {"total": total, "items": [_row(r) for r in rows]}


def get(chat_id: int) -> dict | None:
    with _connect() as con:
        r = con.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
    return _row(r) if r else None


def delete(chat_id: int) -> bool:
    with _connect() as con:
        return con.execute("DELETE FROM chats WHERE id = ?", (chat_id,)).rowcount > 0


def clear() -> int:
    with _connect() as con:
        return con.execute("DELETE FROM chats").rowcount


def logs(limit: int = 200) -> list[dict]:
    """Flat, newest-first activity log: one line per pipeline step across recent chats."""
    with _connect() as con:
        rows = con.execute("SELECT id, ts, question, status, error, events FROM chats ORDER BY id DESC LIMIT ?",
                           (max(1, limit // 4),)).fetchall()
    out = []
    for r in rows:  # newest chat first; within a chat, newest step first
        steps = [{"node": "question", "ms": 0, "step_ms": 0, "detail": r["question"]}]
        steps += json.loads(r["events"] or "[]")
        if r["status"] == "error":
            steps.append({"node": "error", "ms": steps[-1].get("ms") or 0, "step_ms": None, "detail": r["error"]})
        for s in reversed(steps):
            out.append({"chat_id": r["id"], "ts": r["ts"] + (s.get("ms") or 0) / 1000, "question": r["question"],
                        "node": s.get("node"), "ms": s.get("ms"), "step_ms": s.get("step_ms"), "detail": s.get("detail", "")})
    return out[:limit]


def stats() -> dict:
    with _connect() as con:
        t = con.execute("""SELECT COUNT(*) n, COALESCE(SUM(cost_usd),0) cost, COALESCE(SUM(prompt_tokens),0) pt,
                                  COALESCE(SUM(completion_tokens),0) ct, AVG(total_ms) avg_ms,
                                  AVG(CASE WHEN attempts IS NOT NULL THEN supported END) validated,
                                  SUM(status = 'error') errors, SUM(attempts > 1) retries
                           FROM chats""").fetchone()
        by_intent = [dict(r) for r in con.execute(
            """SELECT COALESCE(intent, 'none') intent, COUNT(*) n, SUM(cost_usd) cost, AVG(total_ms) avg_ms
               FROM chats GROUP BY intent ORDER BY n DESC""")]
        recent = [dict(r) for r in con.execute(
            """SELECT id, question, cost_usd, prompt_tokens, completion_tokens, total_ms
               FROM chats ORDER BY id DESC LIMIT 20""")]
        by_model = {}
        for (u,) in con.execute("SELECT usage FROM chats"):
            for c in json.loads(u or "[]"):
                m = by_model.setdefault(c["model"], {"model": c["model"], "calls": 0, "prompt_tokens": 0,
                                                    "completion_tokens": 0, "cost_usd": 0.0})
                m["calls"] += 1
                m["prompt_tokens"] += c.get("prompt_tokens", 0)
                m["completion_tokens"] += c.get("completion_tokens", 0)
                m["cost_usd"] += c.get("cost_usd", 0.0)
    n = t["n"] or 0
    return {
        "chats": n, "cost_usd": t["cost"], "prompt_tokens": t["pt"], "completion_tokens": t["ct"],
        "avg_cost_usd": (t["cost"] / n) if n else 0.0, "avg_ms": t["avg_ms"] or 0,
        "validated_rate": t["validated"], "errors": t["errors"] or 0, "retries": t["retries"] or 0,
        "by_intent": by_intent, "recent": list(reversed(recent)), "by_model": list(by_model.values()),
    }
