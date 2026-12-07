"""Smoke tests that need no GPU, API key or internet. Run: pytest -q"""
import sqlite3
import subprocess
import sys

import agent
import mcp_server
import router


def test_dataset_has_no_drug_leakage():
    subprocess.run([sys.executable, "make_dataset.py"], check=True)  # asserts inside


def test_router_parse_is_robust():
    assert router.parse('{"intent": "dosage", "drugs": ["Ibuprofen"]}') == {"intent": "dosage", "drugs": ["ibuprofen"]}
    assert router.parse("garbage") == {"intent": "general", "drugs": []}
    assert router.parse('{"intent": "made_up", "drugs": []}')["intent"] == "general"
    # real zero-shot Qwen output: odd key casing/spacing must still count
    assert router.parse('{"intent": "general", " Drugs": ["warfarin"]}')["drugs"] == ["warfarin"]


def test_review_tool(tmp_path, monkeypatch):
    db = tmp_path / "r.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE reviews (drug, condition, review, rating, useful)")
        con.executemany("INSERT INTO reviews VALUES (?,?,?,?,?)",
                        [("metformin", "Diabetes", "Worked well", 9, 10), ("metformin", "Diabetes", "Upset stomach", 4, 3)])
    monkeypatch.setattr(mcp_server, "DB", str(db))
    out = mcp_server.get_review_summary("Metformin")
    assert "2 reviews" in out and "6.5/10" in out and "50%" in out
    assert "No patient reviews" in mcp_server.get_review_summary("unknown")


def test_review_tool_missing_db_does_not_create_file(tmp_path, monkeypatch):
    db = tmp_path / "missing.db"
    monkeypatch.setattr(mcp_server, "DB", str(db))
    assert "not found" in mcp_server.get_review_summary("metformin") and not db.exists()


def test_graph_retries_once_then_stops(monkeypatch):
    monkeypatch.setattr(router, "classify", lambda q, adapter=None: {"intent": "interactions", "drugs": ["a", "b"]})
    calls = []
    monkeypatch.setattr(agent, "call_tools", lambda c: calls.extend(c) or ["label A", "label B"])
    monkeypatch.setattr(agent.llm, "chat", lambda p, **kw: '{"supported": false, "reason": "x"}' if kw.get("json_mode") else "draft")
    out = agent.run("Can I take a with b?")
    assert [c[1]["drug"] for c in calls] == ["a", "b"]   # one interactions lookup per drug
    assert out["attempts"] == agent.MAX_ATTEMPTS and out["supported"] is False


def test_graph_asks_for_drug_name(monkeypatch):
    monkeypatch.setattr(router, "classify", lambda q, adapter=None: {"intent": "general", "drugs": []})
    assert "mention the medicine" in agent.run("what should I take?")["answer"]


def test_label_tool_falls_back_to_otc_fields(monkeypatch):
    import io, json
    otc = {"results": [{"warnings": ["Stomach bleeding warning"], "dosage_and_administration": ["1 tablet every 4 h"]}]}
    monkeypatch.setattr(mcp_server.urllib.request, "urlopen", lambda url, timeout: io.StringIO(json.dumps(otc)))
    assert "Stomach bleeding" in mcp_server.get_drug_label("ibuprofen", "interactions")
    assert "every 4 h" in mcp_server.get_drug_label("ibuprofen", "dosage")


def _fake_fda(monkeypatch, results):
    import io, json
    monkeypatch.setattr(mcp_server.urllib.request, "urlopen", lambda url, timeout: io.StringIO(json.dumps({"results": results})))


def test_label_tool_prefers_single_ingredient_label(monkeypatch):
    combo = {"openfda": {"generic_name": ["SITAGLIPTIN AND METFORMIN HYDROCHLORIDE"]}, "dosage_and_administration": ["combo dose"]}
    single = {"openfda": {"generic_name": ["METFORMIN HYDROCHLORIDE"]}, "dosage_and_administration": ["500 mg twice daily"]}
    _fake_fda(monkeypatch, [combo, single])
    assert "500 mg" in mcp_server.get_drug_label("metformin", "dosage")


def test_label_tool_keeps_focus_drug_beyond_cutoff(monkeypatch):
    long_text = "filler " * 1000 + "NSAIDs such as ibuprofen increase bleeding risk."
    _fake_fda(monkeypatch, [{"openfda": {"generic_name": ["WARFARIN SODIUM"]}, "drug_interactions": [long_text]}])
    assert "ibuprofen" not in mcp_server.get_drug_label("warfarin", "interactions")
    assert "ibuprofen" in mcp_server.get_drug_label("warfarin", "interactions", focus="ibuprofen")


# ---------- API + UI ----------
def _fake_pipeline(monkeypatch, supported=True):
    monkeypatch.setattr(router, "classify", lambda q, adapter=None: {"intent": "interactions", "drugs": ["a", "b"]})
    monkeypatch.setattr(agent, "call_tools", lambda c: ["[openFDA label: a, section: drug_interactions]\nA text"] * len(c))
    verdict = '{"supported": %s, "reason": "r"}' % str(supported).lower()
    monkeypatch.setattr(agent.llm, "chat", lambda p, **kw: verdict if kw.get("json_mode") else "draft answer")


def test_ui_page_is_served():
    from fastapi.testclient import TestClient
    import api
    r = TestClient(api.app).get("/")
    assert r.status_code == 200 and "DrugDesk" in r.text and "/ask/stream" in r.text


def test_health_reports_each_check(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import api
    monkeypatch.setenv("REVIEWS_DB", str(tmp_path / "none.db"))
    h = TestClient(api.app).get("/health").json()
    assert set(h["checks"]) == {"router_adapter", "reviews_db", "llm_key"}
    assert h["checks"]["reviews_db"] is False and h["status"] == "degraded"
    assert not (tmp_path / "none.db").exists()  # health check must not create the DB file


def test_stream_emits_one_event_per_node(monkeypatch):
    import json
    from fastapi.testclient import TestClient
    import api
    _fake_pipeline(monkeypatch, supported=False)
    lines = TestClient(api.app).post("/ask/stream", json={"question": "Can I take a with b?"}).text.strip().splitlines()
    events = [json.loads(l) for l in lines]
    assert [e.get("node") for e in events[:-1]] == ["route", "fetch", "answer", "check", "answer", "check"]
    assert events[-1] == {"done": True}
    assert all(e["ms"] >= 0 for e in events[:-1])


def test_stream_reports_errors_instead_of_hanging(monkeypatch):
    import json
    from fastapi.testclient import TestClient
    import api
    def boom(q, adapter=None):
        raise RuntimeError("router down")
    monkeypatch.setattr(router, "classify", boom)
    last = json.loads(TestClient(api.app).post("/ask/stream", json={"question": "anything?"}).text.strip().splitlines()[-1])
    assert "router down" in last["error"]


def test_ask_returns_trace_without_context(monkeypatch):
    from fastapi.testclient import TestClient
    import api
    _fake_pipeline(monkeypatch)
    r = TestClient(api.app).post("/ask", json={"question": "Can I take a with b?"}).json()
    assert "context" not in r and [t["node"] for t in r["trace"]] == ["route", "fetch", "answer", "check"]


def test_router_cannot_invent_drugs(monkeypatch):
    # real failure seen end-to-end: "headache" -> router returned ["painkiller"]
    monkeypatch.setattr(router, "classify", lambda q, adapter=None: {"intent": "general", "drugs": ["painkiller"]})
    out = agent.run("What should I take for a headache?")
    assert out["drugs"] == [] and "mention the medicine" in out["answer"]


def test_validator_survives_groq_json_mode_rejection(monkeypatch):
    # real failure seen in the UI test: Groq JSON mode -> 400 "Failed to validate JSON"
    import httpx, openai
    def chat(p, **kw):
        if kw.get("json_mode"):
            raise openai.BadRequestError("Failed to validate JSON", response=httpx.Response(400, request=httpx.Request("POST", "http://x")), body=None)
        return 'Verdict: {"supported": true, "reason": "fine"}'
    monkeypatch.setattr(agent.llm, "chat", chat)
    assert agent.check({"context": "c", "answer": "a"}) == {"supported": True, "feedback": "fine"}
    monkeypatch.setattr(agent.llm, "chat", lambda p, **kw: "no json at all")
    assert agent.check({"context": "c", "answer": "a"})["supported"] is False   # fail closed, never crash
