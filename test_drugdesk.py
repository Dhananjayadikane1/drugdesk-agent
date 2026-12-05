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
