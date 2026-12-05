"""MCP server exposing DrugDesk's two data sources as tools.

Run standalone (stdio):  python mcp_server.py
Inspect it:              npx @modelcontextprotocol/inspector python mcp_server.py
Any MCP client (the agent, Claude Desktop, Cursor) can call these tools.
"""
import json
import os
import sqlite3
import urllib.parse
import urllib.request

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("drugdesk")
DB = os.getenv("REVIEWS_DB", "reviews.db")
# Prescription labels use the first field; OTC labels (e.g. ibuprofen) only have the fallbacks.
SECTIONS = {
    "dosage": ["dosage_and_administration"],
    "side_effects": ["adverse_reactions", "warnings", "stop_use"],
    "interactions": ["drug_interactions", "ask_doctor_or_pharmacist", "do_not_use", "warnings"],
    "general": ["indications_and_usage", "purpose"],
}


@mcp.tool()
def get_drug_label(drug: str, section: str, focus: str = "") -> str:
    """Fetch one section of the official FDA drug label from openFDA.
    section: one of dosage, side_effects, interactions, general.
    focus: optional term (e.g. the other drug in an interaction question); the passage mentioning it is included."""
    fields = SECTIONS.get(section, SECTIONS["general"])
    d = drug.lower().strip().replace('"', "")
    query = f'openfda.generic_name:"{d}" OR openfda.brand_name:"{d}"'
    url = "https://api.fda.gov/drug/label.json?" + urllib.parse.urlencode({"search": query, "limit": 10})
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            results = json.load(resp)["results"]
    except Exception as e:  # 404 = no label found
        return f"[openFDA] No label found for '{drug}' ({e.__class__.__name__})."
    # Single-ingredient labels first: "metformin" also matches combos like sitagliptin+metformin.
    def exact(label):
        names = label.get("openfda", {}).get("generic_name", []) + label.get("openfda", {}).get("brand_name", [])
        return any(n.lower().split(" hydrochloride")[0].split(" sodium")[0].strip() == d for n in names)
    results.sort(key=lambda label: not exact(label))
    for field in fields:  # most specific field first, across all matching labels
        for label in results:
            if field in label:
                full = " ".join(label[field])
                text = full[:2500]
                hit = full.lower().find(focus.lower().strip()) if focus.strip() else -1
                if hit >= 2500 - 200:  # mention is beyond the cut: add the passage around it
                    text = full[:1500] + " [...] " + full[max(0, hit - 600): hit + 900]
                return f"[openFDA label: {drug}, section: {field}]\n{text}"
    return f"[openFDA] Labels for '{drug}' have none of: {', '.join(fields)}."


@mcp.tool()
def get_review_summary(drug: str, top_k: int = 3) -> str:
    """Summarise patient reviews of a drug from the Drugs.com review dataset:
    review count, average rating (1-10), share rating it 7+, and the most useful reviews."""
    if not os.path.exists(DB):  # sqlite3.connect would silently create an empty file
        return f"[reviews] Review database '{DB}' not found. Run load_reviews.py first."
    with sqlite3.connect(DB) as con:
        n, avg, good = con.execute(
            "SELECT COUNT(*), AVG(rating), AVG(rating >= 7) FROM reviews WHERE drug = ?", (drug.lower(),)
        ).fetchone()
        if not n:
            return f"[reviews] No patient reviews found for '{drug}'."
        top = con.execute(
            "SELECT rating, condition, substr(review, 1, 300) FROM reviews WHERE drug = ? "
            "ORDER BY useful DESC LIMIT ?", (drug.lower(), top_k)
        ).fetchall()
    lines = [f"[reviews: {drug}] {n} reviews, average rating {avg:.1f}/10, {good:.0%} rated it 7 or higher."]
    lines += [f"- ({r}/10, {c}) {t}" for r, c, t in top]
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run()
