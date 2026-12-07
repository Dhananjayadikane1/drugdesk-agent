"""DrugDesk agent: LangGraph StateGraph wiring router -> MCP tools -> answer -> validator.

    route ──(no drug found)──> END
      │
    fetch  (MCP tool calls chosen by intent)
      │
    answer <──(unsupported, retry once)──┐
      │                                  │
    check ──(supported or retries spent)─┴─> END

Usage: python agent.py "Can I take ibuprofen with warfarin?"
"""
import asyncio
import json
import operator
import os
import sys
import time
from pathlib import Path
from typing import Annotated, TypedDict

import openai
from langgraph.graph import END, StateGraph

import llm
import router

MAX_ATTEMPTS = 2
ADAPTER = os.getenv("ROUTER_ADAPTER", "router-lora")


class State(TypedDict, total=False):
    question: str
    intent: str
    drugs: list[str]
    context: str
    answer: str
    feedback: str
    attempts: int
    supported: bool
    usage: Annotated[list, operator.add]  # one entry per LLM call: model, tokens, list-price cost


# ---------- MCP client ----------
async def _call_tools(calls):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    server = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).with_name("mcp_server.py"))],
                                   env=dict(os.environ))
    async with stdio_client(server) as (r, w), ClientSession(r, w) as session:
        await session.initialize()
        return [(await session.call_tool(name, args)).content[0].text for name, args in calls]


def call_tools(calls: list[tuple[str, dict]]) -> list[str]:
    # ponytail: spawns the MCP server per request (~0.5 s); keep one long-lived session if latency matters
    return asyncio.run(_call_tools(calls))


# ---------- nodes ----------
def route(state: State) -> State:
    adapter = ADAPTER if Path(ADAPTER).exists() else None  # zero-shot fallback if no adapter yet
    out = router.classify(state["question"], adapter)
    # A drug must actually be mentioned: the small router sometimes invents one ("headache" -> "painkiller"),
    # which would send the agent to look up a non-existent label instead of asking which medicine.
    q = state["question"].lower()
    return {**out, "drugs": [d for d in out["drugs"] if d and d in q]}


def fetch(state: State) -> State:
    intent, drugs = state["intent"], state["drugs"]
    if intent == "reviews":
        calls = [("get_review_summary", {"drug": d}) for d in drugs]
    elif intent == "interactions":
        others = lambda d: next((o for o in drugs if o != d), "")
        calls = [("get_drug_label", {"drug": d, "section": "interactions", "focus": others(d)}) for d in drugs]
    else:
        calls = [("get_drug_label", {"drug": drugs[0], "section": intent})]
    return {"context": "\n\n".join(call_tools(calls))}


def answer(state: State) -> State:
    prompt = (f"Question: {state['question']}\n\nSources:\n{state['context']}\n\n"
              "Answer in 3-5 sentences using ONLY the sources. Name the source you use. "
              "If the sources do not contain the answer, say so plainly. End with: "
              "'This is general information, not medical advice.'")
    if state.get("feedback"):
        prompt += f"\n\nA reviewer rejected your previous draft because: {state['feedback']}. Fix that."
    calls = []
    text = llm.chat(prompt, system="You are a pharmacist assistant who never guesses.", usage=calls)
    return {"answer": text, "attempts": state.get("attempts", 0) + 1, "usage": [{**c, "step": "answer"} for c in calls]}


def check(state: State) -> State:
    prompt = (f"Sources:\n{state['context']}\n\nAnswer:\n{state['answer']}\n\n"
              'Is every factual claim in the answer supported by the sources? '
              'Reply as JSON: {"supported": true/false, "reason": "..."}')
    verdict, calls = None, []
    # Groq's JSON mode rejects some model outputs with "400 Failed to validate JSON" (seen in the UI test).
    # Fall back to a plain call and pull the JSON object out of the text; fail closed if that fails too.
    for json_mode in (True, False):
        try:
            text = llm.chat(prompt, json_mode=json_mode, usage=calls)
            verdict = json.loads(text[text.index("{"): text.rindex("}") + 1])
            break
        except (ValueError, openai.BadRequestError):
            continue
    usage = [{**c, "step": "validator"} for c in calls]
    if not isinstance(verdict, dict):
        return {"supported": False, "feedback": "The validator could not produce a verdict.", "usage": usage}
    return {"supported": bool(verdict.get("supported")), "feedback": verdict.get("reason", ""), "usage": usage}


def no_drug(state: State) -> State:
    return {"answer": "Please mention the medicine by name so I can look it up.", "supported": True}


# ---------- graph ----------
g = StateGraph(State)
for name, fn in [("route", route), ("fetch", fetch), ("answer", answer), ("check", check), ("no_drug", no_drug)]:
    g.add_node(name, fn)
g.set_entry_point("route")
g.add_conditional_edges("route", lambda s: "fetch" if s.get("drugs") else "no_drug")
g.add_edge("no_drug", END)
g.add_edge("fetch", "answer")
g.add_edge("answer", "check")
g.add_conditional_edges("check", lambda s: END if s["supported"] or s["attempts"] >= MAX_ATTEMPTS else "answer")
graph = g.compile()


def stream(question: str):
    """Yield one event per graph node as it finishes: {"node", "ms" (since start), "update"}. Used by the UI."""
    t0 = time.perf_counter()
    for chunk in graph.stream({"question": question}, stream_mode="updates"):
        for node, update in chunk.items():
            yield {"node": node, "ms": round((time.perf_counter() - t0) * 1000), "update": update or {}}


def run(question: str) -> dict:
    state, trace, usage = {"question": question}, [], []
    for ev in stream(question):
        update = dict(ev["update"])
        usage += update.pop("usage", [])  # each node reports only its own LLM calls: accumulate, don't overwrite
        state.update(update)
        trace.append({"node": ev["node"], "ms": ev["ms"]})
    out = {k: state.get(k) for k in ["answer", "intent", "drugs", "supported", "attempts", "context"]}
    return {**out, "usage": usage, "trace": trace}


if __name__ == "__main__":
    res = run(" ".join(sys.argv[1:]) or "What are the side effects of metformin?")
    print(json.dumps({k: v for k, v in res.items() if k not in ("context", "trace", "usage")}, indent=2))
