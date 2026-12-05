"""Evaluate the full agent on the golden set with DeepEval (LLM-as-a-judge).

Faithfulness   = are the answer's claims supported by the retrieved context?
Answer relevancy = does the answer actually address the question?

Usage: python eval_agent.py     (set JUDGE_MODEL to a stronger model than the answering one,
                                 e.g. openai/gpt-oss-120b on Groq)
"""
import json
import os

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

import llm
from agent import run

JUDGE = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")


class Judge(DeepEvalBaseLLM):
    def load_model(self):
        return None

    def generate(self, prompt, schema=None):
        text = llm.chat(prompt, json_mode=schema is not None, model=JUDGE)
        return schema.model_validate_json(text) if schema else text

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return JUDGE


judge = Judge()
golden = [json.loads(l) for l in open("golden.jsonl")]
OUT = "eval_results.json"
# resumable: free-tier rate limits can kill a long run, so keep finished questions and skip them on restart
rows = json.load(open(OUT)) if os.path.exists(OUT) else []
done = {r["question"] for r in rows}

for g in golden:
    if g["question"] in done:
        continue
    out = run(g["question"])
    case = LLMTestCase(input=g["question"], actual_output=out["answer"], retrieval_context=[out["context"] or ""])
    f = FaithfulnessMetric(model=judge, async_mode=False); f.measure(case)
    r = AnswerRelevancyMetric(model=judge, async_mode=False); r.measure(case)
    rows.append({**g, "pred_intent": out["intent"], "faithfulness": f.score, "relevancy": r.score,
                 "attempts": out["attempts"], "answer": out["answer"]})
    json.dump(rows, open(OUT, "w"), indent=2)
    print(f"{f.score:.2f} {r.score:.2f}  {g['question']}")

for k in ["faithfulness", "relevancy"]:
    print(f"mean {k}: {sum(r[k] for r in rows) / len(rows):.3f}  (n={len(rows)})")
print(f"router intent accuracy on golden set: {sum(r['pred_intent'] == r['intent'] for r in rows) / len(rows):.1%}")
