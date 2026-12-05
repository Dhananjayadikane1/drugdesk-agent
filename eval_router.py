"""Compare zero-shot base model vs LoRA fine-tuned router on the held-out test set.

Usage: python eval_router.py [n_examples]   (run on Colab GPU or locally on CPU, ~1-2 s per example)
Put the printed numbers in the README and the resume.
"""
import json
import sys

from router import classify

n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
rows = [json.loads(l) for l in open("data/test.jsonl")][:n]

for name, adapter in [("zero-shot", None), ("LoRA fine-tuned", "router-lora")]:
    intent_ok = drugs_ok = 0
    for r in rows:
        pred = classify(r["question"], adapter)
        intent_ok += pred["intent"] == r["intent"]
        drugs_ok += set(pred["drugs"]) == set(r["drugs"])
    print(f"{name:16s} intent acc = {intent_ok / len(rows):.1%}   drug exact-match = {drugs_ok / len(rows):.1%}")
