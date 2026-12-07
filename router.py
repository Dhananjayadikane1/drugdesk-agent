"""Router: small LLM that turns a question into {"intent", "drugs"}.

Same code serves the zero-shot baseline (adapter=None) and the LoRA fine-tuned model,
so the comparison in eval_router.py is apples to apples.
"""
import json
import threading
from functools import cache

from make_dataset import INTENTS, SYSTEM

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
FALLBACK = {"intent": "general", "drugs": []}
_LOCK = threading.Lock()


def load(adapter: str | None = None):
    # the API warms the model in a background thread; the lock stops a concurrent request
    # from loading a second ~2 GB copy while the first load is still running
    with _LOCK:
        return _load(adapter)


@cache
def _load(adapter: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # bf16 only on GPUs that support it; fp32 on T4 and CPU (CPU bf16 is slower, T4 has none)
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, device_map="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.bfloat16 if bf16 else torch.float32)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return tok, model.eval()


def parse(text: str) -> dict:
    """Pull the JSON object out of the model output; fall back safely on garbage."""
    try:
        out = json.loads(text[text.index("{"): text.rindex("}") + 1])
        # zero-shot Qwen emits keys like " Drugs"; normalise so the baseline isn't scored as a strawman
        out = {str(k).strip().lower(): v for k, v in out.items()}
        intent = out.get("intent") if out.get("intent") in INTENTS else "general"
        return {"intent": intent, "drugs": [str(d).lower().strip() for d in out.get("drugs", [])]}
    except (ValueError, AttributeError):
        return dict(FALLBACK)


def classify(question: str, adapter: str | None = None) -> dict:
    import torch
    tok, model = load(adapter)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    inputs = inputs.to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    return parse(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
