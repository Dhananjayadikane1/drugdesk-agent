"""One OpenAI-compatible chat helper. Works with Groq (free tier), OpenAI, Ollama, AWS Bedrock gateways, etc.

Every call can report its token usage and list-price cost (pass usage=[] and read it back), which the
app shows per prompt on the Usage & Cost page.
"""
import json
import os

from dotenv import load_dotenv

load_dotenv()  # reads .env on any OS; real environment variables win

# USD per 1M tokens (input, output). Groq list prices reported for Dec 2026; verify at https://groq.com/pricing.
# Override without code changes: LLM_PRICES='{"openai/gpt-oss-20b": [0.17, 0.36]}'
PRICES = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.33, 0.71),
    "qwen/qwen3.8-27b": (0.29, 0.59),
}
PRICES.update({k: tuple(v) for k, v in json.loads(os.getenv("LLM_PRICES", "{}")).items()})


def model_name(model: str | None = None) -> str:
    return model or os.getenv("LLM_MODEL", "openai/gpt-oss-20b")


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return (prompt_tokens * pin + completion_tokens * pout) / 1_000_000


def chat(prompt: str, system: str = "You are a careful assistant.", json_mode: bool = False,
         model: str | None = None, usage: list | None = None) -> str:
    from openai import OpenAI
    client = OpenAI(base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                    api_key=os.environ["LLM_API_KEY"],
                    max_retries=10)  # free tiers rate-limit (429); the client waits as long as the server asks
    name = model_name(model)
    resp = client.chat.completions.create(
        model=name,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        temperature=0,
        **({"response_format": {"type": "json_object"}} if json_mode else {}),
    )
    if usage is not None and resp.usage:
        pt, ct = resp.usage.prompt_tokens or 0, resp.usage.completion_tokens or 0
        usage.append({"model": name, "prompt_tokens": pt, "completion_tokens": ct, "cost_usd": cost_usd(name, pt, ct)})
    return resp.choices[0].message.content
