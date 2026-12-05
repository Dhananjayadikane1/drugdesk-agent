"""One OpenAI-compatible chat helper. Works with Groq (free tier), OpenAI, Ollama, AWS Bedrock gateways, etc."""
import os

from dotenv import load_dotenv

load_dotenv()  # reads .env on any OS; real environment variables win


def chat(prompt: str, system: str = "You are a careful assistant.", json_mode: bool = False, model: str | None = None) -> str:
    from openai import OpenAI
    client = OpenAI(base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                    api_key=os.environ["LLM_API_KEY"],
                    max_retries=10)  # free tiers rate-limit (429); the client waits as long as the server asks
    resp = client.chat.completions.create(
        model=model or os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        temperature=0,
        **({"response_format": {"type": "json_object"}} if json_mode else {}),
    )
    return resp.choices[0].message.content
