"""FastAPI service. Run: uvicorn api:app --host 0.0.0.0 --port 8000  ->  docs at /docs"""
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from agent import run

app = FastAPI(title="DrugDesk", description="Medicine Q&A agent grounded in openFDA labels and patient reviews")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["Can I take ibuprofen with warfarin?"])


@app.get("/", include_in_schema=False)
def home():  # Hugging Face Spaces opens "/" -> send visitors to the interactive docs
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Ask):  # sync def: FastAPI runs it in a thread, so the agent's asyncio.run is safe
    res = run(body.question)
    res.pop("context", None)
    return res
