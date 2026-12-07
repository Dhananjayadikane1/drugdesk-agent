# DrugDesk: LangGraph Agent with a LoRA-Tuned Router and MCP Tools

A medicine Q&A agent that answers questions about **dosage, side effects, interactions, uses and patient
experience** using live **openFDA drug labels** and **200k+ Drugs.com patient reviews**, not the LLM's memory.

![DrugDesk UI: live LangGraph pipeline, grounded answer and the sources it used](docs/ui-demo.png)

Run it locally: **double-click `DrugDesk.bat`** (Windows desktop app window) or `python desktop.py`;
`python api.py` opens the same UI in your browser at http://localhost:8000. Each LangGraph node lights up live
(router → MCP tools → answer → validator), with the exact sources, step log and token cost under the answer.

**Show it to others on the same Wi-Fi:** double-click **`Share DrugDesk.bat`** (or `python api.py --lan`). It prints
a link like `http://192.168.x.x:8000` that opens on any phone or laptop on that network (allow Python on *private*
networks if Windows Firewall asks).

The app menu has: **Chat** · **History** (search, reopen, delete past chats; stored in `history.db`) ·
**Activity log** (every pipeline step, filterable, auto-refreshing) · **Usage & cost** (total and per-prompt cost,
tokens, cost-per-prompt chart, by question type and model) · **System status** (live checks + share links) ·
**About the build** · **Settings** (theme, sources, clear history).

![Usage & cost page: per-prompt cost chart, tokens, by question type and model](docs/ui-usage.png)

```
question ─► Router (Qwen2.5-0.5B + LoRA) ─► {"intent", "drugs"}
                                              │
                       MCP server ◄───────────┤  get_drug_label(drug, section)   → openFDA API
                                              │  get_review_summary(drug)        → SQLite (Drugs.com reviews)
                                              ▼
                     Answer LLM (gpt-oss-20b) ─► Validator ──supported──► answer
                                 ▲                   │
                                 └──── retry once ───┘ (not supported)
```

| Piece | What it shows |
|---|---|
| `make_dataset.py`, `finetune.py`, `eval_router.py` | Fine-tuning: LoRA with Hugging Face PEFT + TRL, held-out evaluation vs zero-shot |
| `mcp_server.py` | MCP: two tools on an MCP server, usable by the agent or any MCP client |
| `agent.py` | LangGraph: StateGraph, conditional edges, bounded self-correction loop |
| `eval_agent.py`, `golden.jsonl` | Evaluation: DeepEval faithfulness + answer relevancy, LLM-as-a-judge |
| `api.py`, `history.py`, `static/index.html` | App: FastAPI streaming API, SQLite chat history, logs and per-prompt cost tracking, single-file web UI |
| `Dockerfile`, `deploy/hf-space/` | Deployment: Docker on Hugging Face Spaces or AWS EC2 (any Docker host works) |

## Results

| Router (400 held-out questions, unseen drugs + unseen phrasings) | Intent accuracy | Drug exact match |
|---|---|---|
| Qwen2.5-0.5B zero-shot | 19.0 % | 96.8 % |
| Qwen2.5-0.5B + LoRA | **98.5 %** | **100.0 %** |

LoRA r=16 on all linear layers, 2 epochs over 3,000 examples: 8.5 min on a free Colab T4.

| Agent (40-question golden set, judge: gpt-oss-120b) | Score |
|---|---|
| Faithfulness | **0.977** |
| Answer relevancy | **0.853** |
| Router intent accuracy (hand-written questions, no templates) | **100 %** |

## Setup

Full step-by-step guide (setup, run, share, pause, restart, Docker, AWS): **[RUNNING.md](RUNNING.md)**.

```bash
git clone https://github.com/Dhananjayadikane1/drugdesk-agent && cd drugdesk-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # add a free Groq key from console.groq.com (loaded automatically)
curl -L -o drugs.zip https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip
mkdir data && tar -xf drugs.zip -C data && python load_reviews.py data   # -> reviews.db (215k reviews)
pytest -q               # no GPU/key/internet needed
python api.py           # app at http://localhost:8000 (add --lan to share on your Wi-Fi; API docs at /docs)
```

## The 3-day build plan

### Day 1: data + fine-tuning
1. `python make_dataset.py` creates `data/train.jsonl` (3,000) and `data/test.jsonl` (400).
   The test set uses **12 held-out drugs and held-out question templates**, so the score measures generalisation.
2. Download the [UCI Drug Review dataset](https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com),
   (direct link: https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip, 43 MB),
   unzip, then `python load_reviews.py path/to/folder` to build `reviews.db` (215,063 reviews, 3,671 drugs).
3. Open Google Colab, set **Runtime → T4 GPU**, upload the repo, then:
   ```
   !pip install -q -r requirements.txt
   !python make_dataset.py && python finetune.py      # ~20-40 min
   !python eval_router.py                              # zero-shot vs LoRA numbers for the README
   ```
   Download `router-lora/` (zip it first: `!zip -r router-lora.zip router-lora`).

### Day 2: MCP + LangGraph
4. `python mcp_server.py` runs the server. Inspect the tools with
   `npx @modelcontextprotocol/inspector python mcp_server.py`.
5. `python agent.py "Can I take ibuprofen with warfarin?"` runs the whole graph.
6. Try 10-15 questions by hand, note failures, and fix one (e.g. a prompt rule or a missing label field).
   Write that fix down: it's your best interview story.

### Day 3: evaluation + deployment
7. `python eval_agent.py` writes `eval_results.json` and prints mean faithfulness and relevancy.
8. `python api.py` opens the demo UI (http://localhost:8000; API docs at /docs). Optional browser test:
   `pip install playwright`, start `uvicorn api:app --port 8077`, then `python e2e_ui.py .`
9. Deploy on **Hugging Face Spaces** (free, 16 GB RAM, no card): create a Space with SDK **Docker → Blank**,
   upload the two files in `deploy/hf-space/` (`Dockerfile`, `README.md`), and add a **secret** `LLM_API_KEY`
   (your Groq key) in the Space settings. The Space clones this repo, builds `reviews.db` and downloads Qwen during
   the build (~10-15 min), then serves the API; `/` redirects to the interactive docs.
   Any other Docker host works too (EC2, a VPS, your laptop):
   `docker build -t drugdesk . && docker run -p 8000:8000 --env-file .env drugdesk`.

## Design decisions (and why)

- **Fine-tuned 0.5B router instead of asking the big LLM to classify.** It runs on CPU in about a second, costs nothing
  per call and returns strict JSON. The big model is only used where language quality matters.
- **Held-out drugs and templates in the test set.** Without this, the fine-tuned model just memorises phrasings and the
  accuracy number is meaningless.
- **MCP instead of plain Python functions.** The same tools work from the agent, Claude Desktop or any MCP client, and
  the data layer is decoupled from the agent.
- **Validator node with one retry.** Catches answers not supported by the sources; the retry is capped so a stubborn
  case can't loop or burn tokens.
- **Single-ingredient labels first.** openFDA returns combination products for "metformin" (e.g. sitagliptin +
  metformin) ahead of plain metformin; the tool ranks exact-name labels first so dosing isn't taken from a combo.
- **Focused interaction excerpts.** Label sections are cut to 2,500 chars, but in warfarin's label ibuprofen first
  appears at char ~4,450. For interaction questions the tool also returns the passage that mentions the other drug.
- **Fair baseline.** Zero-shot Qwen writes keys like `" Drugs"`; the parser normalises keys so the baseline isn't a
  strawman (drug extraction went from 0% to ~97% after this fix; intent stays ~19%, which is what LoRA fixes).
- **OTC label fallbacks.** Over-the-counter labels (e.g. ibuprofen) have no `drug_interactions` section, so the tool
  falls back to `ask_doctor_or_pharmacist` and `warnings`.

## Limitations
- Answers are general information, not medical advice.
- The router only knows five intents; mixed questions ("dose and side effects?") get one.
- The MCP server is spawned per request (~0.5 s); a long-lived session would cut latency.
- Answers take ~6-20 s on CPU (router ~2 s, openFDA ~1-8 s, two LLM calls); the router is pre-loaded at start-up.
