---
title: DrugDesk
emoji: 💊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Medicine Q&A agent with LoRA router, MCP tools, LangGraph
---

# DrugDesk

Medicine Q&A agent grounded in openFDA drug labels and 215k patient reviews.
LoRA-tuned Qwen2.5-0.5B router → MCP tools → LangGraph answer + validator loop.

Code, training and evaluation: https://github.com/Dhananjayadikane1/drugdesk-agent

Open **/docs** to try `POST /ask`, e.g. `{"question": "Can I take ibuprofen with warfarin?"}`.
General information only, not medical advice.
