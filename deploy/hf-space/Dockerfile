# Hugging Face Space (Docker SDK). Builds the app straight from GitHub, so the Space
# itself only holds this Dockerfile and README.md. Secret needed: LLM_API_KEY (Groq key).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
# Spaces run containers as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only torch keeps the image ~2 GB instead of ~8 GB
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
RUN git clone --depth 1 https://github.com/Dhananjayadikane1/drugdesk-agent.git .
RUN pip install --no-cache-dir --user -r requirements-serve.txt

# Build the patient-review DB (215k Drugs.com reviews) inside the image: no 119 MB upload
ADD --chown=user https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip /tmp/drugs.zip
RUN python -m zipfile -e /tmp/drugs.zip data && python load_reviews.py data && rm -rf data /tmp/drugs.zip

# Download Qwen + merge the LoRA adapter once at build time, so the first request is fast
RUN python -c "import router; router.load('router-lora')"

EXPOSE 7860
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
