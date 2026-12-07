# Local / any-cloud image. Build from the repo root: docker build -t drugdesk .
# Secret at runtime: --env-file .env (LLM_API_KEY). For Hugging Face Spaces see deploy/hf-space/.
FROM python:3.11-slim
WORKDIR /app
# CPU-only torch keeps the image ~2 GB instead of ~8 GB
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY *.py ./
COPY static/ static/
COPY router-lora/ router-lora/
# Build the patient-review DB inside the image (no 119 MB file to copy around)
ADD https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip /tmp/drugs.zip
RUN python -m zipfile -e /tmp/drugs.zip data && python load_reviews.py data && rm -rf data /tmp/drugs.zip
# Download Qwen + merge the adapter at build time so the first request is fast
RUN python -c "import router; router.load('router-lora')"
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
