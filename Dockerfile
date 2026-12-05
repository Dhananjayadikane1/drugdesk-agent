FROM python:3.11-slim
WORKDIR /app
# CPU-only torch keeps the image ~2 GB instead of ~8 GB
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py golden.jsonl ./
COPY router-lora/ router-lora/
COPY reviews.db .
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
