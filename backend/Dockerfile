FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache \
    DISABLE_LOCAL_MODELS=true \
    USE_MARKDOWN_TABLES=false

WORKDIR /app

COPY requirements-prod.txt ./
RUN pip install --upgrade pip && pip install -r requirements-prod.txt

# Pre-fetch ONLY the small tokenizer.json file (zero model weights) so PDF chunking works offline.
RUN python -c "from huggingface_hub import hf_hub_download; hf_hub_download('BAAI/bge-m3', 'tokenizer.json')"

ENV HF_HUB_OFFLINE=1

COPY src ./src
COPY benchmarks ./benchmarks

RUN useradd --create-home --uid 1000 askit && \
    mkdir -p /app/data/raw/pdf /app/data/processed && \
    chown -R askit:askit /app

USER askit

EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
