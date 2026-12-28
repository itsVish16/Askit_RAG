FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-prod.txt ./
RUN pip install --upgrade pip && pip install -r requirements-prod.txt

COPY src ./src

# Pre-create shared data dir for SQLite WAL DB and persistent JWT secret if unset.
RUN useradd --create-home --uid 1000 askit && \
    mkdir -p /app/data/raw/pdf /app/data/processed && \
    chown -R askit:askit /app

USER askit

EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
