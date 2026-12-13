<p align="center">
  <img src="docs/assets/Askit_logo.png" alt="Askit" width="220" />
</p>

# Askit

Ask questions about uploaded documents and inspect the passages used for each answer. Askit supports PDFs, plain text and Markdown. Images and scanned pages require a vision model.

## Run locally

Copy the environment template and fill in the required Fireworks, Qdrant, Opik and JWT settings. Use a dedicated Qdrant collection for uploads.

```sh
cp backend/.env.example backend/.env
docker compose up --build
```

Open [Askit](http://localhost:3000), register, upload a document and wait for its status to reach `COMPLETED`. Ask about a specific passage and open the retrieval details. The [API docs](http://localhost:8000/docs) list the available endpoints. Use `/health` for liveness and `/ready` for dependency checks.

Uploads run inline by default. Setting `SQS_QUEUE_URL` queues work for a consumer with access to the same uploads and job database. Setting `S3_BUCKET_NAME` enables direct uploads. The API stores local state in `backend/data/`.

## Develop without Docker

Use Python 3.12 with uv and Node.js 22 with npm. Start the API and web app in separate terminals from the repository root after configuring `backend/.env`.

```sh
cd backend
uv sync --frozen --python 3.12
uv run uvicorn app.main:app --reload --port 8000
```

```sh
cd frontend
npm ci
npm run dev
```

The browser uses port 8000 on the current host. For a different API address, set `NEXT_PUBLIC_API_URL` in `frontend/.env.local` before running Next.js locally and configure `CORS_ORIGINS` on the backend.

## Project layout

| Directory | Responsibility |
| --- | --- |
| `backend/app/api` | FastAPI routes, authentication and response streaming |
| `backend/app/agent` | LangGraph routing, chat history and answer generation |
| `backend/app/ingestion` | File parsing, chunking, indexing and worker execution |
| `backend/app/retrieval` | Query expansion, Qdrant search, BM25 and reranking |
| `backend/app/queue` | S3, SQS and job status |
| `backend/app/db` | SQLite users and conversations |
| `backend/app/core` | Model clients, prompts, logging, redaction and credentials |
| `backend/app/evaluation` | Manual benchmark runner and metric storage |
| `frontend` | Next.js pages, React components and API client |

## Checks

From `backend/`, run `uv run --frozen pytest -q` and `uv run --frozen ruff check app scripts tests`. From `frontend/`, run `npm run typecheck` and `npm run build`.

See [test fixtures and PDF limitations](backend/tests/README.md), [benchmark setup and historical scores](docs/evaluation.md) and the [rebuild plan](docs/rebuild-plan.md). The current integration uses Opik. The plan covers the move to LangSmith.
