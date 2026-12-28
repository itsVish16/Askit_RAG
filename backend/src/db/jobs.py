"""SQLite ingestion job store (WAL mode)."""

import contextlib
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.config import DATA_DIR

DEFAULT_JOBS_DB = Path(os.getenv("AUTH_DB_PATH", str(DATA_DIR / "users.sqlite")))


def _connect(db_path: Path = DEFAULT_JOBS_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_jobs_db(db_path: Path = DEFAULT_JOBS_DB) -> None:
    with contextlib.closing(_connect(db_path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ingestion_jobs (
                job_id TEXT PRIMARY KEY,
                owner_id INTEGER,
                doc_name TEXT NOT NULL,
                filename TEXT NOT NULL,
                status TEXT NOT NULL,
                pages INTEGER DEFAULT 0,
                chunks INTEGER DEFAULT 0,
                collection TEXT NOT NULL,
                s3_key TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(ingestion_jobs)").fetchall()
        }
        if "s3_key" not in cols:
            conn.execute("ALTER TABLE ingestion_jobs ADD COLUMN s3_key TEXT")


def create_job(
    doc_name: str,
    filename: str,
    collection: str,
    owner_id: int | None = None,
    s3_key: str | None = None,
    initial_status: str = "queued",
    db_path: Path = DEFAULT_JOBS_DB,
) -> dict:
    init_jobs_db(db_path)
    job_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with contextlib.closing(_connect(db_path)) as conn, conn:
        conn.execute(
            """
            INSERT INTO ingestion_jobs
              (job_id, owner_id, doc_name, filename, status, collection, s3_key, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (job_id, owner_id, doc_name, filename, initial_status, collection, s3_key, now, now),
        )
    job = get_job(job_id, db_path=db_path)
    assert job is not None
    return job


def update_job(
    job_id: str,
    status: str,
    pages: int | None = None,
    chunks: int | None = None,
    error: str | None = None,
    s3_key: str | None = None,
    db_path: Path = DEFAULT_JOBS_DB,
) -> dict | None:
    init_jobs_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    fields = ["status = ?", "updated_at = ?"]
    params: list = [status, now]
    if pages is not None:
        fields.append("pages = ?")
        params.append(pages)
    if chunks is not None:
        fields.append("chunks = ?")
        params.append(chunks)
    if error is not None:
        fields.append("error = ?")
        params.append(error)
    if s3_key is not None:
        fields.append("s3_key = ?")
        params.append(s3_key)
    params.append(job_id)
    with contextlib.closing(_connect(db_path)) as conn, conn:
        conn.execute(
            f"UPDATE ingestion_jobs SET {', '.join(fields)} WHERE job_id = ?",
            params,
        )
    return get_job(job_id, db_path=db_path)


def get_job(job_id: str, db_path: Path = DEFAULT_JOBS_DB) -> dict | None:
    init_jobs_db(db_path)
    with contextlib.closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM ingestion_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
    return dict(row) if row else None


def list_jobs(
    owner_id: int | None = None,
    limit: int = 50,
    db_path: Path = DEFAULT_JOBS_DB,
) -> list[dict]:
    init_jobs_db(db_path)
    with contextlib.closing(_connect(db_path)) as conn:
        if owner_id is None:
            rows = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE owner_id IS NULL ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE owner_id = ? ORDER BY created_at DESC LIMIT ?",
                (owner_id, limit),
            ).fetchall()
    return [dict(r) for r in rows]
