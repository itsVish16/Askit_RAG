"""SQLite user store (WAL mode)."""

import contextlib
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from src.config import DATA_DIR

DEFAULT_AUTH_DB = Path(os.getenv("AUTH_DB_PATH", str(DATA_DIR / "users.sqlite")))


def _connect(db_path: Path = DEFAULT_AUTH_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_users_db(db_path: Path = DEFAULT_AUTH_DB) -> None:
    with contextlib.closing(_connect(db_path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def create_user(
    name: str,
    email: str,
    password_hash: str,
    db_path: Path = DEFAULT_AUTH_DB,
) -> dict:
    init_users_db(db_path)
    normalized = email.strip().lower()
    created_at = datetime.now(timezone.utc).isoformat()
    with contextlib.closing(_connect(db_path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (name.strip(), normalized, password_hash, created_at),
        )
        user_id = cur.lastrowid
    return {
        "id": int(user_id),
        "name": name.strip(),
        "email": normalized,
        "created_at": created_at,
    }


def get_user_by_email(email: str, db_path: Path = DEFAULT_AUTH_DB) -> dict | None:
    init_users_db(db_path)
    with contextlib.closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash, created_at FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int, db_path: Path = DEFAULT_AUTH_DB) -> dict | None:
    init_users_db(db_path)
    with contextlib.closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT id, name, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None
