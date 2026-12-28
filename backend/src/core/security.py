"""Password hashing (bcrypt) and JWT token helpers."""

import os
import secrets
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from src.config import DATA_DIR

JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = int(os.getenv("JWT_EXPIRE_HOURS", "24"))
_DEV_SECRET_FILE = DATA_DIR / ".jwt_secret"

_cached_dev_secret: str | None = None


def _jwt_secret() -> str:
    global _cached_dev_secret
    env_secret = os.getenv("JWT_SECRET", "").strip()
    if env_secret:
        return env_secret
    if os.getenv("ENV", "dev").lower() == "prod":
        raise RuntimeError("JWT_SECRET must be set in production.")
    if _cached_dev_secret is not None:
        return _cached_dev_secret

    # Persist a local dev secret across restarts so logins don't randomly expire.
    if _DEV_SECRET_FILE.exists():
        stored = _DEV_SECRET_FILE.read_text().strip()
        if stored:
            _cached_dev_secret = stored
            return stored

    generated = secrets.token_hex(32)
    try:
        _DEV_SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
        _DEV_SECRET_FILE.write_text(generated)
        os.chmod(_DEV_SECRET_FILE, 0o600)
    except OSError:
        pass
    _cached_dev_secret = generated
    return generated


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


def create_access_token(user_id: int, email: str, name: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "email": email,
        "name": name,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=JWT_EXPIRE_HOURS)).timestamp()),
    }
    return jwt.encode(payload, _jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> dict:
    return jwt.decode(token, _jwt_secret(), algorithms=[JWT_ALGORITHM])
