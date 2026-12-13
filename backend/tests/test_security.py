from datetime import UTC, datetime, timedelta

import jwt

from app.config import settings
from app.core.security import create_jwt, decode_jwt, hash_password, verify_password


def test_hash_and_verify_password():
    h = hash_password("s3cret-pass")
    assert h != "s3cret-pass"
    assert verify_password("s3cret-pass", h) is True
    assert verify_password("wrong", h) is False


def test_hash_is_salt_randomized():
    assert hash_password("same-pass") != hash_password("same-pass")


def test_jwt_round_trip():
    token = create_jwt("user-123")
    assert decode_jwt(token) == "user-123"


def test_decode_invalid_token_returns_none():
    assert decode_jwt("not.a.jwt") is None
    assert decode_jwt("garbage") is None


def test_decode_token_signed_with_other_secret(monkeypatch):
    token = create_jwt("user-123")
    monkeypatch.setattr("app.config.settings.JWT_SECRET", "different-offline-test-key-for-jwt-only")
    assert decode_jwt(token) is None


def test_expired_jwt_rejected():
    expired = jwt.encode(
        {"sub": "u1", "exp": datetime.now(UTC) - timedelta(seconds=5)},
        settings.JWT_SECRET,
        algorithm=settings.JWT_ALG,
    )
    assert decode_jwt(expired) is None


def test_jwt_without_exp_rejected():
    no_exp = jwt.encode({"sub": "u1"}, settings.JWT_SECRET, algorithm=settings.JWT_ALG)
    assert decode_jwt(no_exp) is None


def test_fresh_jwt_contains_exp():
    token = create_jwt("u1", expires_hours=1)
    assert decode_jwt(token) == "u1"
