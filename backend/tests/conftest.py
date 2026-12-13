"""Configure stub services before test modules import the application."""

import pytest


def pytest_configure(config):
    env = pytest.MonkeyPatch()
    config.add_cleanup(env.undo)

    values = {
        "PYTHON_DOTENV_DISABLED": "1",
        "FIREWORKS_API_KEY": "offline-test",
        "FIREWORKS_BASE_URL": "http://127.0.0.1:1/v1",
        "FIREWORKS_MODEL_NAME": "offline-test",
        "FIREWORKS_VISION_MODEL_NAME": "",
        "QDRANT_URL": "https://127.0.0.1:1",
        "QDRANT_API_KEY": "",
        "OPIK_TRACK_DISABLE": "true",
        "JWT_SECRET": "offline-test-key-for-jwt-validation-only",
        "AWS_EC2_METADATA_DISABLED": "true",
    }
    for name, value in values.items():
        env.setenv(name, value)


@pytest.fixture
def status_module(tmp_path, monkeypatch):
    from app.queue import status

    monkeypatch.setattr("app.config.settings.INGEST_STATUS_DB_PATH", str(tmp_path / "jobs.sqlite"))
    monkeypatch.setattr(status, "_conn", None)
    monkeypatch.setattr(status, "_initialized", False)
    yield status
    if status._conn is not None:
        status._conn.close()


@pytest.fixture
def users_module(tmp_path, monkeypatch):
    from app.db import users

    monkeypatch.setattr("app.config.settings.AUTH_DB_PATH", str(tmp_path / "users.sqlite"))
    monkeypatch.setattr(users, "_conn", None)
    monkeypatch.setattr(users, "_initialized", False)
    yield users
    if users._conn is not None:
        users._conn.close()
