import pytest
from fastapi import HTTPException

from app.api import ask
from app.db import chat


@pytest.fixture
def chat_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAT_DB_PATH", str(tmp_path / "chat.sqlite"))
    monkeypatch.setattr(chat, "_conn", None)
    monkeypatch.setattr(chat, "_conn_initialized", False)
    monkeypatch.setattr(chat, "_pending", [])
    yield chat
    if chat._conn is not None:
        chat._conn.close()


def test_session_ownership_blocks_other_user(chat_store):
    chat_store.create_session("sess-owned", "user-a", "Private chat")
    ask._verify_session_ownership("sess-owned", "user-a")

    with pytest.raises(HTTPException) as exc_info:
        ask._verify_session_ownership("sess-owned", "user-b")
    assert exc_info.value.status_code == 404


def test_chat_delete_cascades_messages(chat_store):
    chat_store.create_session("sess-1", "user-a", "Test")
    chat_store.queue_message("sess-1", "human", "hello")
    chat_store.flush()
    assert chat_store.message_count("sess-1") == 1

    assert chat_store.delete_session("sess-1", "user-a") is True
    assert chat_store.message_count("sess-1") == 0
