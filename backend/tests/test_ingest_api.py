from io import BytesIO

import pytest
from fastapi import HTTPException

from app.api import ingest


async def test_queue_failure_leaves_terminal_job(status_module, monkeypatch):
    def unavailable(**job):
        raise ConnectionError("queue unavailable")

    monkeypatch.setattr(ingest.sqs, "is_configured", lambda: True)
    monkeypatch.setattr(ingest.sqs, "send_job", unavailable)

    with pytest.raises(HTTPException) as failure:
        await ingest._submit_job("job", "user", "notes.txt", "hash")

    assert failure.value.status_code == 503
    assert status_module.get_job("job")["state"] == "FAILED"
    assert status_module.list_pending_jobs() == []


async def test_inline_text_upload_reaches_index(status_module, monkeypatch, tmp_path):
    indexed = []

    def capture(chunks, ids):
        indexed.extend(chunks)

    monkeypatch.setattr(ingest.sqs, "is_configured", lambda: False)
    monkeypatch.setattr(ingest.settings, "INGEST_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr("app.ingestion.nodes.embed_and_upsert", capture)

    upload = ingest.UploadFile(file=BytesIO(b"Test document"), filename="notes.txt")
    user = ingest.UserPublic(id="alice", name="Alice", email="alice@example.com")
    result = await ingest.ingest_pdf_endpoint(upload, user)

    assert result.state == "completed"
    assert status_module.get_job(result.job_id)["state"] == "COMPLETED"
    assert [chunk.page_content for chunk in indexed] == ["Test document"]
    assert indexed[0].metadata["user_id"] == user.id
