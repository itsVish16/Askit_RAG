import uuid

from langchain_core.documents import Document

from app.config import settings
from app.ingestion import flow, nodes


def _new_job_id():
    return "job_" + uuid.uuid4().hex[:8]


def test_missing_file_routes_to_failed(status_module):
    job_id = _new_job_id()
    status_module.create_job(job_id, "u1", "/tmp/__definitely_not_here__.pdf", "sha")

    result = flow.worker_agent.invoke(
        {
            "job_id": job_id,
            "file_path": "/tmp/__definitely_not_here__.pdf",
            "user_id": "u1",
            "sha256": "sha",
            "attempts": 0,
            "error_type": None,
            "last_error": None,
        }
    )

    assert result["final_state"] == "FAILED"
    assert result["error_type"] == "permanent"
    assert "not found" in result["last_error"]
    row = status_module.get_job(job_id)
    assert row["state"] == "FAILED"
    assert row["error"] is not None
    assert row["num_chunks"] is None


def test_transient_qdrant_failure_routes_to_retrying(status_module, monkeypatch, tmp_path):

    monkeypatch.setattr(
        nodes, "load_document", lambda path, user_id: [Document(page_content="page 1 about covid")]
    )
    monkeypatch.setattr(nodes, "chunk_documents", lambda docs: [Document(page_content="chunk A")])

    class QdrantBoom(Exception):
        pass

    def boom(*args, **kwargs):
        raise QdrantBoom("Qdrant 503")

    monkeypatch.setattr(nodes, "embed_and_upsert", boom)

    fake_pdf = tmp_path / "will_extract.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 stub")

    job_id = _new_job_id()
    status_module.create_job(job_id, "u1", str(fake_pdf), "sha")

    result = flow.worker_agent.invoke(
        {
            "job_id": job_id,
            "file_path": str(fake_pdf),
            "user_id": "u1",
            "sha256": "sha",
            "attempts": 2,
            "error_type": None,
            "last_error": None,
        }
    )

    assert result["final_state"] == "RETRYING"
    assert result["error_type"] == "transient"
    assert "Qdrant 503" in result["last_error"]
    row = status_module.get_job(job_id)
    assert row["state"] == "RETRYING"
    assert row["attempts"] == 3


def test_permanent_failure_on_empty_pdf(status_module, monkeypatch, tmp_path):
    monkeypatch.setattr(nodes, "load_document", lambda path, user_id: [])
    monkeypatch.setattr(nodes, "chunk_documents", lambda docs: [])

    fake_pdf = tmp_path / "empty.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 stub")

    job_id = _new_job_id()
    status_module.create_job(job_id, "u1", str(fake_pdf), "sha")

    result = flow.worker_agent.invoke(
        {
            "job_id": job_id,
            "file_path": str(fake_pdf),
            "user_id": "u1",
            "sha256": "sha",
            "attempts": 0,
            "error_type": None,
            "last_error": None,
        }
    )

    assert result["final_state"] == "FAILED"
    assert result["error_type"] == "permanent"
    row = status_module.get_job(job_id)
    assert row["state"] == "FAILED"


def test_too_many_pages_routes_to_failed(status_module, monkeypatch, tmp_path):

    monkeypatch.setattr(
        nodes,
        "load_document",
        lambda path, user_id: [
            Document(page_content=f"p{i}") for i in range(settings.MAX_PDF_PAGES + 10)
        ],
    )

    fake_pdf = tmp_path / "huge.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 stub")

    job_id = _new_job_id()
    status_module.create_job(job_id, "u1", str(fake_pdf), "sha")
    result = flow.worker_agent.invoke(
        {
            "job_id": job_id,
            "file_path": str(fake_pdf),
            "user_id": "u1",
            "sha256": "sha",
            "attempts": 0,
            "error_type": None,
            "last_error": None,
        }
    )
    assert result["final_state"] == "FAILED"
    assert "too many" in result["last_error"]


def test_happy_path_records_completed(status_module, monkeypatch, tmp_path):

    monkeypatch.setattr(
        nodes,
        "load_document",
        lambda path, user_id: [Document(page_content="page 1"), Document(page_content="page 2")],
    )
    monkeypatch.setattr(
        nodes,
        "chunk_documents",
        lambda docs: [
            Document(page_content="chunk A"),
            Document(page_content="chunk B"),
            Document(page_content="chunk C"),
        ],
    )
    received = {}

    def fake_upsert(chunks, ids=None, **kwargs):
        received["n"] = len(chunks)
        received["ids"] = ids

    monkeypatch.setattr(nodes, "embed_and_upsert", fake_upsert)

    fake_pdf = tmp_path / "happy.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 stub")

    job_id = _new_job_id()
    status_module.create_job(job_id, "u1", str(fake_pdf), "sha")
    result = flow.worker_agent.invoke(
        {
            "job_id": job_id,
            "file_path": str(fake_pdf),
            "user_id": "u1",
            "sha256": "sha",
            "attempts": 0,
            "error_type": None,
            "last_error": None,
        }
    )

    assert result["final_state"] == "COMPLETED"
    assert received["n"] == 3
    assert received["ids"] is not None and len(received["ids"]) == 3
    assert len(set(received["ids"])) == 3
    row = status_module.get_job(job_id)
    assert row["state"] == "COMPLETED"
    assert row["num_chunks"] == 3
    assert row["error"] is None
