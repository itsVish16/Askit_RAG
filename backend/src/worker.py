"""Background ingestion worker consuming PDF jobs from SQS (or local thread).

Run standalone in production:
    uv run python -m src.worker
"""

import json
import logging
import signal
import tempfile
from pathlib import Path

from src.config import SQS_QUEUE_URL
from src.db.jobs import update_job
from src.queue.sqs import delete_message, is_sqs_configured, receive_ingestion_jobs
from src.services.rag_service import rag_service
from src.storage.s3 import download_to_path

logger = logging.getLogger("askit.worker")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

MAX_PDF_BYTES = 50 * 1024 * 1024
_STOP = False


class InvalidPDFError(ValueError):
    """Non-retryable validation failure for uploaded files."""


def process_ingestion_job(payload: dict) -> dict:
    """Download a PDF from S3 (or read local path), validate it, and index into Qdrant."""
    job_id = str(payload["job_id"])
    doc_name = str(payload["doc_name"])
    filename = str(payload.get("filename") or f"{doc_name}.pdf")
    owner_id = payload.get("owner_id")
    s3_key = payload.get("s3_key")
    local_path = payload.get("local_path")

    def on_stage(stage: str, pages: int | None = None, chunks: int | None = None) -> None:
        update_job(job_id, status=stage, pages=pages, chunks=chunks)

    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        if s3_key:
            on_stage("downloading")
            tmp_dir = tempfile.TemporaryDirectory(prefix="askit_ingest_")
            target = Path(tmp_dir.name) / Path(filename).name
            download_to_path(s3_key, target)
            # Keep filename stem aligned with namespaced doc_name stored in Qdrant.
            if target.stem != doc_name:
                renamed = target.with_name(f"{doc_name}.pdf")
                target.rename(renamed)
                target = renamed
        elif local_path:
            target = Path(local_path)
        else:
            raise InvalidPDFError("Job payload missing both 's3_key' and 'local_path'.")

        if not target.exists():
            raise InvalidPDFError(f"Source PDF not found: {target.name}")
        size = target.stat().st_size
        if size == 0:
            raise InvalidPDFError("Uploaded file is empty.")
        if size > MAX_PDF_BYTES:
            raise InvalidPDFError("Uploaded file exceeds 50 MB limit.")
        with target.open("rb") as handle:
            if handle.read(4) != b"%PDF":
                raise InvalidPDFError("File header does not match a valid PDF.")

        res = rag_service.ingest_pdf(target, owner_id=owner_id, on_stage=on_stage)
        update_job(job_id, status="ready", pages=res["pages"], chunks=res["chunks"])
        logger.info(
            "job=%s doc=%s status=ready pages=%s chunks=%s elapsed=%ss",
            job_id,
            res["doc_name"],
            res["pages"],
            res["chunks"],
            res["elapsed_sec"],
        )
        return res
    except Exception as exc:
        update_job(job_id, status="failed", error=str(exc))
        logger.exception("job=%s doc=%s status=failed error=%s", job_id, doc_name, exc)
        raise
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def _handle_signal(signum, _frame) -> None:
    global _STOP
    logger.info("Received signal %s; shutting down after current job.", signum)
    _STOP = True


def run_worker() -> None:
    if not is_sqs_configured():
        raise RuntimeError("SQS_QUEUE_URL must be set to run the standalone SQS worker.")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    logger.info("Ingestion worker listening on %s", SQS_QUEUE_URL)

    while not _STOP:
        try:
            messages = receive_ingestion_jobs(max_messages=1, wait_seconds=20)
        except Exception:
            logger.exception("Failed polling SQS; retrying.")
            continue

        for msg in messages:
            receipt = msg["ReceiptHandle"]
            try:
                payload = json.loads(msg["Body"])
            except ValueError:
                logger.error("Dropping malformed SQS message: %s", msg.get("MessageId"))
                delete_message(receipt)
                continue

            try:
                process_ingestion_job(payload)
                delete_message(receipt)
            except InvalidPDFError:
                # Permanent validation error: don't burn retries in a poison loop.
                delete_message(receipt)
            except Exception:
                # Leave message on queue so SQS visibility timeout retries it (or routes to DLQ).
                logger.warning("Leaving job=%s on queue for retry.", payload.get("job_id"))


if __name__ == "__main__":
    run_worker()
