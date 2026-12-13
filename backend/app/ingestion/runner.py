"""In-process SQS consumer that runs the worker LangGraph per message."""

import threading
import time

from opik.integrations.langchain import OpikTracer

from app.config import settings
from app.core.logger import get_logger
from app.ingestion.flow import worker_agent
from app.queue import sqs
from app.queue import status as job_status

logger = get_logger(__name__)

_stop_event: threading.Event | None = None
_thread: threading.Thread | None = None


def start_worker_thread() -> None:
    global _stop_event, _thread
    if not settings.INGEST_WORKER_ENABLED:
        logger.info("Ingest worker disabled")
        return
    if not sqs.is_configured():
        logger.warning("Ingest worker enabled but SQS_QUEUE_URL is unset")
        return
    if _thread is not None and _thread.is_alive():
        return
    _stop_event = threading.Event()
    _thread = threading.Thread(target=_worker_loop, name="ingest-worker", daemon=True)
    _thread.start()
    logger.info("Ingest worker started")


def stop_worker_thread(timeout: float = 5.0) -> None:
    global _stop_event, _thread
    if _stop_event is None or _thread is None:
        return
    _stop_event.set()
    _thread.join(timeout=timeout)
    if _thread.is_alive():
        logger.warning("Ingest worker did not stop within %.1f seconds", timeout)
    else:
        logger.info("Ingest worker stopped")
    _stop_event = None
    _thread = None


def _worker_loop() -> None:
    while _stop_event is not None and not _stop_event.is_set():
        try:
            msg = sqs.receive_one()
        except Exception as exc:
            logger.error("SQS receive failed; retrying in 10 seconds: %s", exc)
            _sleep_interruptible(10)
            continue
        if msg is None:
            continue
        _process_message(msg)


def _process_message(msg: dict) -> None:
    job_id = msg.get("job_id", "<no-job-id>")
    receipt = msg.get("receipt_handle", "")
    file_path = msg.get("file_path", "")
    user_id = msg.get("user_id", "")
    sha256 = msg.get("sha256", "")
    attempts = max(int(msg.get("attempts", 0)), int(msg.get("receive_count", 0)) - 1)

    logger.info("Processing job %s (attempt %d)", job_id, attempts + 1)
    job_status.set_state(job_id, "PROCESSING", attempts=attempts + 1)

    try:
        result = worker_agent.invoke(
            {
                "job_id": job_id,
                "file_path": file_path,
                "user_id": user_id,
                "sha256": sha256,
                "attempts": attempts,
                "error_type": None,
                "last_error": None,
            },
            config={"callbacks": [OpikTracer(thread_id=job_id)]},
        )
        final = result.get("final_state", "COMPLETED")
    except Exception as exc:
        logger.exception("Ingest graph failed for job %s", job_id)
        job_status.set_state(job_id, "RETRYING", attempts=attempts + 1, error=str(exc))
        final = "RETRYING"

    if final == "RETRYING":
        logger.info("Job %s awaiting SQS redelivery", job_id)
        return

    if receipt:
        try:
            sqs.delete_message(receipt)
        except Exception as exc:
            logger.warning("Could not acknowledge job %s: %s", job_id, exc)
    logger.info("Job %s finished with state %s", job_id, final)


def _sleep_interruptible(seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if _stop_event is not None and _stop_event.is_set():
            return
        time.sleep(min(0.5, deadline - time.monotonic()))
