"""SQS publisher and consumer helpers for scalable ingestion workers."""

import json
from functools import lru_cache

from src.config import AWS_REGION, S3_ENDPOINT_URL, SQS_QUEUE_URL


def is_sqs_configured() -> bool:
    return bool(SQS_QUEUE_URL)


@lru_cache(maxsize=1)
def get_sqs_client():
    import boto3

    kwargs: dict = {"region_name": AWS_REGION}
    # Allow LocalStack / ElasticMQ override via S3_ENDPOINT_URL when set for local testing.
    if S3_ENDPOINT_URL:
        kwargs["endpoint_url"] = S3_ENDPOINT_URL
    return boto3.client("sqs", **kwargs)


def publish_ingestion_job(payload: dict) -> str:
    if not SQS_QUEUE_URL:
        raise RuntimeError("SQS_QUEUE_URL is not configured.")
    resp = get_sqs_client().send_message(
        QueueUrl=SQS_QUEUE_URL,
        MessageBody=json.dumps(payload),
    )
    return str(resp.get("MessageId", ""))


def receive_ingestion_jobs(
    max_messages: int = 1,
    wait_seconds: int = 20,
    visibility_timeout: int = 300,
) -> list[dict]:
    if not SQS_QUEUE_URL:
        raise RuntimeError("SQS_QUEUE_URL is not configured.")
    resp = get_sqs_client().receive_message(
        QueueUrl=SQS_QUEUE_URL,
        MaxNumberOfMessages=max_messages,
        WaitTimeSeconds=wait_seconds,
        VisibilityTimeout=visibility_timeout,
    )
    return list(resp.get("Messages", []))


def delete_message(receipt_handle: str) -> None:
    if not SQS_QUEUE_URL:
        return
    get_sqs_client().delete_message(
        QueueUrl=SQS_QUEUE_URL,
        ReceiptHandle=receipt_handle,
    )
