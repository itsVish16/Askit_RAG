"""S3 presigned upload and object helpers (supports AWS S3, MinIO, R2, LocalStack)."""

from functools import lru_cache
from pathlib import Path

from src.config import (
    AWS_REGION,
    S3_BUCKET,
    S3_ENDPOINT_URL,
    S3_PREFIX,
    S3_PRESIGN_EXPIRES,
)


def is_s3_configured() -> bool:
    return bool(S3_BUCKET)


def build_object_key(job_id: str, filename: str, owner_id: int | None = None) -> str:
    scope = f"u{owner_id}" if owner_id is not None else "public"
    prefix = S3_PREFIX.strip("/") or "uploads"
    return f"{prefix}/{scope}/{job_id}_{filename}"


@lru_cache(maxsize=1)
def get_s3_client():
    import boto3
    from botocore.config import Config

    # Always sign against the regional endpoint so newly created buckets never 307-redirect
    # (browsers reject CORS preflights on S3 307 redirects).
    endpoint = S3_ENDPOINT_URL or f"https://s3.{AWS_REGION}.amazonaws.com"
    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        endpoint_url=endpoint,
        config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
    )


def create_presigned_put_url(
    key: str,
    content_type: str = "application/pdf",
    expires_in: int = S3_PRESIGN_EXPIRES,
) -> str:
    if not S3_BUCKET:
        raise RuntimeError("S3_BUCKET is not configured.")
    return get_s3_client().generate_presigned_url(
        ClientMethod="put_object",
        Params={
            "Bucket": S3_BUCKET,
            "Key": key,
            "ContentType": content_type,
        },
        ExpiresIn=expires_in,
    )


def head_object(key: str) -> dict:
    if not S3_BUCKET:
        raise RuntimeError("S3_BUCKET is not configured.")
    return get_s3_client().head_object(Bucket=S3_BUCKET, Key=key)


def download_to_path(key: str, dest: Path) -> Path:
    if not S3_BUCKET:
        raise RuntimeError("S3_BUCKET is not configured.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    get_s3_client().download_file(S3_BUCKET, key, str(dest))
    return dest


def delete_object(key: str) -> None:
    if not S3_BUCKET or not key:
        return
    get_s3_client().delete_object(Bucket=S3_BUCKET, Key=key)
