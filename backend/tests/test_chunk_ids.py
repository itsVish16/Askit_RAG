import uuid

from app.ingestion.chunk_ids import chunk_ids, deterministic_point_id


def test_deterministic():
    a = deterministic_point_id("u1", "sha", 0)
    b = deterministic_point_id("u1", "sha", 0)
    assert a == b


def test_sensitive_to_user_id():
    assert deterministic_point_id("u1", "sha", 0) != deterministic_point_id("u2", "sha", 0)


def test_sensitive_to_sha():
    assert deterministic_point_id("u1", "sha_old", 0) != deterministic_point_id("u1", "sha_new", 0)


def test_sensitive_to_chunk_index():
    assert deterministic_point_id("u1", "sha", 0) != deterministic_point_id("u1", "sha", 1)


def test_returns_valid_uuid_string():
    for i in range(3):
        u = uuid.UUID(deterministic_point_id("u1", "sha", i))
        assert str(u) == deterministic_point_id("u1", "sha", i)


def test_chunk_ids_length_and_alignment():
    ids = chunk_ids("u1", "sha", 5)
    assert len(ids) == 5
    assert len(set(ids)) == 5
    for i, expected in enumerate(ids):
        assert deterministic_point_id("u1", "sha", i) == expected
