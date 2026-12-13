from qdrant_client.models import Filter

from app.retrieval.qdrant import user_scope_filter


def test_user_scope_filter_none_when_no_user_id():
    assert user_scope_filter(None) is None
    assert user_scope_filter("") is None


def test_user_scope_filter_for_named_user():
    f = user_scope_filter("u_42")
    assert isinstance(f, Filter)
    cond = f.must[0]
    assert cond.key == "metadata.user_id"
    assert cond.match.value == "u_42"


def test_user_scope_filter_distinct_per_user():
    a = user_scope_filter("alice").must[0].match.value
    b = user_scope_filter("bob").must[0].match.value
    assert a == "alice"
    assert b == "bob"
    assert a != b
