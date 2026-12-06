import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.cache.cache_warmer import get_qdrant_client, warm_cache
from app.cache.semantic_cache import add_to_cache, check_cache
from app.config import get_settings


class BrokenQdrant:
    """Stands in for an unreachable cluster: every network call fails like the deleted one did."""

    def query_points(self, *args, **kwargs):
        raise ConnectionResetError("[Errno 104] Connection reset by peer")

    def upsert(self, *args, **kwargs):
        raise ConnectionResetError("[Errno 104] Connection reset by peer")


def test_check_cache_unreachable_is_miss():
    result = check_cache("show all customers", client=BrokenQdrant())
    assert result["hit"] is False
    assert result["sql"] is None
    assert "reset" in result["error"]


def test_check_cache_missing_collection_is_miss():
    client = get_qdrant_client(":memory:")  # fresh, never warmed -> collection does not exist
    result = check_cache("show all customers", client=client)
    assert result["hit"] is False


def test_add_to_cache_failure_returns_false():
    assert add_to_cache("show all customers", "SELECT * FROM customers;", client=BrokenQdrant()) is False


def test_add_to_cache_success_returns_true():
    client = get_qdrant_client(":memory:")
    warm_cache(client=client)
    assert add_to_cache("customers list please", "SELECT * FROM customers;", client=client) is True


def test_collection_name_comes_from_settings():
    client = get_qdrant_client(":memory:")
    warm_cache(client=client)
    assert client.collection_exists(get_settings().qdrant_collection)


class FakeRouter:
    def invoke(self, state):
        return {"source": "compiled", "sql": "SELECT 1 AS one", "confidence": 0.9}


def test_service_answers_when_cache_down():
    from app.main import QueryService

    engine = create_engine("sqlite:///:memory:", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    service = QueryService(router=FakeRouter(), qdrant_client=BrokenQdrant(),
                           db_engine=engine, readonly_engine=engine)
    result = service.process("anything")
    assert result["execution"]["success"] is True
    assert result["source"] == "compiled"


def test_embedded_path_persists(tmp_path):
    path = str(tmp_path / "q")
    client = get_qdrant_client(path)
    seeded = warm_cache(client=client)
    client.close()

    reopened = get_qdrant_client(path)
    assert reopened.count(get_settings().qdrant_collection).count == seeded == 30
    reopened.close()


def test_unset_location_falls_back_to_memory(monkeypatch):
    from app.config import Settings
    import app.cache.cache_warmer as cw

    monkeypatch.setattr(cw, "get_settings", lambda: Settings())
    client = cw.get_qdrant_client()
    assert client.get_collections().collections == []
