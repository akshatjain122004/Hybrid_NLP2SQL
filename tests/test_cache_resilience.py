import json
import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.cache.cache_warmer import SEED_PATH, get_qdrant_client, warm_cache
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
    assert reopened.count(get_settings().qdrant_collection).count == seeded == len(json.loads(SEED_PATH.read_text(encoding="utf-8")))
    reopened.close()


def test_unset_location_falls_back_to_memory(monkeypatch):
    from app.config import Settings
    import app.cache.cache_warmer as cw

    monkeypatch.setattr(cw, "get_settings", lambda: Settings())
    client = cw.get_qdrant_client()
    assert client.get_collections().collections == []


# --- Task B2: the cache never matches questions whose literals differ ------------------


@pytest.fixture(scope="module")
def literal_cache():
    client = get_qdrant_client(":memory:")
    add_to_cache("orders that are shipped", "SELECT * FROM orders WHERE LOWER(status) = LOWER('Shipped')", client=client)
    add_to_cache("top 5 products by rating", "SELECT * FROM products ORDER BY rating DESC LIMIT 5", client=client)
    add_to_cache("orders from this month", "SELECT * FROM orders WHERE order_date >= date_trunc('month', now())", client=client)
    yield client
    client.close()


def test_different_status_value_is_miss(literal_cache):
    assert check_cache("orders that are cancelled", literal_cache, threshold=0.5)["hit"] is False


def test_opposite_superlative_is_miss(literal_cache):
    assert check_cache("bottom 5 products by rating", literal_cache, threshold=0.5)["hit"] is False


def test_different_date_phrase_is_miss(literal_cache):
    assert check_cache("orders from last month", literal_cache, threshold=0.5)["hit"] is False


def test_same_literals_still_hit(literal_cache):
    result = check_cache("orders that are shipped", literal_cache)
    assert result["hit"] is True
    assert "Shipped" in result["sql"]


def test_extract_literals():
    from app.cache.semantic_cache import extract_literals

    assert extract_literals("Top 5 SHIPPED orders this month") == frozenset(
        {"5", "shipped", "this month", "dir:desc"})
    assert extract_literals("lowest rated products") == frozenset({"dir:asc"})
    assert extract_literals("customers in the USA") == frozenset({"usa"})
    assert extract_literals("show all customers") == frozenset()
    # whole words only: "cash" must not match inside "cashback", "uk" not inside "ukulele"
    assert extract_literals("cashback ukulele orders") == frozenset()
    # longest value wins: "customer support" is one literal, not also "support"-anything
    assert "customer support" in extract_literals("employees in customer support")


# --- Task 14: local -> cloud migration keeps learned points ----------------------------

def _load_migrate():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "migrate_qdrant.py"
    spec = importlib.util.spec_from_file_location("migrate_qdrant", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.migrate


def test_migrate_copies_learned_points():
    migrate = _load_migrate()
    coll = get_settings().qdrant_collection
    src, dst = get_qdrant_client(":memory:"), get_qdrant_client(":memory:")
    warm_cache(client=src)
    for q in ("learned question one", "learned question two", "learned question three"):
        assert add_to_cache(q, "SELECT 1 FROM orders;", client=src)
    total = src.count(coll).count

    assert migrate(src, dst, coll) == total
    assert migrate(src, dst, coll) == total  # idempotent: ids are preserved
    assert dst.count(coll).count == total
    assert check_cache("learned question two", client=dst)["hit"] is True
    src.close()
    dst.close()


def test_migrate_missing_source_collection_raises():
    import pytest as _pytest
    migrate = _load_migrate()
    src, dst = get_qdrant_client(":memory:"), get_qdrant_client(":memory:")
    with _pytest.raises(ValueError):
        migrate(src, dst, "does_not_exist")
