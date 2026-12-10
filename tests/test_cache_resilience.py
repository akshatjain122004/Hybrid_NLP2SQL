import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.cache.cache_warmer import warm_cache
from app.cache.semantic_cache import add_to_cache, check_cache
from app.cache.vector_store import MemoryStore, get_cache_store


class BrokenStore:
    """Stands in for an unreachable database: every call fails like a dropped connection."""

    def search(self, *args, **kwargs):
        raise ConnectionResetError("[Errno 104] Connection reset by peer")

    def upsert(self, *args, **kwargs):
        raise ConnectionResetError("[Errno 104] Connection reset by peer")


def test_check_cache_unreachable_is_miss():
    result = check_cache("show all customers", client=BrokenStore())
    assert result["hit"] is False
    assert result["sql"] is None
    assert "reset" in result["error"]


def test_check_cache_empty_store_is_miss():
    result = check_cache("show all customers", client=get_cache_store(":memory:"))
    assert result["hit"] is False


def test_add_to_cache_failure_returns_false():
    assert add_to_cache("show all customers", "SELECT * FROM customers;", client=BrokenStore()) is False


def test_add_to_cache_success_returns_true():
    client = get_cache_store(":memory:")
    warm_cache(client=client)
    assert add_to_cache("customers list please", "SELECT * FROM customers;", client=client) is True


def test_memory_store_scores_are_cosine():
    store = MemoryStore()
    store.upsert([{"id": "a", "vector": [1.0, 0.0], "nl": "a", "sql": "SELECT 1"},
                  {"id": "b", "vector": [0.0, 2.0], "nl": "b", "sql": "SELECT 2"}])
    hit = store.search([0.0, 5.0])
    assert hit["nl"] == "b" and abs(hit["score"] - 1.0) < 1e-9
    assert abs(store.search([1.0, 1.0])["score"] - 2 ** -0.5) < 1e-9


class FakeRouter:
    def invoke(self, state):
        return {"source": "compiled", "sql": "SELECT 1 AS one", "confidence": 0.9}


def test_service_answers_when_cache_down():
    from app.main import QueryService

    engine = create_engine("sqlite:///:memory:", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    service = QueryService(router=FakeRouter(), cache_store=BrokenStore(),
                           db_engine=engine, readonly_engine=engine)
    result = service.process("anything")
    assert result["execution"]["success"] is True
    assert result["source"] == "compiled"


def test_no_database_falls_back_to_memory(monkeypatch):
    from app.config import Settings
    import app.config as config

    monkeypatch.setattr(config, "get_settings", lambda: Settings())
    assert isinstance(get_cache_store(), MemoryStore)


# --- Task B2: the cache never matches questions whose literals differ ------------------


@pytest.fixture(scope="module")
def literal_cache():
    client = get_cache_store(":memory:")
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


# --- Qdrant -> pgvector migration keeps learned rows ------------------------------------

def _load_migrate():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "migrate_qdrant_to_pgvector.py"
    spec = importlib.util.spec_from_file_location("migrate_qdrant_to_pgvector", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.migrate


def _qdrant_source():
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    from app.cache.cache_warmer import seed_point_id
    from app.cache.embeddings import embed

    src = QdrantClient(location=":memory:")
    src.create_collection("nl_sql_cache", vectors_config=VectorParams(size=384, distance=Distance.COSINE))
    seed, learned = "show all customers", ["learned question one", "learned question two"]
    vectors = embed([seed, *learned])
    points = [PointStruct(id=seed_point_id(seed), vector=vectors[0],
                          payload={"nl": seed, "sql": "SELECT * FROM customers;"})]
    points += [PointStruct(id=str(uuid.uuid4()), vector=v, payload={"nl": q, "sql": "SELECT 1 FROM orders;"})
               for q, v in zip(learned, vectors[1:])]
    src.upsert("nl_sql_cache", points=points)
    return src


def test_migrate_copies_seeds_and_learned_rows():
    migrate = _load_migrate()
    src, dst = _qdrant_source(), MemoryStore()

    assert migrate(src, dst, "nl_sql_cache") == 3
    assert migrate(src, dst, "nl_sql_cache") == 3  # idempotent: ids are preserved
    assert dst.count() == 3
    assert check_cache("learned question two", client=dst)["hit"] is True
    sources = sorted(row["source"] for row in dst._rows.values())
    assert sources == ["learned", "learned", "seed"]
    src.close()


def test_migrate_missing_source_collection_raises():
    from qdrant_client import QdrantClient
    migrate = _load_migrate()
    with pytest.raises(ValueError):
        migrate(QdrantClient(location=":memory:"), MemoryStore(), "does_not_exist")


def test_unit_tests_get_a_memory_store_even_with_database_url(monkeypatch):
    """Regression: the llm_fallback API test cached 'q' -> 'SELECT 1 AS n' in the real cache."""
    from app.config import Settings
    import app.config as config

    monkeypatch.setattr(config, "get_settings", lambda: Settings(database_url="postgresql://u:p@example.invalid/db"))
    assert isinstance(get_cache_store(), MemoryStore)
