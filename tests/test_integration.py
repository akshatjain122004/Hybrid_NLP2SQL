"""Tests that hit real services (Neon (incl. the pgvector cache), OpenAI). Run: python -m pytest -m integration"""
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.mark.integration
def test_api_query_endpoint():
    with TestClient(app) as client:
        response = client.post("/query", json={"query": "show all customers"})
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "customers" in data["sql"]


@pytest.mark.integration
def test_api_metrics_endpoint():
    with TestClient(app) as client:
        client.post("/query", json={"query": "show all customers"})
        response = client.get("/metrics")
        assert response.status_code == 200
        assert response.json()["total_queries"] >= 1


@pytest.mark.integration
def test_read_only_transaction_blocks_writing_select():
    """Layer: SET TRANSACTION READ ONLY in execute_query. lo_create() checks for a read-only
    transaction before anything else, so this isolates that layer (a plain CREATE TABLE no
    longer reaches it: the server-side cursor only accepts queries). Rolled back either way."""
    from app.db.executor import execute_query, get_readonly_engine
    result = execute_query("SELECT pg_catalog.lo_create(0)", engine=get_readonly_engine())
    assert result["success"] is False
    assert "read-only transaction" in result["error"]


@pytest.mark.integration
def test_readonly_role_sessions_default_to_read_only():
    """Layer: ALTER ROLE nl2sql_readonly SET default_transaction_read_only = on. A plain
    connection (no SET TRANSACTION READ ONLY from execute_query) is still read-only."""
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError
    from app.db.executor import get_readonly_engine
    with get_readonly_engine().connect() as conn:
        try:
            with pytest.raises(DBAPIError, match="read-only transaction"):
                conn.execute(text("CREATE TABLE x_probe(a int)"))
        finally:
            conn.rollback()


@pytest.mark.integration
def test_readonly_role_has_no_create_privilege():
    """Layer: privileges. Even with the session switched to READ WRITE, the role may not
    create tables (Postgres < 15 granted CREATE on schema public to everyone). Rolled back."""
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError
    from app.db.executor import get_readonly_engine
    with get_readonly_engine().connect() as conn:
        try:
            conn.execute(text("SET TRANSACTION READ WRITE"))
            with pytest.raises(DBAPIError, match="permission denied"):
                conn.execute(text("CREATE TABLE x_probe(a int)"))
        finally:
            conn.rollback()


@pytest.mark.integration
def test_readonly_engine_cannot_read_logs():
    from app.db.executor import execute_query, get_readonly_engine
    result = execute_query("SELECT * FROM query_logs", engine=get_readonly_engine())
    assert result["success"] is False
    assert "permission denied" in result["error"]


@pytest.mark.integration
def test_readonly_engine_caps_rows():
    from app.db.executor import execute_query, get_readonly_engine
    result = execute_query("SELECT * FROM customers", engine=get_readonly_engine(), max_rows=1000)
    assert result["success"] is True
    assert result["row_count"] == 1000 and result["truncated"] is True


@pytest.mark.integration
def test_llm_department_filter_matches_mixed_case_data():
    with TestClient(app) as client:
        data = client.post("/query", json={"query": "show employees in sales department"}).json()
        assert data["success"] is True, data
        assert data["row_count"] == 14, data["sql"]


@pytest.mark.integration
def test_pgvector_store_round_trip_on_neon():
    """The real SQL path: extension, table, upsert, cosine search, literal guard, read-only role locked out."""
    from sqlalchemy import text
    from app.cache.semantic_cache import add_to_cache, check_cache
    from app.cache.vector_store import PgVectorStore
    from app.db.executor import get_engine, get_readonly_engine

    store = PgVectorStore(get_engine(), table="semantic_cache_itest")
    try:
        assert add_to_cache("orders that are shipped", "SELECT 1", client=store)
        assert add_to_cache("orders that are shipped", "SELECT 1", client=store)  # new uuid -> 2 rows
        assert store.count() == 2
        hit = check_cache("orders that are shipped", client=store)
        assert hit["hit"] is True and hit["score"] > 0.999
        assert check_cache("orders that are cancelled", client=store, threshold=0.5)["hit"] is False
        with pytest.raises(Exception):
            with get_readonly_engine().connect() as conn:
                conn.execute(text("SELECT * FROM semantic_cache_itest"))
    finally:
        with get_engine().begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS semantic_cache_itest"))
