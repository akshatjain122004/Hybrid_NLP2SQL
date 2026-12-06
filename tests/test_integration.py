"""Tests that hit real services (Neon, Qdrant, OpenAI). Run: python -m pytest -m integration"""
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
def test_readonly_engine_rejects_writes():
    from app.db.executor import execute_query, get_readonly_engine
    result = execute_query("CREATE TABLE x_probe(a int)", engine=get_readonly_engine())
    assert result["success"] is False
    assert "read-only" in result["error"]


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
