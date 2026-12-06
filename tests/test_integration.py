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
