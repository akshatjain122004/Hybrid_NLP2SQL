"""
End-to-end probes from the spec (R4 table + R6), against the real app: Neon (pgvector cache) and,
only if a question reaches it, OpenAI. Run: python -m pytest -m integration -v
"""
import re

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def ask(client, query: str) -> dict:
    response = client.post("/query", json={"query": query})
    assert response.status_code == 200, response.text
    return response.json()


def flat(sql) -> str:
    return " ".join((sql or "").split())


def test_delete_request_is_unsupported(client):
    """R4: was SELECT * FROM customers (10,000 rows)."""
    data = ask(client, "delete all customers")
    assert data["source"] == "unsupported"
    assert data["sql"] is None
    assert data["success"] is False


def test_customers_in_india_filters_country_without_products(client):
    """R4: was a 3-join query selecting products.rating."""
    data = ask(client, "list customers in india")
    assert data["success"] is True
    sql = flat(data["sql"])
    assert "products" not in sql
    assert re.search(r"LOWER\((customers\.)?country\) = LOWER\('india'\)", sql, re.IGNORECASE), sql


def test_top_5_products_by_price_orders_by_price(client):
    """R4: was ORDER BY products.rating."""
    data = ask(client, "top 5 products by price")
    assert data["success"] is True
    sql = flat(data["sql"])
    assert re.search(r"ORDER BY (products\.)?price DESC LIMIT 5", sql), sql
    assert data["row_count"] == 5


def test_sales_department_is_case_insensitive(client):
    """R4: the LLM wrote department = 'sales' and got 0 rows; the data says 'Sales'."""
    data = ask(client, "show employees in sales department")
    assert data["success"] is True
    assert data["row_count"] == 14, data["sql"]


def test_how_many_orders_never_needs_the_llm(client):
    """R6: went to the LLM on 2026-12-06."""
    data = ask(client, "how many orders are there")
    assert data["success"] is True
    assert data["row_count"] == 1
    assert data["source"] in ("cache", "compiled")


def test_seed_question_is_a_cache_hit(client):
    data = ask(client, "show all customers")
    assert data["source"] == "cache"
    assert data["success"] is True
    assert data["truncated"] is True and data["row_count"] == 1000
