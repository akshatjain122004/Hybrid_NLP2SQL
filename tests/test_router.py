import pytest

from app.pipeline.write_intent import is_write_request
from app.router.langgraph_router import UNSUPPORTED_MESSAGE


# --- Task 7: write requests are rejected, not rewritten to SELECT --------------------

@pytest.mark.parametrize("query", [
    "delete all customers",
    "can you please delete customers",
    "update the price of products",
    "drop table orders",
    "remove product 5",
    "insert a new customer named Bob",
])
def test_write_requests_are_unsupported(offline_router, query):
    result = offline_router.invoke({"raw_query": query})
    assert result["source"] == "unsupported"
    assert result["sql"] is None
    assert result["error"] == UNSUPPORTED_MESSAGE


@pytest.mark.parametrize("query", ["show deleted orders", "orders created this year"])
def test_read_questions_mentioning_write_words_are_answered(offline_router, query):
    assert offline_router.invoke({"raw_query": query})["source"] != "unsupported"


def test_is_write_request_needs_leading_verb():
    assert is_write_request("removed items list") is False
    assert is_write_request("list products to update") is False
    assert is_write_request("please delete all orders") is True
    assert is_write_request("Delete all orders") is True


# --- Task 10: top_n ordering, template confidence credit, LLM SQL cleanup -------------

import json

from app.db.schema_graph import SCHEMA_PATH
from app.llm.fallback_handler import _clean_llm_sql
from app.pipeline.template_engine import compile_via_template
from app.router.confidence_scorer import score_confidence
from app.router.langgraph_router import pick_order_column

SCHEMA = json.load(open(SCHEMA_PATH))


def test_top_n_orders_by_requested_column(offline_router):
    result = offline_router.invoke({"raw_query": "top 5 products by price"})
    sql = result["sql"]
    assert "ORDER BY products.price DESC" in sql
    assert "LIMIT 5" in sql
    assert "products.product_name" in sql
    assert result["source"] == "compiled"


def test_pick_order_column_prefers_numeric_non_id():
    assert pick_order_column({"products": ["product_id", "price"]}, SCHEMA) == "products.price"
    assert pick_order_column({"products": ["product_name"]}, SCHEMA) is None
    assert pick_order_column({"products": []}, SCHEMA) is None


def test_template_top_n_uses_default_select_plus_order_column():
    sql = compile_via_template("top_n", {"order_by": "products.stock", "limit": 3, "order_dir": "ASC"},
                               {"products": ["stock"]})
    assert sql.startswith("SELECT products.product_name, products.price, products.rating, products.stock FROM products")
    assert "ORDER BY products.stock ASC LIMIT 3" in sql


def test_template_used_gets_full_ir_credit():
    score, signals = score_confidence(0.9, {"customers": {"score": 100}}, {}, "lookup", None, template_used=True)
    assert signals["ir"] == 1.0
    assert score == 0.965


def test_router_marks_template_sql_as_complete(offline_router):
    result = offline_router.invoke({"raw_query": "show all customers"})
    assert result["signals"]["ir"] == 1.0


def test_clean_llm_sql_strips_fence():
    assert _clean_llm_sql("```sql\nSELECT * FROM customers;\n```") == "SELECT * FROM customers;"
    assert _clean_llm_sql("```\nSELECT 1;\n```") == "SELECT 1;"


def test_clean_llm_sql_drops_trailing_prose():
    assert _clean_llm_sql("SELECT * FROM customers; This returns all customers.") == "SELECT * FROM customers;"


def test_clean_llm_sql_keeps_not_supported():
    assert _clean_llm_sql("NOT_SUPPORTED") == "NOT_SUPPORTED"
