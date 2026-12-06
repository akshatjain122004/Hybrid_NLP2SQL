"""Task 9: one case-insensitive filter rule everywhere; categorical values match the data."""
import json

from app.llm.prompt_builder import build_prompt
from app.pipeline.categorical_values import load_categorical_values
from app.pipeline.sql_compiler import render_condition
from app.pipeline.template_engine import compile_via_template
from app.router.langgraph_router import _find_categorical_column
from app.db.schema_graph import SCHEMA_PATH


def test_render_condition_string_equality_is_case_insensitive():
    assert render_condition("orders.status", "=", "shipped") == "LOWER(orders.status) = LOWER('shipped')"
    assert render_condition("orders.status", "!=", "shipped") == "LOWER(orders.status) != LOWER('shipped')"


def test_render_condition_non_strings_unchanged():
    assert render_condition("products.price", ">", 10) == "products.price > 10"
    assert render_condition("orders.order_date", "BETWEEN", ("2026-01-01", "2026-01-31")) == \
        "orders.order_date BETWEEN '2026-01-01' AND '2026-01-31'"
    assert render_condition("orders.order_id", "IN", [1, 2]) == "orders.order_id IN (1, 2)"


def test_render_condition_escapes_quotes():
    assert render_condition("customers.city", "=", "O'Fallon") == "LOWER(customers.city) = LOWER('O''Fallon')"


def test_template_filter_is_case_insensitive():
    sql = compile_via_template("filter", {"where": [{"column": "orders.status", "operator": "=", "value": "shipped"}]},
                               {"orders": []})
    assert "LOWER(orders.status) = LOWER('shipped')" in sql


def test_categorical_values_match_data():
    values = load_categorical_values()
    assert values["employees.department"] == ["Finance", "Sales", "Customer Support", "Logistics", "Marketing", "IT Support"]
    assert values["orders.status"] == ["Delivered", "Shipped", "Processing", "Cancelled", "Pending"]
    assert values["customers.country"] == ["USA"]
    assert "Bank Transfer" in values["payments.payment_method"]


def test_country_value_known_for_any_country_column():
    schema = json.load(open(SCHEMA_PATH))
    # India only appears in suppliers.country, but "customers in india" must still filter customers.country
    assert _find_categorical_column("India", {"customers": []}, schema) == ("customers.country", "India")
    assert _find_categorical_column("Atlantis", {"customers": []}, schema) is None


def test_prompt_lists_known_values_and_case_rule():
    prompt = build_prompt("show employees in sales department", {}, "filter", {})
    assert "Customer Support" in prompt
    assert "LOWER(column) = LOWER('value')" in prompt


def test_router_list_customers_in_india_case_insensitive(offline_router):
    sql = offline_router.invoke({"raw_query": "list customers in india"})["sql"]
    assert "LOWER(customers.country) = LOWER('india')" in sql


def test_llm_answer_with_rows_is_cached():
    from app.main import should_cache_llm_answer
    assert should_cache_llm_answer({"success": True, "row_count": 14}) is True


def test_llm_answer_with_zero_rows_is_not_cached():
    # a 0-row LLM answer is often a wrong filter (department = 'sales' vs 'Sales');
    # caching it would serve the wrong SQL forever without ever asking the LLM again
    from app.main import should_cache_llm_answer
    assert should_cache_llm_answer({"success": True, "row_count": 0}) is False
    assert should_cache_llm_answer({"success": False, "row_count": 0}) is False
