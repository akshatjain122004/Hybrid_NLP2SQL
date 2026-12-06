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


# --- Task B4: aggregates, lower-case values, superlatives, grounded columns -----------

def _run(router, query):
    state = router.invoke({"raw_query": query})
    return state, " ".join((state.get("sql") or "").split())


@pytest.mark.parametrize("query, table", [
    ("how many orders are there", "orders"),
    ("how many customers do we have", "customers"),
    ("count the products", "products"),
    ("number of employees", "employees"),
    ("how many suppliers are there", "suppliers"),
])
def test_count_questions_compile_to_count_star(offline_router, query, table):
    state, sql = _run(offline_router, query)
    assert state["source"] == "compiled", state.get("confidence")
    assert "COUNT(*)" in sql
    assert f"FROM {table}" in sql
    assert "JOIN" not in sql


@pytest.mark.parametrize("query, expected", [
    ("average order amount", "AVG(orders.total_amount)"),
    ("total amount of all orders", "SUM(orders.total_amount)"),
    ("average product price", "AVG(products.price)"),
    ("sum of all payment amounts", "SUM(payments.amount)"),
    ("maximum product price", "MAX(products.price)"),
])
def test_aggregate_functions(offline_router, query, expected):
    state, sql = _run(offline_router, query)
    assert state["source"] == "compiled", state.get("confidence")
    assert expected in sql
    assert "JOIN" not in sql


@pytest.mark.parametrize("query, condition", [
    ("shipped orders", "LOWER(orders.status) = LOWER('shipped')"),
    ("show orders that were cancelled", "LOWER(orders.status) = LOWER('cancelled')"),
    ("list pending orders", "LOWER(orders.status) = LOWER('pending')"),
    ("payments that failed", "LOWER(payments.payment_status) = LOWER('failed')"),
    ("payments made by credit card", "LOWER(payments.payment_method) = LOWER('credit card')"),
    ("show employees in sales department", "LOWER(employees.department) = LOWER('sales')"),
])
def test_lower_case_categorical_values(offline_router, query, condition):
    state, sql = _run(offline_router, query)
    assert state["source"] == "compiled", state.get("confidence")
    assert condition in sql
    assert "JOIN" not in sql  # "sales" must not drag in the orders table


def test_total_sales_by_category_is_not_a_department_filter(offline_router):
    state, sql = _run(offline_router, "total sales by category")
    assert state["source"] == "compiled"
    assert "department" not in sql
    assert "GROUP BY categories.category_name" in sql
    assert "SUM(order_items.quantity * order_items.unit_price)" in sql  # line revenue, not order totals


@pytest.mark.parametrize("query, order", [
    ("top 3 cheapest products", "ORDER BY products.price ASC LIMIT 3"),
    ("10 most expensive products", "ORDER BY products.price DESC LIMIT 10"),
    ("top 5 best rated products", "ORDER BY products.rating DESC LIMIT 5"),
    ("5 worst rated products", "ORDER BY products.rating ASC LIMIT 5"),
    ("5 biggest orders by amount", "ORDER BY orders.total_amount DESC LIMIT 5"),
])
def test_superlatives_pick_column_and_direction(offline_router, query, order):
    state, sql = _run(offline_router, query)
    assert state["source"] == "compiled"
    assert order in sql


def test_numeric_comparison_is_a_filter_not_a_limit(offline_router):
    """Found in B4: compiled to ORDER BY price DESC LIMIT 500 at confidence 0.96."""
    state, sql = _run(offline_router, "products priced above 500")
    assert state["source"] == "compiled"
    assert "products.price > 500" in sql
    assert "LIMIT" not in sql


@pytest.mark.parametrize("query, group_col, agg", [
    ("count of orders by status", "orders.status", "COUNT(*)"),
    ("number of employees in each department", "employees.department", "COUNT(*)"),
    ("number of suppliers per country", "suppliers.country", "COUNT(*)"),
    ("average product price per category", "categories.category_name", "AVG(products.price)"),
])
def test_group_by_questions(offline_router, query, group_col, agg):
    state, sql = _run(offline_router, query)
    assert state["source"] == "compiled", state.get("confidence")
    assert f"GROUP BY {group_col}" in sql
    assert agg in sql
    assert "customers" not in sql  # "country" used to link customers.country


@pytest.mark.parametrize("query, table", [
    ("orders placed last month", "orders.order_date"),
    ("payments received this month", "payments.payment_date"),
    ("customers who signed up this year", "customers.created_at"),
])
def test_date_questions_are_filters(offline_router, query, table):
    state, sql = _run(offline_router, query)
    assert state["source"] == "compiled", state.get("confidence")
    assert f"{table} BETWEEN" in sql


def test_name_column_links_only_mentioned_table(offline_router):
    state, sql = _run(offline_router, "list every employee name and department")
    assert state["source"] == "compiled"
    assert "products" not in sql and "suppliers" not in sql and "categories" not in sql


# Found on unseen questions after the first B4 pass: compiled confidently, but wrong.

@pytest.mark.parametrize("query, must, must_not", [
    ("average payment amount by payment method",
     ["GROUP BY payments.payment_method", "AVG(payments.amount)"], ["payment_id"]),
    ("total stock of all products", ["SUM(products.stock)"], ["orders"]),
    ("what is the total quantity sold", ["SUM(order_items.quantity)"], ["total_amount"]),
    ("orders with total amount above 900", ["orders.total_amount > 900"], ["SUM("]),
    ("cheapest 3 products in category 5",
     ["LOWER(categories.category_name) = LOWER('category 5')", "ORDER BY products.price ASC", "LIMIT 3"], []),
    ("most recent 5 orders", ["ORDER BY orders.order_date DESC", "LIMIT 5"], ["total_amount DESC"]),
    ("top 10 customers by total spending",
     ["SUM(orders.total_amount)", "GROUP BY customers.customer_id", "DESC LIMIT 10"], []),
    ("top selling products", ["SUM(order_items.quantity)", "GROUP BY products.product_name"], ["rating"]),
])
def test_unseen_questions_compile_correctly(offline_router, query, must, must_not):
    state, sql = _run(offline_router, query)
    assert state["source"] == "compiled", state.get("confidence")
    for part in must:
        assert part in sql, sql
    for part in must_not:
        assert part not in sql, sql


@pytest.mark.parametrize("query, must, must_not", [
    ("total payments by status", ["GROUP BY payments.payment_status", "SUM(payments.amount)"], ["orders"]),
    ("top 3 categories by number of products",
     ["GROUP BY categories.category_name", "COUNT(*)", "DESC LIMIT 3"], []),
    ("top 5 suppliers by products", ["GROUP BY suppliers.supplier_name", "COUNT(*)", "DESC LIMIT 5"], []),
    ("show customers", ["SELECT * FROM customers"], []),
])
def test_second_holdout_questions(offline_router, query, must, must_not):
    state, sql = _run(offline_router, query)
    assert state["source"] == "compiled", state.get("confidence")
    for part in must:
        assert part in sql, sql
    for part in must_not:
        assert part not in sql, sql


# Found while writing the project report (2026-12-07): the compiler answered confidently but
# dropped the city filter, so the LLM never got a chance to fix it.
@pytest.mark.parametrize("query, condition", [
    ("How many customers are from Chicago?", "LOWER(customers.city) = LOWER('chicago')"),
    ("list customers in new york", "LOWER(customers.city) = LOWER('new york')"),
    ("customers from San Diego", "LOWER(customers.city) = LOWER('san diego')"),
])
def test_city_filter_is_kept(offline_router, query, condition):
    state, sql = _run(offline_router, query)
    assert state["source"] == "compiled", state.get("confidence")
    assert condition in sql


# Same session: "per employee department" grouped by employee_name, the name column of the
# table word, instead of the department column that follows it.
@pytest.mark.parametrize("query", [
    "Average order amount per employee department",
    "average order amount by employee department",
])
def test_group_by_column_named_after_table_word(offline_router, query):
    state, sql = _run(offline_router, query)
    assert state["source"] == "compiled", state.get("confidence")
    assert "GROUP BY employees.department" in sql
    assert "AVG(orders.total_amount)" in sql
    assert "employee_name" not in sql
