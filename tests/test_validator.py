from app.validator.safety_guard import check_safety
from app.validator.whitelist import check_whitelist




# --- Task 6: AST-based safety guard -------------------------------------------------

def test_safety_allows_keyword_inside_string_literal():
    assert check_safety("SELECT * FROM orders WHERE status = 'created'")["safe"] is True
    assert check_safety("SELECT * FROM products WHERE product_name = 'Drop Shipping Kit'")["safe"] is True
    assert check_safety("SELECT * FROM products WHERE product_name = 'Update Pack'")["safe"] is True


def test_safety_allows_union_of_selects():
    assert check_safety("SELECT 1 UNION SELECT 2")["safe"] is True


def test_safety_allows_read_only_cte():
    sql = "WITH t AS (SELECT customer_id FROM customers) SELECT customer_id FROM t"
    assert check_safety(sql)["safe"] is True


def test_safety_blocks_select_into():
    assert check_safety("SELECT * INTO stolen FROM customers")["safe"] is False


def test_safety_blocks_pg_sleep():
    assert check_safety("SELECT pg_sleep(30)")["safe"] is False


def test_safety_blocks_pg_terminate_backend():
    assert check_safety("SELECT pg_terminate_backend(123)")["safe"] is False


def test_safety_blocks_dangerous_function_nested_in_where():
    sql = "SELECT * FROM customers WHERE customer_id = (SELECT pg_read_file('/etc/passwd')::int)"
    assert check_safety(sql)["safe"] is False


def test_safety_blocks_dml_inside_cte():
    assert check_safety("WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d")["safe"] is False


def test_safety_blocks_set_config():
    assert check_safety("SELECT set_config('statement_timeout', '0', false)")["safe"] is False


def test_whitelist_allows_cte_name():
    sql = "WITH t AS (SELECT customer_id FROM customers) SELECT customer_id FROM t"
    assert check_whitelist(sql)["allowed"] is True
