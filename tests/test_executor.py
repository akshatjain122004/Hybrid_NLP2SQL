import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from app.db.executor import execute_query
from app.db.result_formatter import format_result


@pytest.fixture
def engine():
    eng = create_engine("sqlite:///:memory:", poolclass=StaticPool,
                        connect_args={"check_same_thread": False})
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE customers (customer_id INTEGER, city TEXT)"))
        conn.execute(text("INSERT INTO customers VALUES (1, 'Mumbai'), (2, 'Delhi')"))
    return eng


def test_executor_truncates(engine):
    result = execute_query("SELECT * FROM customers", engine=engine, max_rows=1)
    assert result["success"] is True
    assert result["row_count"] == 1
    assert result["truncated"] is True


def test_executor_not_truncated(engine):
    result = execute_query("SELECT * FROM customers", engine=engine, max_rows=5)
    assert result["row_count"] == 2
    assert result["truncated"] is False


def test_executor_exact_limit_not_truncated(engine):
    result = execute_query("SELECT * FROM customers", engine=engine, max_rows=2)
    assert result["row_count"] == 2
    assert result["truncated"] is False


def test_executor_error_has_truncated_false(engine):
    result = execute_query("SELECT * FROM missing_table", engine=engine)
    assert result["success"] is False
    assert result["truncated"] is False


def test_max_rows_defaults_to_settings(engine, monkeypatch):
    from app.config import Settings
    import app.db.executor as executor

    monkeypatch.setattr(executor, "get_settings", lambda: Settings(max_result_rows=1))
    assert execute_query("SELECT * FROM customers", engine=engine)["truncated"] is True


def test_format_result_passes_truncated(engine):
    execution = execute_query("SELECT * FROM customers", engine=engine, max_rows=1)
    assert format_result(execution, source="compiled")["truncated"] is True


def test_readonly_engine_falls_back_with_warning(monkeypatch, caplog):
    from app.config import Settings
    import app.db.executor as executor

    monkeypatch.setattr(executor, "_readonly_engine", None)
    monkeypatch.setattr(executor, "get_settings",
                        lambda: Settings(database_url="sqlite:///:memory:"))
    with caplog.at_level("WARNING"):
        eng = executor.get_readonly_engine()
    assert str(eng.url) == "sqlite:///:memory:"
    assert "READONLY_DATABASE_URL not set" in caplog.text
