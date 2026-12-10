import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.pool import StaticPool

from app.cache.vector_store import MemoryStore
from app.config import Settings
from app.feedback.miss_tracker import ensure_review_table
from app.feedback.query_logger import ensure_log_table
from app.main import create_app

OK_EXECUTION = {"success": True, "columns": ["n"], "rows": [{"n": 1}], "row_count": 1,
                "truncated": False, "execution_time_ms": 1.0, "error": None}


def sqlite_engine():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    ensure_log_table(engine)
    ensure_review_table(engine)
    return engine


class BrokenEngine:
    """Neon down / cold: every connection attempt fails."""

    def connect(self):
        raise ConnectionError("db down")

    def begin(self):
        raise ConnectionError("db down")


class FakeService:
    def __init__(self, result, db_engine=None):
        self.result = result
        self.db_engine = db_engine or sqlite_engine()
        self.cache_store = MemoryStore()

    def process(self, raw_query):
        return self.result


def compiled_result(source="compiled"):
    return {"early_exit": False, "validation_failed": False, "sql": "SELECT 1 AS n", "source": source,
            "confidence": 0.9, "execution": dict(OK_EXECUTION), "intent_for_review": "lookup", "tokens": None}


@pytest.fixture
def client_with():
    clients = []

    def make(result, db_engine=None, settings=None):
        client = TestClient(create_app(settings or Settings()))
        client.__enter__()
        client.app.state.query_service = FakeService(result, db_engine)
        clients.append(client)
        return client

    yield make
    for c in clients:
        c.__exit__(None, None, None)


def test_query_success_shape(client_with):
    data = client_with(compiled_result()).post("/query", json={"query": "show all customers"}).json()
    assert data["success"] is True
    assert data["truncated"] is False
    assert data["rows"] == [{"n": 1}]
    assert data["source"] == "compiled"


def test_unsupported_is_200_not_500(client_with):
    result = {"early_exit": True, "state": {"source": "unsupported", "error": "x"}}
    response = client_with(result).post("/query", json={"query": "delete all customers"})
    assert response.status_code == 200
    assert response.json()["source"] == "unsupported"
    assert response.json()["success"] is False


def test_query_survives_log_failure(client_with):
    response = client_with(compiled_result(), db_engine=BrokenEngine()).post("/query", json={"query": "q"})
    assert response.status_code == 200
    assert response.json()["success"] is True


def test_llm_answer_survives_review_queue_failure(client_with):
    response = client_with(compiled_result("llm_fallback"), db_engine=BrokenEngine()).post(
        "/query", json={"query": "q"})
    assert response.status_code == 200
    assert response.json()["source"] == "llm_fallback"


def test_cors_preflight(client_with):
    client = client_with(compiled_result(), settings=Settings(cors_origins=("https://ui.test",)))
    response = client.options("/query", headers={"Origin": "https://ui.test",
                                                 "Access-Control-Request-Method": "POST"})
    assert response.headers["access-control-allow-origin"] == "https://ui.test"


def test_no_cors_by_default(client_with):
    response = client_with(compiled_result()).options(
        "/query", headers={"Origin": "https://evil.test", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in response.headers


def test_root_serves_frontend(client_with):
    response = client_with(compiled_result()).get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "'/query'" in response.text  # same-origin API by default


def test_health_does_not_init(client_with):
    assert client_with(compiled_result()).get("/health").json() == {"status": "ok"}


def test_ready_reports_db_failure_as_503(monkeypatch, client_with):
    import app.main as main

    class OkStore:
        def ping(self):
            return None

    monkeypatch.setattr(main, "get_engine", lambda: BrokenEngine())
    monkeypatch.setattr(main, "get_cache_store", lambda: OkStore())
    response = client_with(compiled_result()).get("/ready")
    assert response.status_code == 503
    assert response.json()["db"].startswith("error")
    assert response.json()["cache"] == "ok"


def test_ready_ok_when_cache_down(monkeypatch, client_with):
    import app.main as main

    class BrokenStore:
        def ping(self):
            raise ConnectionError("cache down")

    monkeypatch.setattr(main, "get_engine", lambda: sqlite_engine())
    client = client_with(compiled_result())
    client.app.state.query_service.cache_store = BrokenStore()
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["db"] == "ok"
    assert response.json()["cache"].startswith("error")


def test_executor_streams_instead_of_buffering_everything():
    """B3 finding: fetchmany(max_rows+1) on a client-side cursor still downloaded every row."""
    from app.db.executor import execute_query

    engine = sqlite_engine()
    seen = []

    @event.listens_for(engine, "before_cursor_execute")
    def record(conn, cursor, statement, parameters, context, executemany):
        if "SELECT" in statement:
            seen.append(context.execution_options.get("stream_results"))

    result = execute_query("SELECT 1 AS n", engine=engine, max_rows=5)
    assert result["success"] is True
    assert seen == [True]


def test_frontend_survives_free_tier_cold_start(client_with):
    """Production 2026-12-07: a request after 15 min idle took 48 s (Render wakes the instance,
    then the models load); the UI aborted at 30 s with 'Check your API URL'."""
    import re
    html = client_with(compiled_result()).get("/").text
    default_timeout = int(re.search(r'REQUEST_TIMEOUT_S = (\d+)', html).group(1))
    assert default_timeout >= 120
    assert "Check your API URL" not in html
    assert "waking up" in html.lower()
