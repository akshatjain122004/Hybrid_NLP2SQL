import json

import pytest

from app.eval.bypass import PROBE_PATH, RecordingLLM, run_eval


@pytest.fixture(scope="module")
def eval_router():
    from app.router.langgraph_router import build_router
    llm = RecordingLLM()
    return build_router(llm_client=llm), llm


@pytest.fixture(scope="module")
def seeded_cache():
    from app.cache.cache_warmer import warm_cache
    from app.cache.vector_store import get_cache_store
    client = get_cache_store(":memory:")
    warm_cache(client=client)
    yield client
    client.close()


def test_run_eval_counts(eval_router, seeded_cache):
    router, _ = eval_router
    queries = [
        {"q": "show all customers", "expect_tables": ["customers"], "category": "lookup"},
        {"q": "delete all customers", "expect_tables": [], "category": "write"},
        {"q": "asdkj qwe", "expect_tables": [], "category": "nonsense"},
    ]
    report = run_eval(queries, router, seeded_cache)
    assert report["total"] == 3
    assert sum(report["by_source"].values()) == 3
    assert report["by_source"]["unsupported"] == 1
    assert 0.0 <= report["bypass_rate"] <= 1.0
    assert 0.0 <= report["table_accuracy"] <= 1.0


def test_eval_never_calls_network(monkeypatch, seeded_cache):
    from app.config import get_settings
    from app.router.langgraph_router import build_router

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()
    try:
        llm = RecordingLLM()
        router = build_router(llm_client=llm)
        # still goes to the LLM after B4 (no month grouping); must reach RecordingLLM, never OpenAI
        report = run_eval([{"q": "revenue per month", "expect_tables": ["orders"],
                            "category": "group_by"}], router, None)
        assert isinstance(llm.calls, int)
        assert sum(report["by_source"].values()) == 1
        assert "llm_unavailable" not in report["by_source"]
    finally:
        get_settings.cache_clear()


class _StubRouter:
    def __init__(self, state):
        self.state = state

    def invoke(self, _):
        return dict(self.state)


def test_llm_not_supported_answer_counts_as_llm_fallback():
    """RecordingLLM answers NOT_SUPPORTED -> router says 'unsupported'; it still cost an LLM call."""
    after_fallback = {"source": "unsupported", "sql": None, "confidence": 0.4}
    report = run_eval([{"q": "x", "expect_tables": ["orders"], "category": "count"}],
                      _StubRouter(after_fallback), None)
    assert report["by_source"] == {"llm_fallback": 1}
    assert report["bypass_rate"] == 0.0


def test_write_rejection_is_not_counted_as_llm():
    write_state = {"source": "unsupported", "sql": None}  # write guard runs before compile
    report = run_eval([{"q": "x", "expect_tables": [], "category": "write"}], _StubRouter(write_state), None)
    assert report["by_source"] == {"unsupported": 1}
    assert report["failures"] == []


def test_wrong_tables_lower_table_accuracy():
    compiled = {"source": "compiled", "sql": "SELECT * FROM products", "confidence": 0.9}
    report = run_eval([{"q": "x", "expect_tables": ["orders"], "category": "lookup"}], _StubRouter(compiled), None)
    assert report["bypass_rate"] == 1.0
    assert report["table_accuracy"] == 0.0


def test_probe_set_shape():
    probes = json.loads(PROBE_PATH.read_text(encoding="utf-8"))
    assert len(probes) >= 40
    categories = {"lookup", "count", "sum_avg", "top_n", "group_by", "filter_status",
                  "filter_other", "date", "write", "nonsense"}
    for c in categories:
        assert sum(p["category"] == c for p in probes) >= 4, c
    assert {p["category"] for p in probes} <= categories


def test_bypass_target(eval_router, seeded_cache):
    """Spec R6: >= 80% of answerable probe questions skip the LLM, >= 90% use the right tables."""
    from app.eval.bypass import load_probes
    router, _ = eval_router
    report = run_eval(load_probes(), router, seeded_cache)
    assert report["bypass_rate"] >= 0.80, report["failures"]
    assert report["table_accuracy"] >= 0.90, report["failures"]
    wrong_kind = [f for f in report["failures"] if f["category"] in ("write", "nonsense")]
    assert not wrong_kind, wrong_kind
