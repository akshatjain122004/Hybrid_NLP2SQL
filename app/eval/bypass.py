"""
Offline LLM-bypass evaluation (spec R6). Runs the probe set through cache -> router with a
fake LLM and reports how many answerable questions never needed the LLM.
No network: the LLM is RecordingLLM, the cache is whatever client the caller passes
(tests and scripts/eval_bypass.py use an in-memory cache store warmed from the seeds).
"""
import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional

from app.cache.semantic_cache import check_cache

PROBE_PATH = Path(__file__).resolve().parents[2] / "data" / "eval" / "probe_queries.json"

BYPASS_SOURCES = ("cache", "compiled")
UNANSWERABLE = ("write", "nonsense")
EXPECTED_SOURCES = {"write": ("unsupported",), "nonsense": ("rejected", "unsupported")}


class RecordingLLM:
    """Stand-in for the OpenAI client: counts calls, answers NOT_SUPPORTED, never networks."""

    def __init__(self, answer: str = "NOT_SUPPORTED"):
        self.calls = 0
        self.answer = answer
        fake = self

        class _Completions:
            @staticmethod
            def create(**kwargs):
                fake.calls += 1
                message = type("Message", (), {"content": fake.answer})()
                choice = type("Choice", (), {"message": message})()
                return type("Response", (), {"choices": [choice], "usage": None})()

        self.chat = type("Chat", (), {"completions": _Completions()})()


def load_probes(path: Path = PROBE_PATH) -> list:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _route(query: str, router, cache_client) -> dict:
    """Returns {"source", "sql"}. Any query that reached the fallback node counts as llm_fallback,
    whatever the fake LLM answered (NOT_SUPPORTED would otherwise look like 'unsupported')."""
    if cache_client is not None:
        hit = check_cache(query, client=cache_client)
        if hit["hit"]:
            return {"source": "cache", "sql": hit["sql"]}
    state = router.invoke({"raw_query": query})
    source = state["source"]
    reached_llm = "confidence" in state and source != "compiled"  # compile ran, gate sent it on
    if reached_llm:
        source = "llm_fallback"
    return {"source": source, "sql": state.get("sql")}


def _mentions_tables(sql: Optional[str], tables: list) -> bool:
    if not sql:
        return False
    return all(re.search(rf"\b{re.escape(t)}\b", sql, re.IGNORECASE) for t in tables)


def run_eval(queries: list, router, cache_client=None) -> dict:
    by_source, by_category, failures = Counter(), {}, []
    answerable = bypassed = tables_ok = 0

    for item in queries:
        q, category, expect = item["q"], item["category"], item.get("expect_tables", [])
        result = _route(q, router, cache_client)
        source, sql = result["source"], result["sql"]
        by_source[source] += 1
        cat = by_category.setdefault(category, {"total": 0, "bypassed": 0})
        cat["total"] += 1

        if category in UNANSWERABLE:
            if source not in EXPECTED_SOURCES[category]:
                failures.append({"q": q, "category": category, "source": source, "sql": sql,
                                 "reason": f"{category} query should be {'/'.join(EXPECTED_SOURCES[category])}"})
            continue

        answerable += 1
        if source not in BYPASS_SOURCES:
            failures.append({"q": q, "category": category, "source": source, "sql": sql,
                             "reason": "not bypassed"})
            continue
        bypassed += 1
        cat["bypassed"] += 1
        if _mentions_tables(sql, expect):
            tables_ok += 1
        else:
            failures.append({"q": q, "category": category, "source": source, "sql": sql,
                             "reason": f"SQL misses expected tables {expect}"})

    return {
        "total": len(queries),
        "by_source": dict(by_source),
        "by_category": by_category,
        "bypass_rate": round(bypassed / answerable, 4) if answerable else 0.0,
        "table_accuracy": round(tables_ok / bypassed, 4) if bypassed else 0.0,
        "failures": failures,
    }
