# QA Debug Report and Remediation Plan

## Project
Hybrid NL2SQL

## Scope
This report summarizes the verified bugs, runtime failures, and hallucination risks found during a QA-style review of the project.

## Verification Evidence

### 1) Test-suite verification
Command run:

```powershell
& '.\venv\Scripts\python.exe' -m pytest -q tests
```

Observed result:
- 46 tests passed
- 1 test failed
- 1 warning

Failed test:
- `tests/test_pipeline.py::test_sql_compiler`

Failure detail:
- Expected SQL fragment:
  `WHERE orders.status = 'shipped'`
- Actual SQL fragment:
  `WHERE LOWER(orders.status) = LOWER('shipped')`

### 2) Repo-wide collection verification
Command run:

```powershell
& '.\venv\Scripts\python.exe' -m pytest -q
```

Observed result:
- `test_join_resolver.py` fails during collection because it calls `test_joins(test_cases)` even though `test_joins()` is defined with no arguments.
- `tests/test_schema_layer.py` collides with the root-level `test_schema_layer.py`, causing a pytest import-mismatch error.

### 3) Runtime probe verification
Direct router execution and API checks showed additional real runtime issues:

- Low-confidence / fallback execution can crash with:
  `openai.OpenAIError: Missing credentials. Please pass an api_key ...`
- A natural-language probe like `list customers in india` produced a semantically wrong schema link path and generated SQL that selected `products.rating` instead of answering the customer's request correctly.

---

## Findings

### Finding 1 — Broken test collection and test hygiene
Files involved:
- `test_join_resolver.py`
- `test_schema_layer.py`
- `tests/test_schema_layer.py`

Problem:
- The repo contains duplicate or misnamed test files that confuse pytest collection.
- One test file calls a test function incorrectly.

Impact:
- The project cannot be cleanly validated by the default test runner.
- CI/CD will fail before useful regression testing can even begin.

Recommended fix:
- Move all real tests under the `tests/` directory.
- Remove or rename the root-level test files that duplicate package test modules.
- Fix the incorrect call site in `test_join_resolver.py` so that it is a true test body or a proper standalone validation script.

---

### Finding 2 — Schema linker hallucination on common stopwords and generic words
File involved:
- `app/pipeline/schema_linker.py`

Observed behavior:
- The query `list customers in india` was incorrectly linked so that `in` was treated as a schema-related token and matched to `products.rating`.
- The resulting SQL path was semantically wrong, even though it looked valid and readable.

Root cause:
- The stop-word filter is commented out in the linker logic.
- Fuzzy matching is too permissive on generic words and can attach unrelated schema columns.

Impact:
- The system can produce elegant-looking but incorrect SQL.
- This is the biggest hallucination pattern in the current pipeline.

Recommended fix:
- Re-enable and strengthen stop-word filtering before linking.
- Ignore high-frequency function words such as `in`, `of`, `the`, `for`, `show`, `list` unless they are explicitly part of a schema synonym map.
- Use a ranking policy that prefers:
  1. exact synonym matches
  2. table-level synonym matches
  3. entity/column matches that fit the detected intent
  4. fuzzy matches only as a last resort

---

### Finding 3 — Unhandled external dependency failure in fallback mode
Files involved:
- `app/router/langgraph_router.py`
- `app/llm/fallback_handler.py`

Observed behavior:
- If `OPENAI_API_KEY` is missing, the fallback path raises an external credential error and breaks the request.

Impact:
- The application is fragile in local/offline or restricted environments.
- A single missing API key can turn a low-confidence natural-language request into a runtime exception.

Recommended fix:
- Guard the LLM fallback path with `try/except`.
- If credentials are missing, return a safe fallback state such as:
  - `unsupported`
  - `rejected`
  - or a reasoned “LLM fallback unavailable” response
- Do not let the missing credentials crash the query pipeline.

---

### Finding 4 — SQL compiler behavior is more aggressive than expected
File involved:
- `app/pipeline/sql_compiler.py`

Observed behavior:
- Equality filters are compiled as:
  `LOWER(column) = LOWER('value')`
- The test suite expects this to stay in the more direct form:
  `column = 'value'`

Impact:
- The SQL builder’s behavior does not align with the project’s intended contract.
- The generated SQL can be less performant and less predictable than necessary.

Recommended fix:
- Keep SQL generation deterministic and explicit.
- Avoid forcing `LOWER(...)` unless it is absolutely required for all string comparisons.
- Prefer a simpler case-sensitive or case-insensitive strategy controlled by a single configuration flag.

---

### Finding 5 — Global mutable state makes the app harder to test and reason about
File involved:
- `app/main.py`

Observed behavior:
- The app relies on module-level globals such as `_router`, `_qdrant_client`, `_db_engine`.
- These are initialized during lifespan and then used by the request pipeline.

Impact:
- Harder to unit test
- Harder to parallelize safely
- More fragile for repeated startup/shutdown cycles

Recommended fix:
- Move these objects into application state (`app.state`) or a dedicated service object.
- Keep the runtime dependencies injected instead of hidden in module globals.

---

## Simplification and Refactor Suggestions

### Recommended architecture simplification
Create a single processing service with one entrypoint, for example:

```python
class QueryService:
    def __init__(self, router, cache, db_engine):
        self.router = router
        self.cache = cache
        self.db_engine = db_engine

    def process(self, raw_query: str) -> dict:
        ...
```

Why this helps:
- one request path
- cleaner dependency injection
- less global state
- easier to test with real behavior instead of hidden module state

### Suggested module boundaries
- `normalizer.py`: only text cleanup
- `tokenizer.py`: POS and tokenization
- `schema_linker.py`: table/column grounding only
- `ir_builder.py`: IR construction only
- `sql_compiler.py`: SQL rendering only
- `fallback_handler.py`: best-effort external LLM fallback only

This keeps responsibilities small and makes bugs easier to isolate.

---

## Priority Order for Fixes

### Priority 1
- Fix pytest collection conflicts
- Remove broken root-level test import collisions
- Repair the `test_join_resolver.py` call misuse

### Priority 2
- Harden the schema linker against stopwords and generic tokens
- Add negative tests for “bad link” scenarios

### Priority 3
- Make LLM fallback non-fatal when credentials are missing
- Return a deterministic response instead of raising an exception

### Priority 4
- Simplify SQL generation behavior to one consistent strategy
- Remove unnecessary `LOWER(...)` rewrites unless required

### Priority 5
- Replace module-level globals with app state or dependency injection

---

## Final Conclusion
The project shows real promise, but it is not yet robust enough to be treated as a production-ready NL2SQL stack. The most important risks are:

1. test-suite hygiene issues,
2. semantic hallucination during schema linking,
3. unsafe external fallback behavior,
4. over-complex runtime state management.

The code can be kept functionally the same while becoming much more predictable by tightening schema grounding, eliminating dangerous fallback crashes, and simplifying the runtime architecture.
