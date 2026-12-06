# Hybrid NL2SQL Hardening & Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Answer most questions from the semantic cache or the project's own compiler, with the LLM only as a last resort. Along the way: survive cache outages, make user SQL unable to harm the database, fix the observed wrong answers, and deploy for free.

**Architecture:** One settings module feeds every component. Qdrant runs locally first: embedded on-disk mode (no server) or a local server through docker compose. It moves to Qdrant Cloud just before deploy. The cache is optional: a failure means a miss. User SQL runs on a read-only Postgres role. The FastAPI app is built by `create_app()` so tests can inject fakes. Embeddings move from sentence-transformers/torch to fastembed (ONNX) using the same `all-MiniLM-L6-v2` model, bringing the image from about 20 GB to under 1 GB so it fits a free 512 MB host.

**Execution order:** Tasks 1–10, then Phase B (B1–B4, the LLM-bypass work), then Tasks 11–15.

**Tech Stack:** Python 3.11, FastAPI, LangGraph, spaCy 3.8, scikit-learn 1.9.0 (pickled model — pin must not move), sqlglot 30.12, SQLAlchemy 2 + psycopg2, qdrant-client 1.18, fastembed 0.9.1, OpenAI `gpt-4o-mini`, Neon Postgres, Qdrant Cloud, Docker, Render, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-06-hardening-review.md`

## Global Constraints

- Python 3.11 (matches Dockerfile). Linux venv: `~/.venvs/hybrid_nlp2sql`; Windows venv: `venv\`.
- `scikit-learn==1.9.0` stays pinned — `models/intent_classifier.pkl` was pickled with it.
- Only new runtime dependency allowed: `fastembed==0.9.1`. Remove `sentence-transformers`, `torch`, `transformers`.
- All files committed with LF endings; `requirements*.txt` UTF-8.
- No module under `app/` calls `load_dotenv()` except `app/config.py`.
- Paths inside `app/` are built from `Path(__file__)`, never relative to CWD.
- Default test run (`pytest`) must pass with no network: no Neon, Qdrant Cloud or OpenAI. Tests needing them carry `@pytest.mark.integration`.
- Every correctness fix gets a regression test that uses the exact probe query from the spec.
- Run tests on Linux with: `~/.venvs/hybrid_nlp2sql/bin/python -m pytest`.

## Review Focus

- **Qdrant reachable but collection missing** (fresh cluster, warm failed): lookups must miss, not 500 → test in Task 4 (`test_check_cache_missing_collection_is_miss`).
- **Neon cold start / DB down during logging**: the user still gets their answer → test in Task 11 (`test_query_survives_log_failure`).
- **Data-modifying CTE** `WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d`: must be rejected → test in Task 6.
- **Read-only words in normal questions** ("show deleted orders", "orders created this year"): must not be treated as write requests → tests in Tasks 6 and 7.
- **LLM returns SQL wrapped in a ```sql fence or with trailing prose**: today only backticks and a leading "sql" are stripped; the validator then rejects it. Add a test in Task 10 (`test_fallback_strips_sql_fence`) for input "```sql\nSELECT * FROM customers;\n```" → `SELECT * FROM customers;`.

---

### Task 0 (manual, by you): Local Qdrant settings and read-only DB role

No code, and no Qdrant Cloud account yet; that comes in Task 14.

- [ ] **Step 1: Point `.env` at local Qdrant.** Delete `QDRANT_URL` and `QDRANT_API_KEY` (the cluster they point to no longer exists). Add `QDRANT_PATH=.qdrant_data` (embedded on-disk Qdrant: no server, works on Windows and Linux). Rename `COLLECTION_NAME=nlp2sql_cache` to `QDRANT_COLLECTION=nl_sql_cache` (the code always used `nl_sql_cache`; the old variable was never read).
  - Optional, if you want the real server (e.g. to see the Qdrant web UI at http://localhost:6333/dashboard): start Docker, run `docker compose -f docker/docker-compose.yml up -d qdrant` (after Task 12), and set `QDRANT_URL=http://localhost:6333` instead of `QDRANT_PATH`.
- [ ] **Step 2: Create the read-only role.** Run `scripts/sql/create_readonly_role.sql` (written in Task 5) in the Neon SQL editor, replacing `<STRONG_PASSWORD>`. Then add to `.env`: `READONLY_DATABASE_URL=postgresql+psycopg2://nl2sql_readonly:<password>@<same host>/neondb?sslmode=require`.

---

### Task 1: Repo hygiene — line endings, requirements, test collection

**Files:**
- Create: `.gitattributes`, `requirements-dev.txt`, `pytest.ini`, `.env.example`, `tests/test_integration.py`
- Modify: `requirements.txt` (rewrite as UTF-8), `.gitignore`, `tests/test_pipeline.py` (move 3 API tests out)
- Delete: root `test_join_resolver.py`, root `test_schema_layer.py`, root `verify_db_connection.py` (duplicate of `scripts/verify_db_connection.py`)

**Interfaces:**
- Produces: pytest marker `integration`; `pytest` excludes it by default (`addopts = -m "not integration"`).

- [ ] **Step 1: Add `.gitattributes`** containing `* text=auto eol=lf`, plus `*.pkl binary`, `*.dump binary`, `*.ipynb text eol=lf`. Run `git add --renormalize .` and confirm with `git diff --cached --ignore-cr-at-eol --stat` that no file has content changes, only line endings.
- [ ] **Step 2: Rewrite `requirements.txt`** (UTF-8, runtime only, exact pins): `fastapi==0.139.0`, `uvicorn==0.51.0`, `pydantic==2.13.4`, `SQLAlchemy==2.0.51`, `psycopg2-binary==2.9.12`, `python-dotenv==1.2.2`, `qdrant-client==1.18.0`, `fastembed==0.9.1`, `spacy==3.8.14`, the `en_core_web_sm @ https://...3.8.0...whl#sha256=1932429d...` line copied verbatim from the old file, `scikit-learn==1.9.0`, `joblib==1.5.3`, `numpy==2.4.6`, `langgraph==1.2.8`, `langchain-core==1.4.8`, `openai==2.44.0`, `sqlglot==30.12.0`, `RapidFuzz==3.14.5`, `networkx==3.6.1`, `python-dateutil==2.9.0.post0`, `pyspellchecker==0.9.0`. `requirements-dev.txt` = `-r requirements.txt` + `pytest==9.1.1`, `httpx==0.28.1`, `ipykernel`, `pandas`. (Until Task 3, `sentence-transformers` is still imported. Do Task 3 before reinstalling from this file, or temporarily keep the old venv.)
- [ ] **Step 3: Add `pytest.ini`** with `testpaths = tests`, `addopts = -m "not integration"`, `markers = integration: needs Neon/Qdrant Cloud/OpenAI`.
- [ ] **Step 4: Move** `test_api_query_endpoint` and `test_api_metrics_endpoint` from `tests/test_pipeline.py` into `tests/test_integration.py`, each with `@pytest.mark.integration`. `test_api_health`, `test_api_empty_query_rejected` and the in-memory cache tests stay (no network).
- [ ] **Step 5: Delete the root-level test/verify scripts** listed above. In `.gitignore`, remove the entries `/test_join_resolver.py`, `/test_schema_layer.py` and `frontend.html`. Add `.venv/` and `*.egg-info/`.
- [ ] **Step 6: Write `.env.example`.** List every variable from Task 2's table with placeholder values; no real secrets.
- [ ] **Step 7: Verify.** Run `python -m pytest -q`. Expected: collection succeeds. The only failure is `test_sql_compiler` (fixed in Task 9). The two API tests are deselected.
- [ ] **Step 8: Commit.** Run `git commit -m "chore: normalize line endings, utf-8 requirements, integration marker"`.

---

### Task 2: Central settings module

**Files:**
- Create: `app/config.py`, `tests/test_config.py`
- Modify: `app/cache/cache_warmer.py:1-2`, `app/db/executor.py:1-2`, `app/llm/fallback_handler.py` (remove `load_dotenv` and direct `os.environ` reads)

**Interfaces:**
- Produces:
  - `PROJECT_ROOT: Path`
  - `@dataclass(frozen=True) class Settings` with fields:

    | field | env var | default |
    |---|---|---|
    | `database_url: str \| None` | `DATABASE_URL` | None |
    | `readonly_database_url: str \| None` | `READONLY_DATABASE_URL` | None |
    | `qdrant_url: str \| None` | `QDRANT_URL` | None |
    | `qdrant_api_key: str \| None` | `QDRANT_API_KEY` | None |
    | `qdrant_path: str \| None` | `QDRANT_PATH` (relative → resolved against `PROJECT_ROOT`) | None |
    | `qdrant_collection: str` | `QDRANT_COLLECTION` | `"nl_sql_cache"` |
    | `openai_api_key: str \| None` | `OPENAI_API_KEY` | None |
    | `openai_model: str` | `OPENAI_MODEL` | `"gpt-4o-mini"` |
    | `cors_origins: tuple[str, ...]` | `CORS_ORIGINS` (comma-separated) | `()` |
    | `max_result_rows: int` | `MAX_RESULT_ROWS` | `1000` |
    | `statement_timeout_s: int` | `STATEMENT_TIMEOUT_S` | `10` |
    | `cache_threshold: float` | `CACHE_THRESHOLD` | `0.92` |

  - `Settings.from_env() -> Settings`
  - `get_settings() -> Settings` (`functools.lru_cache`; calls `load_dotenv(PROJECT_ROOT / ".env", override=False)` once). Tests reset it with `get_settings.cache_clear()`.

- [ ] **Step 1: Write the failing tests** in `tests/test_config.py`:
  - `test_defaults`: monkeypatch-delete all the env vars above. `Settings.from_env()` gives `qdrant_collection == "nl_sql_cache"`, `max_result_rows == 1000`, `cors_origins == ()`.
  - `test_cors_parsing`: `CORS_ORIGINS=" https://a.com, https://b.com "` gives `("https://a.com", "https://b.com")`.
  - `test_int_parsing`: `MAX_RESULT_ROWS=50` gives `50`.
- [ ] **Step 2: Run the tests.** `python -m pytest tests/test_config.py -v` should FAIL with `ModuleNotFoundError: app.config`.
- [ ] **Step 3: Implement `app/config.py`.** Then replace the module-level `load_dotenv()` calls and `os.environ.get(...)` reads in the three files above with `get_settings().<field>`. In `fallback_handler.py`, pass `api_key=s.openai_api_key` and `model=s.openai_model`.
- [ ] **Step 4: Run the full suite.** `python -m pytest -q`. Expected: Task 1's state plus 3 new passes.
- [ ] **Step 5: Commit.** Run `git commit -m "feat: central settings module"`.

---

### Task 3: Replace sentence-transformers/torch with fastembed

**Files:**
- Create: `app/cache/embeddings.py`, `tests/test_embeddings.py`
- Modify: `app/cache/cache_warmer.py` (drop `get_model`/`SentenceTransformer`), `app/cache/semantic_cache.py` (drop duplicate imports)

**Interfaces:**
- Produces:
  - `EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"`
  - `embed(texts: list[str]) -> list[list[float]]`
  - `embed_one(text: str) -> list[float]`
  - `embedding_dim() -> int` (384)

  The `fastembed.TextEmbedding` instance is created lazily once and guarded by a `threading.Lock`. Set `FASTEMBED_CACHE_PATH` from the env var or default to `PROJECT_ROOT / ".cache" / "fastembed"`, so the Docker build can bake the model in (Task 12).

- [ ] **Step 1: Write the failing tests:**
  - `test_dim`: `embedding_dim() == 384` and `len(embed_one("x")) == 384`.
  - `test_paraphrase_closer_than_unrelated`: cosine("show all customers", "show me every customer") > 0.80 and > cosine("show all customers", "what is the weather today").
- [ ] **Step 2: Run the tests.** `python -m pytest tests/test_embeddings.py -v` should FAIL with ModuleNotFoundError.
- [ ] **Step 3: Implement `embeddings.py`.** Switch `warm_cache` and `check_cache`/`add_to_cache` to use `embed`/`embed_one`/`embedding_dim`. Reinstall the venv from the new `requirements-dev.txt`.
- [ ] **Step 4: Verify.** `python -m pytest -q` keeps the existing `test_cache_hit_on_paraphrase` (threshold 0.80) and `test_cache_learns_from_llm_fallback` passing with the in-memory client. Also check `python -c "import torch"` → ModuleNotFoundError.
- [ ] **Step 5: Commit.** Run `git commit -m "perf: fastembed (onnx) embeddings instead of sentence-transformers/torch"`.

---

### Task 4: Config-driven Qdrant client (local first), non-fatal cache, seed local cache

**Files:**
- Modify: `app/cache/cache_warmer.py`, `app/cache/semantic_cache.py`, `app/main.py` (`_build_query_service_sync`, `QueryService.process`)
- Test: `tests/test_cache_resilience.py`

**Interfaces:**
- Consumes: `get_settings()` (Task 2), `embed_one`/`embedding_dim` (Task 3).
- Produces:
  - `get_qdrant_client(location: str | None = None) -> QdrantClient`. Resolution order:
    1. `location` argument: `":memory:"` → in-memory, otherwise treated as a path
    2. `settings.qdrant_url`: `QdrantClient(url=..., api_key=settings.qdrant_api_key, timeout=5)`
    3. `settings.qdrant_path`: `QdrantClient(path=...)` (embedded, persistent)
    4. otherwise `":memory:"` with one warning log

    Embedded mode allows only **one process** per folder. Run uvicorn with a single worker locally, and close the client in the app's lifespan shutdown.
  - `.qdrant_data/` is added to `.gitignore` and `.dockerignore`.
  - `COLLECTION_NAME` is removed; use `get_settings().qdrant_collection` everywhere.
  - `check_cache(query, client=None, threshold=None) -> dict` with keys `hit, score, sql, matched_query, error`. `threshold` defaults to `settings.cache_threshold`. Any exception returns `{"hit": False, "score": 0.0, "sql": None, "matched_query": None, "error": str(e)}` and logs one warning.
  - `add_to_cache(nl_query, sql, client=None) -> bool`: False on any exception (logged).

- [ ] **Step 1: Write the failing tests:**
  - `test_check_cache_unreachable_is_miss`: a client object whose `query_points` raises `ConnectionResetError` → `hit is False`, `error` contains "reset".
  - `test_check_cache_missing_collection_is_miss`: a fresh `get_qdrant_client(":memory:")` with no warm → `hit is False`, no exception.
  - `test_add_to_cache_failure_returns_false`: a client whose `upsert` raises → returns `False`.
  - `test_service_answers_when_cache_down` (in the same file): build `QueryService(router=<fake with invoke returning {"source":"compiled","sql":"SELECT 1","confidence":0.9}>, qdrant_client=<raising client>, db_engine=<sqlite StaticPool>, readonly_engine=<same sqlite>)`. `process("anything")["execution"]["success"] is True`. (Pass `readonly_engine` now; Task 5 adds the parameter, so add it in this task with the same value as `db_engine`.)
- [ ] **Step 2: Run the tests.** Expected: FAIL. `query_points` exceptions propagate.
- [ ] **Step 3: Implement the interfaces above.** In `QueryService.__init__`, add `readonly_engine` and use it for `execute_query`. In `_build_query_service_sync`, keep the existing `try/except` around `warm_cache`.
- [ ] **Step 4: Verify.** `python -m pytest -q` should pass.
- [ ] **Step 5: Add a test for embedded mode.** `test_embedded_path_persists(tmp_path)`: `warm_cache(get_qdrant_client(str(tmp_path / "q")))`, close the client, reopen it on the same path, and the count is 30.
- [ ] **Step 6: Seed the local cache** (needs Task 0). Run `python -m app.cache.cache_warmer`. Expected: `Warmed cache with 30 seed pairs.`, and `.qdrant_data/` exists. Then start uvicorn and run `/query` "show all customers" twice: the second answer has `source == "cache"`.
- [ ] **Step 7: Commit.** Run `git commit -m "feat: local embedded qdrant; qdrant failures degrade to cache miss"`.

---

### Task 5: Read-only execution engine and result-row cap

**Files:**
- Create: `scripts/sql/create_readonly_role.sql`
- Modify: `app/db/executor.py`, `app/db/result_formatter.py`, `app/main.py`
- Test: `tests/test_executor.py`, `tests/test_integration.py`

**Interfaces:**
- Produces:
  - `get_engine() -> Engine` is unchanged: the owner URL, used for `query_logs`/`review_queue`.
  - `get_readonly_engine() -> Engine` uses `settings.readonly_database_url`. If unset, it falls back to `database_url` with one `logger.warning("READONLY_DATABASE_URL not set -- user SQL runs with owner privileges")`.
  - `execute_query(sql, engine=None, timeout_seconds=None, max_rows=None) -> dict` adds the key `truncated: bool`. Defaults come from settings. On Postgres, inside one transaction: `SET TRANSACTION READ ONLY`, then `SET LOCAL statement_timeout = <ms>`, then the query; `fetchmany(max_rows + 1)`; roll back at the end. `SET LOCAL` replaces today's session-level `SET` that leaks into pooled connections.
  - `format_result(...)` passes `truncated` through.

- [ ] **Step 1: Write `create_readonly_role.sql`** (exact copy):

```sql
CREATE ROLE nl2sql_readonly LOGIN PASSWORD '<STRONG_PASSWORD>';
GRANT CONNECT ON DATABASE neondb TO nl2sql_readonly;
GRANT USAGE ON SCHEMA public TO nl2sql_readonly;
GRANT SELECT ON categories, suppliers, products, customers, employees, orders, order_items, payments TO nl2sql_readonly;
ALTER ROLE nl2sql_readonly SET default_transaction_read_only = on;
ALTER ROLE nl2sql_readonly SET statement_timeout = '10s';
```

- [ ] **Step 2: Write the failing tests:**
  - `test_executor_truncates` (sqlite, 2 rows, `max_rows=1`): `row_count == 1`, `truncated is True`.
  - `test_executor_not_truncated` (`max_rows=5`): `truncated is False`.
  - Integration: `test_readonly_engine_rejects_writes`: `execute_query("CREATE TABLE x_probe(a int)", engine=get_readonly_engine())` → `success is False`, and `"read-only" in error`.
  - Integration: `test_readonly_engine_cannot_read_logs`: `SELECT * FROM query_logs` → `success is False` (permission denied).
- [ ] **Step 3: Run the tests.** Expected: the unit tests FAIL with `KeyError: 'truncated'`.
- [ ] **Step 4: Implement.** Wire `get_readonly_engine()` into `_build_query_service_sync`.
- [ ] **Step 5: Verify.** Run `python -m pytest -q` (pass), then `python -m pytest -m integration tests/test_integration.py -k readonly` (pass, after Task 0 Step 2).
- [ ] **Step 6: Commit.** Run `git commit -m "feat: read-only role for user SQL, statement timeout per txn, row cap"`.

---

### Task 6: Safety guard and whitelist hardening

**Files:**
- Modify: `app/validator/safety_guard.py`, `app/validator/whitelist.py`
- Test: `tests/test_validator.py` (append)

**Interfaces:**
- Produces:
  - `DANGEROUS_FUNCTIONS: frozenset[str]` = `{"pg_sleep", "pg_terminate_backend", "pg_cancel_backend", "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "lo_import", "lo_export", "dblink", "dblink_exec", "set_config", "pg_reload_conf"}`
  - `check_safety(sql, dialect="postgres") -> {"safe": bool, "reason": str | None}`. The signature is unchanged.

  Algorithm:
  1. Remove the regex keyword scan.
  2. Parse. Require exactly one statement whose root is `exp.Select` or `exp.SetOperation`.
  3. Walk the tree. Reject on any `exp.Into`, `exp.Insert`, `exp.Update`, `exp.Delete`, `exp.Create`, `exp.Drop`, `exp.Alter`, `exp.Command`.
  4. Reject any function whose lowercased name is in `DANGEROUS_FUNCTIONS`: `exp.Anonymous.name` for unknown functions, `type(node).sql_name()` for known ones.
- Whitelist: add `{cte.alias for cte in tree.find_all(exp.CTE)}` to the valid tables.

- [ ] **Step 1: Write the failing tests:**
  - `check_safety("SELECT * FROM orders WHERE status = 'created'")["safe"] is True`
  - `check_safety("SELECT 1 UNION SELECT 2")["safe"] is True`
  - `check_safety("SELECT * INTO stolen FROM customers")["safe"] is False`
  - `check_safety("SELECT pg_sleep(30)")["safe"] is False`
  - `check_safety("SELECT pg_terminate_backend(123)")["safe"] is False`
  - `check_safety("WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d")["safe"] is False`
  - `check_whitelist("WITH t AS (SELECT customer_id FROM customers) SELECT customer_id FROM t")["allowed"] is True`
- [ ] **Step 2: Run the tests.** `python -m pytest tests/test_validator.py -v`. Expected: the `'created'`, INTO, pg_sleep and CTE-whitelist tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify.** Run `python -m pytest tests/test_validator.py -v`. Everything passes, including the original 13 tests.
- [ ] **Step 5: Commit.** Run `git commit -m "fix(security): block SELECT INTO, dangerous functions, DML in CTEs; allow UNION/CTE"`.

---

### Task 7: Reject write requests before compilation

**Files:**
- Create: `app/pipeline/write_intent.py`
- Modify: `app/router/langgraph_router.py` (new entry node and edge)
- Test: `tests/test_router.py` (append)

**Interfaces:**
- Produces:
  - `WRITE_VERBS = ("delete", "remove", "drop", "insert", "update", "modify", "truncate", "erase", "alter", "create", "wipe", "overwrite")`
  - `is_write_request(normalized_query: str) -> bool`. True when the normalized text *starts with* an optional `please ` and then one of these verbs as a whole word.
  - `UNSUPPORTED_MESSAGE: str` in `langgraph_router.py`. Move the existing "This system can only answer questions about existing data..." text into it and reuse it in `fallback_node`.
  - Graph: a new entry node `write_guard`, which normalizes with `deps["normalizer"]`. Its conditional edge goes to `"unsupported"` (new node: `source="unsupported"`, `sql=None`, `error=UNSUPPORTED_MESSAGE`) or to `"preprocess"`.

- [ ] **Step 1: Write the failing tests.** Pass `build_router(llm_client=FakeClient())` (reuse the fake from `test_router_fallback_uses_injected_client`) so no network is used.
  - for `q` in `["delete all customers", "can you please delete customers", "update the price of products", "drop table orders"]`: `source == "unsupported"` and `sql is None`
  - for `q` in `["show deleted orders", "orders created this year"]`: `source != "unsupported"`
  - unit: `is_write_request("removed items list") is False`
- [ ] **Step 2: Run the tests.** Expected: "delete all customers" FAILS (source is `compiled`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify.** Run `python -m pytest tests/test_router.py -v` (pass).
- [ ] **Step 5: Commit.** Run `git commit -m "fix: reject write requests instead of rewriting them to SELECT *"`.

---

### Task 8: Schema-linker grounding (stop words, short-token fuzz, CWD-independent paths)

**Files:**
- Modify: `app/pipeline/schema_linker.py` (`__init__` defaults, `link_schema`)
- Test: `tests/test_schema_layer.py` (append), `tests/test_router.py` (append)

**Interfaces:**
- Produces:
  - `SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schema"`. The defaults become `SCHEMA_DIR / "schema.json"` and `SCHEMA_DIR / "synonyms.json"`.
  - `MIN_FUZZY_LEN = 4`
  - `link_schema(tokens)` changes:
    - skip a token when `token.get("is_stop", False)` and it isn't an exact table/column synonym
    - run fuzzy matching only when `len(word) >= MIN_FUZZY_LEN`
    - if a probe still mislinks, add the word to a module-level `LINK_IGNORE: frozenset[str]` instead of raising `MATCH_THRESHOLD`

- [ ] **Step 1: Write the failing tests:**
  - `test_linker_ignores_stopword_in` (tokenize with `QueryTokenizer` → `to_schema_links`): for "list customers in india", `"products" not in links` and `"customers" in links`.
  - `test_linker_cwd_independent`: `monkeypatch.chdir(tmp_path)`, then `SchemaLinker()` constructs without `FileNotFoundError`.
  - router (fake LLM client): for "list customers in india", `"products" not in result["sql"]` and `"customers.country" in result["sql"]`.
- [ ] **Step 2: Run the tests.** Expected: the first and third FAIL (`products.rating` is linked from "in": WRatio 90).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify.** Run `python -m pytest -q`. Everything passes, including `test_integration_smoke` ("customer city", "employee department") and `test_date_token_not_fuzzy_matched`.
- [ ] **Step 5: Commit.** Run `git commit -m "fix: schema linker ignores stop words and short fuzzy tokens"`.

---

### Task 9: One case-insensitive filter rule, real categorical values

**Files:**
- Create: `schema/categorical_values.json`, `app/pipeline/categorical_values.py`
- Modify: `app/pipeline/sql_compiler.py`, `app/pipeline/template_engine.py:_build_where_clause`, `app/router/langgraph_router.py` (remove `KNOWN_CATEGORICAL_VALUES`; `_find_categorical_column` uses the loader), `app/llm/prompt_builder.py`
- Test: `tests/test_pipeline.py` (fix `test_sql_compiler`, append), `tests/test_integration.py`

**Interfaces:**
- Produces:
  - `render_condition(column: str, operator: str, value) -> str` in `sql_compiler.py`. Strings with `=` or `!=` become `LOWER(col) op LOWER('v')`. `BETWEEN` and `IN` work as today. Everything else is `col op value`. Both `compile_sql` and `template_engine._build_where_clause` use it.
  - `schema/categorical_values.json` is keyed `"table.column"`, with the values from the spec R4 (`orders.status`, `employees.department`, `payments.payment_method`, `payments.payment_status`, `suppliers.country`, `customers.country`).
  - `load_categorical_values() -> dict[str, list[str]]` (cached).
  - `_find_categorical_column(proper_noun, schema_links, schema)` matches the lowercased noun against the union of values of **all keys that share a column name**, then picks that column on a linked table. This keeps "customers in india" filtering `customers.country` even though customers only contain USA.
  - `build_prompt` adds a "Known values" block listing each `table.column: v1, v2, ...` and the rule line: `Compare text values case-insensitively: LOWER(column) = LOWER('value').`

- [ ] **Step 1: Change `test_sql_compiler`'s first assertion.** It becomes `"WHERE LOWER(orders.status) = LOWER('shipped')"`. Decision: the data is mixed-case (`'Shipped'`), so the test was wrong, not the compiler.
- [ ] **Step 2: Write the failing tests:**
  - `compile_via_template("filter", {"where": [{"column": "orders.status", "operator": "=", "value": "shipped"}]}, {"orders": []})` contains `LOWER(orders.status) = LOWER('shipped')`
  - `"Customer Support" in build_prompt("q", {}, "filter", {})` and `"LOWER(" in` it
  - integration: `/query` for "show employees in sales department" → `row_count == 14`
- [ ] **Step 3: Run the tests.** Expected: the template and prompt tests FAIL.
- [ ] **Step 4: Implement.**
- [ ] **Step 5: Verify.** Run `python -m pytest -q` (all pass).
- [ ] **Step 6: Commit.** Run `git commit -m "fix: consistent case-insensitive filters; categorical values match data"`.

---

### Task 10: top_n ordering and template confidence credit

**Files:**
- Modify: `app/router/langgraph_router.py` (`translate_entities`, `compile_node`), `app/pipeline/template_engine.py` (`fill_template` top_n branch), `app/router/confidence_scorer.py`, `app/llm/fallback_handler.py` (fence stripping)
- Test: `tests/test_router.py`, `tests/test_pipeline.py`

**Interfaces:**
- Produces:
  - `pick_order_column(schema_links: dict, schema: dict) -> str | None`. Returns the first linked column whose dtype is `decimal` or `int` and whose name doesn't end with `_id`, as `"table.col"`. `translate_entities` sets `entities["order_by"]` from it for `top_n`.
  - `fill_template` top_n: `select = template["default_select"]`, plus `order_by` appended if it isn't already present. Linked columns are no longer used as the select list for top_n.
  - `score_confidence(intent_confidence, linked, entities, intent, ir=None, weights=None, template_used: bool = False)`. The IR signal is `1.0` when `template_used`. `compile_node` passes `template_used=(ir is None)`.
  - `_clean_llm_sql(text: str) -> str` in `fallback_handler.py`: strips a leading ```` ```sql ```` / ```` ``` ```` fence and the closing fence, and drops anything after the first `;`.

- [ ] **Step 1: Write the failing tests:**
  - router (fake LLM): for "top 5 products by price", the SQL contains `ORDER BY products.price DESC`, `LIMIT 5` and `products.product_name`
  - the existing `test_template_top_n_limit` (default `ORDER BY products.rating DESC`) still passes
  - `score_confidence(0.9, {"customers": {"score": 100}}, {}, "lookup", None, template_used=True)[0] == 0.965`
  - `test_fallback_strips_sql_fence`: `_clean_llm_sql("```sql\nSELECT * FROM customers;\n```") == "SELECT * FROM customers;"`
- [ ] **Step 2: Run the tests.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify.** Run `python -m pytest -q` (all pass).
- [ ] **Step 5: Commit.** Run `git commit -m "fix: top_n orders by the requested column; templates get IR confidence"`.

---

## Phase B — Answer without the LLM (spec R6)

Run after Task 10. Each task is measured by the same offline eval from B1.

### Task B1: Offline LLM-bypass evaluation

**Files:**
- Create: `data/eval/probe_queries.json`, `app/eval/__init__.py`, `app/eval/bypass.py`, `scripts/eval_bypass.py`, `tests/test_eval_bypass.py`

**Interfaces:**
- Consumes: `build_router(llm_client=...)` (existing), `check_cache` (Task 4).
- Produces:
  - `probe_queries.json`: a list of `{"q": str, "expect_tables": [str], "category": str}`. The categories are `lookup`, `count`, `sum_avg`, `top_n`, `group_by`, `filter_status`, `filter_other`, `date`, `write` and `nonsense`.
  - `RecordingLLM`: a fake OpenAI client that counts calls and returns `"NOT_SUPPORTED"`. It never touches the network.
  - `run_eval(queries: list[dict], router, cache_client) -> dict` returns these keys:
    - `total`
    - `by_source: dict[str, int]`
    - `bypass_rate: float`: (cache + compiled) / (total − write − nonsense)
    - `table_accuracy: float`: over bypassed queries, the share whose SQL mentions every `expect_tables` entry
    - `failures: list[dict]`: each with `q`, `source`, `sql`, `reason`
  - `scripts/eval_bypass.py` prints a summary table and the failures, and writes `data/eval/last_run.json`.

- [x] **Step 1: Write the probe set.** At least 40 questions: at least 4 per category, plus the 8 probes from the spec. Phrase them **differently** from every `nl` in `data/seed_cache/nl_sql_pairs.json` (B3 tests this).
- [x] **Step 2: Write the failing tests:**
  - `test_run_eval_counts`: three queries ("show all customers", "delete all customers", "asdkj qwe") with an in-memory cache. `sum(by_source.values()) == 3`, `by_source["unsupported"] == 1`, and `0.0 <= bypass_rate <= 1.0`.
  - `test_eval_never_calls_network`: `RecordingLLM.calls` is an int, and no `OPENAI_API_KEY` is needed (monkeypatch-delete it).
- [x] **Step 3: Run the tests.** Expected: FAIL (module missing).
- [x] **Step 4: Implement.**
- [x] **Step 5: Record the baseline.** Run `python scripts/eval_bypass.py` and note the baseline `bypass_rate` (expected to be around 0.4–0.6).
- [x] **Step 6: Commit.** Run `git commit -m "test: offline LLM-bypass eval (baseline <rate>)"`.

### Task B2: Literal-aware cache matching

**Files:**
- Modify: `app/cache/semantic_cache.py`
- Test: `tests/test_cache_resilience.py` (append)

**Interfaces:**
- Consumes: `load_categorical_values()` (Task 9), `RELATIVE_DATE_PATTERNS`, `SUPERLATIVE_DESC` and `SUPERLATIVE_ASC` from `app/pipeline/entity_extractor.py`.
- Produces: `extract_literals(text: str) -> frozenset[str]`. It collects:
  - numbers
  - known categorical values, lowercased and matched as whole words
  - relative date phrases
  - `"dir:desc"` / `"dir:asc"` from superlatives

  It replaces `_extract_numbers`. `check_cache` returns a miss when `extract_literals(query) != extract_literals(top.payload["nl"])`.

- [x] **Step 1: Write the failing tests.** Use an in-memory client seeded with `add_to_cache("orders that are shipped", "SELECT ...")` and `add_to_cache("top 5 products by rating", "SELECT ...")`.
  - `check_cache("orders that are cancelled", client, threshold=0.5)["hit"] is False`
  - `check_cache("bottom 5 products by rating", client, threshold=0.5)["hit"] is False`
  - `check_cache("orders from last month", ...)` vs a seed "orders from this month" → miss
  - `check_cache("orders that are shipped", client)["hit"] is True`
- [x] **Step 2: Run the tests.** Expected: the cancelled/bottom/month tests FAIL (embeddings score them as near-duplicates).
- [x] **Step 3: Implement.**
- [x] **Step 4: Verify.** Run `python -m pytest -q` (all pass).
- [x] **Step 5: Commit.** Run `git commit -m "fix: cache never matches questions with different literals"`.

### Task B3: Grow and verify the seed cache; warm without skipping new seeds

**Files:**
- Modify: `data/seed_cache/nl_sql_pairs.json` (30 → at least 150 pairs), `app/cache/cache_warmer.py`
- Create: `tests/test_seed_cache.py`, `scripts/verify_seed_cache.py`

**Interfaces:**
- Produces:
  - `seed_point_id(nl: str) -> str`: `str(uuid.uuid5(uuid.NAMESPACE_URL, "seed:" + nl.lower().strip()))`.
  - `warm_cache(...)` upserts every seed whose id isn't present yet (check with `client.retrieve(ids=...)`). It no longer uses the "count ≥ len(pairs)" shortcut. Points learned from the LLM also count toward that total, so the shortcut silently skipped any newly added seeds. It returns the number of seeds upserted.
  - `scripts/verify_seed_cache.py` runs every seed SQL on `get_readonly_engine()` and exits 1 when any SQL fails.

- [x] **Step 1: Write the failing tests:**
  - `test_all_seeds_pass_validators`: every pair passes `validate_syntax`, `check_safety` and `check_whitelist`
  - `test_seeds_and_probes_do_not_overlap`: no probe `q` (lowercased) equals any seed `nl`
  - `test_warm_adds_new_seed_after_learning`: warm with 2 pairs, `add_to_cache` 5 learned points, then warm with 3 pairs → `check_cache(<third nl>)["hit"] is True`
  - `test_seed_count`: `len(pairs) >= 150`
- [x] **Step 2: Run the tests.** Expected: `test_warm_adds_new_seed_after_learning` and `test_seed_count` FAIL.
- [x] **Step 3: Implement the warmer change and write the new pairs.** Write the pairs from the B1 categories, using the real values from `schema/categorical_values.json`. For text equality use `LOWER(col) = LOWER('v')`, as in Task 9.
- [x] **Step 4: Verify.** Run `python -m pytest -q` (pass), then `python scripts/verify_seed_cache.py` (exit 0), then `python -m app.cache.cache_warmer` (upserts the new seeds).
- [x] **Step 5: Commit.** Run `git commit -m "feat: 150+ verified seed queries; warmer adds new seeds"`.

### Task B4: Compiler coverage — aggregate functions, lower-case values, COUNT templates

**Files:**
- Modify: `app/pipeline/entity_extractor.py`, `app/router/langgraph_router.py` (`translate_entities`), `app/pipeline/template_engine.py`, `schema/templates.json`
- Test: `tests/test_router.py`, `tests/test_pipeline.py`

**Interfaces:**
- Produces:
  - `extract_entities(...)` adds the key `aggregation: "COUNT" | "SUM" | "AVG" | "MAX" | "MIN" | None`:
    - "how many" / "count" / "number of" → COUNT
    - "total" / "sum" → SUM
    - "average" / "avg" / "mean" → AVG
    - "maximum" / "max" → MAX
    - "minimum" / "min" → MIN
  - `translate_entities` for intent `aggregation`:
    - sets `entities["aggregation"]`
    - for COUNT, `aggregation_column = "*"`
    - otherwise it uses the first linked `decimal`/`int` column not ending in `_id`, or the template default
  - `find_categorical_filters(normalized_query: str, schema_links: dict, schema: dict) -> list[dict]`. It matches known values whole-word, longest first, only for tables in `schema_links`. Values in `AMBIGUOUS_VALUES = frozenset({"sales"})` match only when their column name (e.g. "department") also appears in the query. Results are merged with the proper-noun filters, without duplicate columns.
  - `templates.json` adds `agg_customers`, `agg_products`, `agg_employees` and `agg_suppliers`, each with `default_aggregation: "COUNT"` and `default_aggregation_column: "*"`. `fill_template` renders `COUNT(*)` for the `*` column.

- [x] **Step 1: Write the failing tests** (router with fake LLM):
  - "how many orders are there" → `source == "compiled"` and `"COUNT(*)" in sql` and `"FROM orders" in sql`
  - "how many customers do we have" → `COUNT(*)` from customers, compiled
  - "average order amount" → `AVG(orders.total_amount)`
  - "shipped orders" → `LOWER(orders.status) = LOWER('shipped')`, compiled
  - "total sales by category" → `"department" not in sql`
  - "top 3 cheapest products" → `ORDER BY products.price ASC` and `LIMIT 3` (found in Task 10: it sorted by rating, highest first, at confidence 0.957). Superlatives map to a column and a direction: cheapest / least expensive → price ASC; most expensive / priciest → price DESC; best / highest rated → rating DESC; worst / lowest rated → rating ASC.
- [x] **Step 2: Run the tests.** Expected: FAIL. The count goes to the LLM or renders `SUM(orders.total_amount)`.
- [x] **Step 3: Implement.**
- [x] **Step 4: Verify.** Run `python -m pytest -q` (all pass).
- [x] **Step 5: Hit the bypass target.** Run `python scripts/eval_bypass.py`. The target is `bypass_rate >= 0.80` and `table_accuracy >= 0.90`. Below target, fix the listed failures by adding synonyms (`schema/synonyms.json`), templates or seed pairs, never by lowering `HIGH_THRESHOLD`. Repeat until the target is met.
- [x] **Step 6: Lock it in.** Add `test_bypass_target` to `tests/test_eval_bypass.py`: `run_eval` on the full probe set with the in-memory cache warmed from seeds asserts both thresholds.
- [x] **Step 7: Commit.** Run `git commit -m "feat: aggregate functions, lower-case filters, COUNT templates (bypass <rate>)"`.

---

### Task 11: API — app factory, CORS, bundled frontend, /ready, non-fatal logging

**Files:**
- Create: `app/static/index.html` (moved from `frontend.html`), `tests/test_api.py`
- Modify: `app/main.py`, `app/feedback/query_logger.py`
- Delete: root `frontend.html`

**Interfaces:**
- Consumes: `Settings` (Task 2), `QueryService(router, qdrant_client, db_engine, readonly_engine)` (Task 4), the `truncated` key (Task 5).
- Produces:
  - `create_app(settings: Settings | None = None) -> FastAPI`. Endpoints live on an `APIRouter`. When `settings.cors_origins` is set, add `CORSMiddleware(allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["content-type", "authorization"])`. The module keeps `app = create_app()` for uvicorn.
  - `GET /` returns `FileResponse(app/static/index.html)`.
  - `GET /ready` returns `{"db": "ok" | "error: ...", "qdrant": "ok" | "error: ..."}`. Status is 503 only if the DB fails; Qdrant is optional. It uses `get_engine()` (`SELECT 1`) and `get_qdrant_client().get_collections()` directly and does not trigger lazy init.
  - `QueryResponse.truncated: bool = False`.
  - Lifespan starts the heavy init in the background (`asyncio.create_task(get_query_service(app))`) right after the port binds. On a free 0.1-vCPU host, the first user then doesn't pay the whole spaCy/fastembed load time. `/health` still never waits on it. On shutdown, close the Qdrant client (this releases the embedded-mode folder lock).
  - `log_query(...)` and the `flag_for_review` call in the endpoint catch every exception and log a warning.
- Frontend: where `fetch(url, ...)` is built (around line 1403 of the old file), use `'/query'` when `apiUrl` is empty. Change the placeholder from `http://localhost:8000/api/query` to `/query`.

- [x] **Step 1: Write the failing tests** in `tests/test_api.py`. Use a fixture that enters `TestClient(create_app(Settings(...)))` and then sets `client.app.state.query_service = FakeService(...)`. `FakeService` has a sqlite `db_engine` with `ensure_log_table` run, and `process` returns canned dicts.
  - `test_query_success_shape`: 200, `success is True`, `truncated is False`
  - `test_unsupported_is_200_not_500`: process returns `{"early_exit": True, "state": {"source": "unsupported", "error": "x"}}` → 200 and `source == "unsupported"`
  - `test_query_survives_log_failure`: `db_engine` is an engine whose connect raises → still 200
  - `test_cors_preflight`: `create_app(Settings(cors_origins=("https://ui.test",)))`, `OPTIONS /query` with `Origin: https://ui.test` and `Access-Control-Request-Method: POST` → the header `access-control-allow-origin == "https://ui.test"`
  - `test_root_serves_frontend`: `GET /` → 200, `text/html`
- [x] **Step 2: Run the tests.** Expected: FAIL (`create_app` is missing).
- [x] **Step 3: Implement.**
- [x] **Step 4: Verify.** Run `python -m pytest -q` (all pass). Then run it manually: `uvicorn app.main:app --port 8000`, open http://localhost:8000/, ask "show all customers" and get rows. `curl localhost:8000/ready` returns `{"db":"ok","qdrant":"ok"}`.
- [x] **Step 5: Commit.** Run `git commit -m "feat: app factory, CORS, bundled UI, /ready, non-fatal logging"`.

---

### Task 12: Docker image, compose, Render blueprint

**Files:**
- Modify: `docker/Dockerfile`, `docker/docker-compose.yml`
- Create: `.dockerignore`, `render.yaml`

**Interfaces:**
- Consumes: `FASTEMBED_CACHE_PATH` (Task 3), `/health` (existing).

- [x] **Step 1: Write the Dockerfile:**
  - base `python:3.11-slim`
  - `ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 FASTEMBED_CACHE_PATH=/opt/fastembed`
  - `pip install --no-cache-dir -r requirements.txt`
  - bake the model: `RUN python -c "from app.cache.embeddings import embed_one; embed_one('warm')"`, after copying `app/`. Copy `app schema models data` (in that order, before the bake).
  - `useradd -m appuser`, `chown` `/opt/fastembed`, `USER appuser`
  - `HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT:-8000}/health')"`
  - keep the existing `CMD`

  `.dockerignore` excludes `venv/ .venv/ .git/ data/backups/ notebooks/ docs/ .env .qdrant_data/ __pycache__/ .pytest_cache/ *.ipynb`.
  The old ~20 GB image came from the UTF-16 requirements pinning `torch==2.12.1`. On Linux that installs the CUDA build plus `nvidia-*` wheels on top of the CPU torch the Dockerfile had just installed. With Task 3 there is no torch at all.
- [x] **Step 2: Rewrite `docker-compose.yml`.**
  - service `api`: `env_file: ../.env`, port `8000:8000`, `depends_on: qdrant`. The local override is `QDRANT_URL=http://qdrant:6333`, set via `environment:` only under a `local` profile, or document a `.env.local`.
  - service `qdrant`: `image: qdrant/qdrant:latest`, port `6333:6333`, volume `qdrant_data:/qdrant/storage`.
  - Remove the hard-coded `postgres:admin` URL.
- [x] **Step 3: Write `render.yaml`:** one `web` service, `runtime: docker`, `dockerfilePath: ./docker/Dockerfile`, `dockerContext: .`, `healthCheckPath: /health`, `plan: free`. `envVars` lists every key from Task 2 with `sync: false` (secrets are set in the dashboard), and `CORS_ORIGINS` is empty because the UI is same-origin. Leave `QDRANT_PATH` unset in production: Render's disk is ephemeral, so production uses `QDRANT_URL` (Task 14).
- [x] **Step 4: Verify locally:**
  - `docker build -f docker/Dockerfile -t nl2sql .` succeeds, and `docker image ls nl2sql` shows it **under 1 GB**
  - `docker run --rm -p 8000:8000 --env-file .env nl2sql`, then `curl -XPOST localhost:8000/query -H 'content-type: application/json' -d '{"query":"show all customers"}'` returns `"success":true`
  - `docker stats` shows it under 450 MiB after 5 queries
- [x] **Step 5: Commit.** Run `git commit -m "build: slim docker image, local qdrant compose, render blueprint"`.

---

### Task 13: CI

**Files:**
- Create: `.github/workflows/ci.yml`

- [x] **Step 1: Write `ci.yml`.** Triggers on push and pull_request. Steps:
  - ubuntu-latest, setup-python 3.11 with pip cache
  - `pip install -r requirements-dev.txt`
  - `python -m pytest -q` (integration tests are excluded by `pytest.ini`; this includes `test_bypass_target`, so a change that pushes more queries to the LLM fails CI)
  - `docker build -f docker/Dockerfile .`
- [x] **Step 2: Commit and push.** Run `git commit -m "ci: tests and docker build"`, then `git push`. The CI run should be green.

---

### Task 14: Move the cache from local Qdrant to Qdrant Cloud (just before deploy)

> Note: GitHub runs `schedule` and `workflow_dispatch` only from the default branch, so the keep-alive
> starts after `hardening` is merged into `main` (end of Task 15). Until then the cluster stays active
> through normal use; the workflow's curl was verified locally (status green, 207 points).

**Files:**
- Create: `scripts/migrate_qdrant.py`, `.github/workflows/qdrant-keepalive.yml`
- Test: `tests/test_cache_resilience.py` (append)

**Interfaces:**
- Produces: `migrate(src: QdrantClient, dst: QdrantClient, collection: str) -> int`. It creates the destination collection with the source's vector config if missing, then `scroll`s the source in batches of 256 (with vectors and payloads) and upserts to the destination. It returns the number of points copied and is idempotent, because ids are preserved. CLI: `python scripts/migrate_qdrant.py --from-path .qdrant_data --to-url $URL --api-key $KEY`.

- [x] **Step 1: Write the failing test.** `test_migrate_copies_learned_points`: two in-memory clients; the source is warmed, plus 3 `add_to_cache` points. `migrate(src, dst, coll) == src.count(coll).count`. A second run returns the same count, and `dst` holds the same total (no duplicates).
- [x] **Step 2: Run it.** Expected: FAIL. **Step 3: Implement it.** **Step 4: Run it** → PASS.
- [x] **Step 5 (manual): Create the cloud cluster.** At https://cloud.qdrant.io create a **Free** cluster in AWS `us-west-2` (close to Render Oregon). Copy its URL and create an API key. Stop the local uvicorn (it holds the embedded folder lock), then run the migration CLI.
- [x] **Step 6: Write `qdrant-keepalive.yml`.** Runs on `schedule: cron "0 6 */2 * *"` and `workflow_dispatch`. One step: `curl -fsS -H "api-key: ${{ secrets.QDRANT_API_KEY }}" "${{ secrets.QDRANT_URL }}/collections/nl_sql_cache"`. The job fails (and GitHub emails you) if the cluster is gone. Add both secrets in GitHub → Settings → Secrets → Actions, and run it once manually.
- [x] **Step 7: Commit.** Run `git commit -m "feat: local→cloud qdrant migration; keep-alive"`.

---

### Task 15: End-to-end probes and deploy

**Files:**
- Create: `tests/test_probes.py` (`@pytest.mark.integration`)

- [x] **Step 1: Write the probe tests.** Run them against the `create_app()` app with real services, one test per spec R4 row plus "how many orders are there" (`success`, 1 row) and a cache hit: "show all customers" → `source == "cache"`. Assert the required behaviour from the R4 table.
- [x] **Step 2: Verify.** Run `python -m pytest -m integration -v`. Everything passes.
- [x] **Step 3: Deploy.** In Render (free account, no card), choose New → Blueprint and pick the GitHub repo. Set the secrets: `DATABASE_URL`, `READONLY_DATABASE_URL`, `QDRANT_URL`, `QDRANT_API_KEY`, `OPENAI_API_KEY`. Deploy. The free instance sleeps after 15 min idle and takes about 1 min to wake. Optional: add `curl -fsS https://<service>.onrender.com/health` to the keep-alive workflow every 14 min. One always-on service uses about 744 of Render's 750 free hours a month.
- [x] **Step 4: Verify production.**
  - `curl https://<service>.onrender.com/ready` returns `{"db":"ok","qdrant":"ok"}`
  - open `https://<service>.onrender.com/` and run the four R4 probes in the UI
- [x] **Step 5: Commit.** Run `git commit -m "test: end-to-end probe suite"` and push.
