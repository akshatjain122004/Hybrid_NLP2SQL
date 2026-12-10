# CLAUDE.md — Hybrid NL2SQL

Natural-language → PostgreSQL API for an e-commerce database. FastAPI + LangGraph, Neon Postgres,
semantic cache in the same Neon database (pgvector table `semantic_cache`).

**Primary goal: answer without the LLM.** The order is fixed: semantic cache → own logic
(templates / IR compiler) → OpenAI last. Success is measured by `python scripts/eval_bypass.py`
(bypass rate ≥ 0.80, table accuracy ≥ 0.90, locked in by `test_bypass_target`). When a query
goes to the LLM unnecessarily, fix it with synonyms, templates, seed pairs or compiler logic,
never by lowering `HIGH_THRESHOLD` or by caching unverified SQL as seeds.

Active work: `docs/superpowers/plans/2026-12-06-hybrid-nlp2sql-hardening.md`
(spec: `docs/superpowers/specs/2026-12-06-hardening-review.md`). Check task checkboxes there
before starting; some notes below describe the post-plan state and say so.

## Commands

The project is developed on **both Windows and Linux** from the same folder.

| | Linux | Windows (PowerShell) |
|---|---|---|
| venv | `~/.venvs/hybrid_nlp2sql` (outside the NTFS drive, for speed) | `.\venv` |
| create | `uv venv -p 3.11 ~/.venvs/hybrid_nlp2sql && VIRTUAL_ENV=~/.venvs/hybrid_nlp2sql uv pip install -r requirements-dev.txt` | `py -3.11 -m venv venv; .\venv\Scripts\pip install -r requirements-dev.txt` |
| python | `~/.venvs/hybrid_nlp2sql/bin/python` | `.\venv\Scripts\python.exe` |

```bash
python -m pytest -q                      # unit tests, no network (integration excluded)
python -m pytest -m integration -v       # hits Neon (incl. the pgvector cache) and OpenAI (needs .env)
uvicorn app.main:app --reload --port 8000  # UI at http://localhost:8000/ (after plan Task 11)
python -m app.cache.cache_warmer         # load data/seed_cache/nl_sql_pairs.json into the pgvector cache
python scripts/eval_bypass.py            # offline: how many probe queries avoid the LLM
python scripts/verify_seed_cache.py      # every seed SQL runs on the read-only DB role
docker build -f docker/Dockerfile -t nl2sql .
docker compose -f docker/docker-compose.yml up --build   # the production image locally (secrets from .env)
```

Never use a venv from the other OS. Never write `requirements*.txt` with PowerShell `>`
(it produces UTF-16, which pip on Linux/Docker can't read). Use `pip freeze | Out-File -Encoding utf8`,
or better, edit the pins by hand: `requirements.txt` lists **direct runtime deps only**.

## Where things go

Code in `app/<layer>/`. Tests only in `tests/` (nothing test-like at the repo root). One-off and
dev utilities go in `scripts/`; they start with the `sys.path.insert(... parents[1])` header so
`python scripts/x.py` works from the root. Docs and reports go in `docs/`. The web UI is
`app/static/index.html`. Local DB dumps go in `data/backups/` (git-ignored). `venv/` is the
Windows virtualenv; don't delete it.

## Request flow

```
POST /query  (app/main.py: QueryService.process)
  1. semantic cache   app/cache/semantic_cache.py   pgvector top-1 cosine ≥ CACHE_THRESHOLD (0.92) and
                                                     identical literals in both queries → cached SQL
  2. LangGraph router app/router/langgraph_router.py
       write_guard → preprocess → (no tables linked → reject)
                  → compile: template_engine (schema/templates.json) else ir_builder + sql_compiler
                  → confidence ≥ 0.75 → "compiled"  |  else → LLM fallback ("llm_fallback")
  3. validators       syntax_validator → safety_guard → whitelist  (all must pass)
  4. execute          app/db/executor.py on the READ-ONLY engine, row cap + statement timeout
  5. log              query_logs (owner engine); llm_fallback rows → review_queue, and cached
```

`source` values: `cache`, `compiled`, `llm_fallback`, `rejected`, `unsupported`, `llm_unavailable`.

Preprocess layers: `normalizer` (fillers, spelling, date phrases → `date_*` tokens) →
`tokenizer` (spaCy `en_core_web_sm`) → `schema_linker` (synonyms.json exact, then RapidFuzz
WRatio ≥ 85) → `intent_classifier` (TF-IDF + LogisticRegression pickle; intents: lookup,
filter, aggregation, top_n, group_by, comparison) → `entity_extractor` (numbers, date ranges,
proper nouns, ASC/DESC).

## Data & schema

- Tables: categories, suppliers, products, customers, employees, orders, order_items, payments.
  The source of truth for the pipeline is `schema/schema.json`. FK joins are resolved by
  shortest path in `app/db/schema_graph.py`.
- Text values in the DB are **mixed case** (`'Shipped'`, `'Customer Support'`). String equality
  is always generated as `LOWER(col) = LOWER('v')`, via `sql_compiler.render_condition`. Keep
  it that way for templates, the compiler and the LLM prompt alike.
- Customers all have `country = 'USA'`; suppliers span 10 countries. Real categorical values
  live in `schema/categorical_values.json` (after plan Task 9). Update it if the data changes.
- `data/backups/backup.dump` is a pg_dump of the database (git-ignored).

## Rules for changing code

- **Config:** read settings only through `app.config.get_settings()`. No `load_dotenv()` or
  `os.environ` anywhere else in `app/`. New setting → add a field + env var + `.env.example` line.
- **Paths:** build them from `Path(__file__)` (see `schema_graph.SCHEMA_PATH`), never from the CWD.
- **Safety is layered; don't weaken any layer:** the write-request guard, the AST safety guard
  (single SELECT/UNION, no INTO/DML/DDL, no `DANGEROUS_FUNCTIONS`), the table/column whitelist,
  the read-only DB role, and READ ONLY transactions. User SQL must never run on the owner engine.
- **Optional dependencies degrade, they don't fail:** a cache-store error means a cache miss; a
  missing OpenAI key means `llm_unavailable`; a logging failure gets a warning. Only a failure
  of the read-only DB engine may fail a query.
- **Every correctness bug gets a regression test using the exact natural-language query that
  exposed it.** Router tests pass `build_router(llm_client=FakeClient())` so they stay offline.
- Tests that need real services carry `@pytest.mark.integration`; the default run must work offline.
- The intent classifier runs at runtime with **numpy only**, from `models/intent_classifier.json`.
  scikit-learn is a dev/training dependency (`requirements-dev.txt`), pinned to the version that
  pickled `models/*.pkl` (1.9.0). Retrain via `notebooks/01_intent_classifier.py`, which also runs
  `scripts/export_intent_model.py`; `test_exported_model_is_current` fails if the JSON is stale.
  Never import sklearn/scipy/joblib under `app/` (~76 MiB of RAM on a 512 MB host).
- spaCy is loaded once per process through `app.pipeline.nlp.get_nlp()`; never call `spacy.load` elsewhere.
- Embeddings: `app/cache/embeddings.py` (fastembed, `sentence-transformers/all-MiniLM-L6-v2`, 384-d).
  Changing the model means re-seeding the cache: the `vector(384)` column and every stored
  vector depend on it.
- Line endings are LF (`.gitattributes`). If `git status` shows every file modified after
  working on Windows, it's CRLF noise: run `git add --renormalize .`.

## Environment variables (`.env`, never committed; template in `.env.example`)

`DATABASE_URL` (owner: logs, review queue, semantic cache) · `READONLY_DATABASE_URL` (role `nl2sql_readonly`, user SQL) ·
`OPENAI_API_KEY` ·
`OPENAI_MODEL` (default `gpt-4o-mini`) · `CORS_ORIGINS` (comma-separated; empty = same-origin) ·
`MAX_RESULT_ROWS` (1000) · `STATEMENT_TIMEOUT_S` (10) · `CACHE_THRESHOLD` (0.92)

## Gotchas

- **The cache is a table on the owner engine** (`app/cache/vector_store.py`). It is created with
  the `vector` extension on first write. `nl2sql_readonly` has no grant on it, and it is not in
  `schema/schema.json`, so user SQL can never read it. Unit tests get a `MemoryStore` through an
  autouse fixture in `tests/conftest.py`; a unit test that writes to the real cache is a bug.
  Until 2026-12 the cache lived in Qdrant Cloud; `scripts/migrate_qdrant_to_pgvector.py` did the one-off copy.
- The cache only returns SQL when the literals match (numbers, status/category values, date
  phrases, highest vs lowest); see `semantic_cache.extract_literals`. Keep that guard whenever
  you touch cache matching.
- **Neon cold start** takes about 5 s on the first connection; the first `/query` after idle is slow.
- **Heavy init is lazy:** router, cache and DB are built on the first `/query`, not at startup,
  so `/health` answers instantly for Render. `/ready` checks the real dependencies.
- `python-dotenv`'s `find_dotenv()` crashes when code is piped via stdin. `app/config.py`
  passes an explicit path for this reason.
- **Deploy:** Render free web service (`render.yaml`, Docker from GitHub) + Neon free (data,
  logs and cache). Render's disk is ephemeral, so nothing may be stored locally. Keep the image
  **torch-free and under 1 GB**; RSS must stay under about 450 MiB on the 512 MB instance. The first
  Windows build was about 20 GB because the UTF-16 requirements pulled CUDA torch and `nvidia-*` wheels.
