# QueryLens — Hybrid NL2SQL

Ask questions about an e-commerce PostgreSQL database in plain English and get the SQL and the
results. Most questions are answered **without an LLM**: a semantic cache answers first, then a
rule-based compiler. OpenAI is only the last resort.

**Live demo:** https://hybrid-nl2sql.onrender.com. It runs on Render's free tier, so the first request after
15 idle minutes takes up to about a minute while the server wakes up.

```
question ─▶ semantic cache ─▶ own compiler (templates / IR) ─▶ LLM fallback
              (pgvector)        spaCy · intent model · linker      gpt-4o-mini
                                         │
                                         ▼
                 validators (syntax · AST safety · whitelist) ─▶ read-only Postgres
```

## Results

| Measure | Value |
|---|---|
| Probe set (`scripts/eval_bypass.py`, 48 questions) | **100 %** answered without the LLM, 100 % correct tables, 0 LLM calls |
| Real traffic (`query_logs`, 312 questions) | about **87 %** answered without the LLM (cache 60 %, compiler 20 %) |
| CI gate | bypass ≥ 80 % and table accuracy ≥ 90 % (`test_bypass_target`) |
| Cost per LLM fallback (gpt-4o-mini) | about $0.00017 |

Every answer the LLM gives that runs successfully is cached, so the same question never reaches the LLM twice.

## How a question is answered

1. **Semantic cache.** The question is embedded with fastembed (`all-MiniLM-L6-v2`, 384-d) and
   compared by cosine similarity with stored questions in Neon (pgvector table `semantic_cache`).
   A hit needs similarity ≥ 0.92 **and** the same literals in both questions: numbers, status and
   category values, date phrases, and highest vs lowest. So "top 5" never reuses the SQL for "top 10".
2. **Own compiler.** The LangGraph router runs these steps:
   - Write guard.
   - Preprocessing: normalizer, spaCy tokenizer, schema linker (synonyms, then RapidFuzz),
     intent classifier (TF-IDF + logistic regression, run with numpy only) and entity extractor.
   - SQL generation from a template (`schema/templates.json`), or from an intermediate
     representation compiled to SQL, with joins found by shortest path in the schema graph.
   - If the confidence is ≥ 0.75, the compiled SQL is used.
3. **LLM fallback.** Otherwise OpenAI gets a schema-aware prompt. Its answers go to a review queue and are cached.
4. **Validation.** Every query, whatever its source, must pass:
   - a syntax check;
   - an AST safety guard (sqlglot): one `SELECT`/`UNION` only, no DML/DDL, no `INTO`, no dangerous functions;
   - a table/column whitelist.
5. **Execution.** The query runs on a **read-only database role**, inside a `READ ONLY` transaction,
   with a 10 s statement timeout and a 1,000-row cap.

The answer's `source` is one of `cache`, `compiled`, `llm_fallback`, `rejected`, `unsupported` or `llm_unavailable`.

## Stack

| Layer | Choice |
|---|---|
| API | FastAPI + Uvicorn, web UI in `app/static/index.html` |
| Routing | LangGraph |
| NLP | spaCy `en_core_web_sm`, RapidFuzz, pyspellchecker, numpy intent model |
| Database | Neon serverless Postgres (owner role + `nl2sql_readonly` role) |
| Vector cache | pgvector in the same Neon database |
| Embeddings | fastembed (ONNX, no torch) |
| LLM | OpenAI `gpt-4o-mini` (set with `OPENAI_MODEL`) |
| Hosting | Render free web service (Docker), auto-deployed from `main` |

## Quick start

```bash
cp .env.example .env            # fill in DATABASE_URL, READONLY_DATABASE_URL, OPENAI_API_KEY
python -m venv .venv && . .venv/bin/activate      # Windows: py -3.11 -m venv venv; venv\Scripts\activate
pip install -r requirements-dev.txt
python -m app.cache.cache_warmer                  # create the pgvector cache table and load the seed pairs
uvicorn app.main:app --port 8000                  # UI and API on http://localhost:8000
```

The read-only role is created with `scripts/sql/create_readonly_role.sql`. The cache table and the
pgvector extension are created automatically on first start.

## API

| Endpoint | Purpose |
|---|---|
| `POST /query` `{"query": "..."}` | Answers a question: SQL, rows, source, confidence, timing |
| `GET /health` | Liveness, answers instantly (heavy init is lazy) |
| `GET /ready` | Checks the database and the cache |
| `GET /metrics` | Total queries, cache hit rate, LLM bypass rate, average latency |

## Tests and evaluation

```bash
python -m pytest -q                      # offline unit tests (about 600; never touch Neon or OpenAI)
python -m pytest -m integration -v       # against the real Neon database and OpenAI (needs .env)
python scripts/eval_bypass.py            # how many probe questions avoid the LLM
python scripts/verify_seed_cache.py      # every seed SQL runs on the read-only role
```

## Layout

| Path | What |
|---|---|
| `app/pipeline/` | normalizer, tokenizer, schema linker, intent classifier, entity extractor, templates, IR → SQL |
| `app/router/` | LangGraph routing (reject / compile / LLM fallback) and confidence scoring |
| `app/cache/` | embeddings, pgvector store, semantic cache with the literal guard, seeding |
| `app/validator/` | syntax, safety (SELECT-only), table/column whitelist |
| `app/db/` | engines, query execution, schema join graph |
| `app/llm/` | OpenAI fallback and prompt |
| `app/feedback/` | query logs, review queue, training-set growth |
| `app/eval/` | the bypass evaluation used by CI |
| `app/static/` | web UI |
| `schema/` | schema, synonyms, SQL templates, real categorical values |
| `data/` | seed cache pairs (197), probe questions, intent training data |
| `models/` | trained intent classifier (exported to JSON for numpy) |
| `scripts/` | eval, seed check, DB setup SQL, Qdrant → pgvector migration, utilities |
| `docker/` | Dockerfile and compose |
| `docs/` | build plan, spec, QA report, architecture blueprint |
| `notebooks/` | classifier training and schema analysis |

## Deployment

`render.yaml` describes one free Docker web service, and every push to `main` redeploys it. The
image is torch-free (under 1 GB), and memory stays under the 512 MB instance limit. Secrets are set in the
Render dashboard: `DATABASE_URL`, `READONLY_DATABASE_URL` and `OPENAI_API_KEY`. Neon holds both the data
and the cache, so there is no other service to keep alive.

See `CLAUDE.md` for development rules.
