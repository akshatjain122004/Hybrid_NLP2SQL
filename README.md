# Hybrid NL2SQL

Ask questions about an e-commerce PostgreSQL database in plain English and get SQL plus results.
Most questions are answered **without an LLM**: first a semantic cache (Qdrant), then a rule-based
compiler (spaCy + intent classifier + schema linker + SQL templates). OpenAI is only the last resort.

```
question → semantic cache → own compiler (templates / IR) → LLM fallback → validators → read-only DB
```

## Quick start

```bash
cp .env.example .env            # fill in DATABASE_URL, READONLY_DATABASE_URL, OPENAI_API_KEY
python -m venv .venv && . .venv/bin/activate      # Windows: py -3.11 -m venv venv; venv\Scripts\activate
pip install -r requirements-dev.txt
python -m app.cache.cache_warmer                  # seed the local Qdrant cache (.qdrant_data/)
uvicorn app.main:app --port 8000                  # API on http://localhost:8000
python -m pytest -q                               # offline unit tests
```

## Layout

| Path | What |
|---|---|
| `app/pipeline/` | normalizer, tokenizer, schema linker, intent classifier, entity extractor, templates, IR → SQL |
| `app/router/` | LangGraph routing (reject / compile / LLM fallback) and confidence scoring |
| `app/cache/` | Qdrant semantic cache and seeding |
| `app/validator/` | syntax, safety (SELECT-only), table/column whitelist |
| `app/db/` | engines, query execution, schema join graph |
| `app/llm/` | OpenAI fallback and prompt |
| `app/feedback/` | query logs, review queue, training-set growth |
| `app/static/` | web UI |
| `schema/` | schema, synonyms, SQL templates |
| `data/` | seed cache pairs, intent training data (`data/backups/` is git-ignored) |
| `models/` | trained intent classifier |
| `scripts/` | utilities: DB check, load test, dataset generation, linker explorer, SQL setup |
| `docker/` | Dockerfile and compose |
| `docs/` | build plan, spec, QA report, architecture blueprint |
| `notebooks/` | classifier training and schema analysis |

See `CLAUDE.md` for development rules and `docs/superpowers/BUILD PLAN.md` for the roadmap.
