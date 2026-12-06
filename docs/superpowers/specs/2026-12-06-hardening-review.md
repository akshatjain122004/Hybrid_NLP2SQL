# Hybrid NL2SQL — Hardening & Deployment Spec (from 2026-12-06 review)

Source: a Linux run of the project on 2026-12-06 (tests + live API + direct pipeline probes
against the Neon database). Every item below was observed, not inferred.

## Goal
Make the API reliable enough to deploy publicly: it must keep answering when the cache is
down, must never let user-driven SQL write to or harm the database, and must stop producing
confidently-wrong SQL for the probe queries below. Then ship it as a Docker image to Render
with a brand-new Qdrant Cloud cluster.

## Requirements

### R1 — Environment & repo hygiene
- Repo builds and tests identically on Windows and Linux. Line endings normalized to LF in git.
- `requirements.txt` is UTF-8, contains only runtime deps; dev/notebook deps in `requirements-dev.txt`.
- `pytest` from repo root collects cleanly; tests that hit real Neon/Qdrant/OpenAI are marked
  `integration` and are skipped by default.
- All configuration is read in one module; no module calls `load_dotenv()` at import time.
- Every file path inside `app/` is resolved relative to the source file, never the CWD.

### R2 — Local Qdrant first, Qdrant Cloud later; cache resilience
- The old cloud cluster is deleted. Development uses a **local** Qdrant: embedded on-disk mode
  (`QDRANT_PATH`, no server, no Docker needed) or a local Qdrant server (`QDRANT_URL=http://localhost:6333`
  via docker compose). The cloud move happens just before deploy and copies all points, including
  ones learned from LLM answers.
- Collection name comes from config (`QDRANT_COLLECTION`, default `nl_sql_cache`).
- `:memory:` runs an in-process Qdrant for tests.
- Any Qdrant failure during lookup or insert is logged and treated as a cache miss; `/query`
  must still answer via the compiler/LLM path. (Observed: every `/query` returned HTTP 500.)
- Once on Qdrant Cloud, a scheduled job pings the cluster so it is not deleted for inactivity again.

### R3 — Database safety
- User-driven SQL runs on a separate read-only Postgres role (`nl2sql_readonly`), inside a
  READ ONLY transaction with a statement timeout. Logging tables use the owner connection.
  (Observed: user SQL runs as `neondb_owner`, which has CREATEROLE.)
- Safety guard rejects: `SELECT ... INTO` (observed passing), dangerous functions
  (`pg_sleep`, `pg_terminate_backend`, `pg_cancel_backend`, `pg_read_file`,
  `pg_read_binary_file`, `pg_ls_dir`, `lo_import`, `lo_export`, `dblink`, `dblink_exec`,
  `set_config`, `pg_reload_conf`), multiple statements, and non-query statements.
- Safety guard must NOT reject keywords that appear only inside string literals
  (`WHERE status = 'created'`).
- `UNION` of SELECTs and `WITH` CTEs are allowed; CTE names pass the whitelist.
- Results are capped at `MAX_RESULT_ROWS` (default 1000) and the response says when it was truncated.
  (Observed: one query returned all 10,000 customers.)

### R4 — Correctness (observed wrong answers)
| Query | Observed | Required |
|---|---|---|
| `delete all customers` | `SELECT * FROM customers;` (10,000 rows) | `source="unsupported"`, no SQL |
| `list customers in india` | selects `products.rating` via 3 joins, confidence 0.91 | no `products` table; filters `customers.country` |
| `top 5 products by price` | `ORDER BY products.rating` | `ORDER BY products.price DESC LIMIT 5` |
| `show employees in sales department` (LLM) | `department = 'sales'` → 0 rows | case-insensitive match → 14 rows |

- One case-insensitive string-equality rule for templates, compiler and LLM prompt.
- Curated categorical values match the real data:
  status: Delivered, Shipped, Processing, Cancelled, Pending ·
  department: Finance, Sales, Customer Support, Logistics, Marketing, IT Support ·
  payment_method: PayPal, Debit Card, Credit Card, Bank Transfer, Cash ·
  payment_status: Failed, Completed, Pending ·
  country (suppliers): Brazil, Australia, UK, Germany, Japan, Canada, China, India, France, USA ·
  country (customers): USA only.
- Template-compiled SQL is not penalized by the confidence scorer (currently loses the 0.15 IR weight).

### R6 — Answer without the LLM whenever possible (primary product goal)
Order of resolution is fixed: semantic cache → own logic (templates / IR compiler) → LLM last.
Observed on 2026-12-06: 5 of 8 probe queries went to the LLM, including trivial ones
("how many orders are there", "show all customers from india").
- A fixed offline probe set (≥ 40 questions, phrased differently from the seed cache) measures the
  **bypass rate** = share answered by cache or compiler. Target: **≥ 80 %** with **≥ 90 %** table accuracy.
- The cache must not return SQL for a question whose literals differ (numbers, status/category values,
  date phrases, highest-vs-lowest), even when embeddings are similar.
- Seed cache grows from 30 to ≥ 150 pairs; every seed SQL passes the validators and executes on the DB.
- Compiler understands COUNT / SUM / AVG / MAX / MIN and lower-case categorical values ("shipped orders").
- Successful LLM answers keep being written back to the cache, so repeat questions never hit the LLM twice.

### R5 — API & deployment
- CORS configured from `CORS_ORIGINS`. The frontend is served by the API at `/` and calls `/query`
  on the same origin by default.
- `/health` stays instant; new `/ready` reports DB and Qdrant status.
- A failure to write `query_logs` never fails the user's request.
- Docker image: UTF-8 requirements, **no torch** (fastembed/ONNX), embedding model baked in,
  non-root user, **< 1 GB** (the Windows-built image was ~20 GB, most likely because the UTF-16
  requirements pinned `torch==2.12.1`, which on Linux pulls the CUDA build plus multi-GB `nvidia-*` wheels,
  and there was no `.dockerignore`).
- Runtime memory < 450 MiB so it fits a free 512 MB instance.
- `docker-compose.yml` has no hard-coded credentials and runs a local Qdrant.
- Deploy target: **Render free web service** (Docker from GitHub, 512 MB) + Neon free Postgres +
  Qdrant Cloud free. Render's disk is ephemeral, so the cache must live in Qdrant Cloud in production.
  Alternative if always-on is needed: Oracle Cloud Always Free VM running `docker compose` (app + local Qdrant).
- CI runs the non-integration test suite on every push.
