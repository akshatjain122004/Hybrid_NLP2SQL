"""
Where the semantic cache's vectors live.

PgVectorStore keeps them in Neon itself (pgvector extension, table semantic_cache), on the
OWNER engine -- the read-only role used for user SQL gets no grant on it, and the table is
not in schema/schema.json, so the whitelist rejects any user SQL that names it.
MemoryStore is the same interface in process memory: tests, scripts/eval_bypass.py, and the
fallback when no database is configured.

Scores are cosine similarity in [-1, 1] (pgvector: 1 - (a <=> b)), the same scale the
Qdrant cache used, so CACHE_THRESHOLD keeps its meaning.
"""
import logging
from typing import Iterable, Optional

import numpy as np
from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger("nl2sql.cache")

CACHE_TABLE = "semantic_cache"


def _vector_literal(vector) -> str:
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


class MemoryStore:
    """Exact cosine search over a dict. Rows: {"id", "vector", "nl", "sql", "source"}."""

    def __init__(self):
        self._rows: dict = {}

    def search(self, vector) -> Optional[dict]:
        if not self._rows:
            return None
        query = np.asarray(vector, dtype=np.float64)
        query = query / (np.linalg.norm(query) or 1.0)
        best, best_score = None, -2.0
        for row in self._rows.values():
            score = float(np.dot(query, row["_unit"]))
            if score > best_score:
                best, best_score = row, score
        return {"score": best_score, "nl": best["nl"], "sql": best["sql"]}

    def existing_ids(self, ids: Iterable[str]) -> set:
        return {i for i in ids if i in self._rows}

    def upsert(self, rows: list) -> None:
        for row in rows:
            vec = np.asarray(row["vector"], dtype=np.float64)
            self._rows[row["id"]] = {**row, "_unit": vec / (np.linalg.norm(vec) or 1.0)}

    def count(self) -> int:
        return len(self._rows)

    def ping(self) -> None:
        return None

    def close(self) -> None:
        return None


class PgVectorStore:
    """The cache table in Postgres. Creates the extension and table on first write."""

    def __init__(self, engine: Engine, dim: Optional[int] = None, table: str = CACHE_TABLE):
        if not table.isidentifier():
            raise ValueError(f"bad table name {table!r}")
        self.engine = engine
        self.table = table
        self._dim = dim
        self._ready = False

    def ensure_schema(self) -> None:
        if self._ready:
            return
        if self._dim is None:
            from app.cache.embeddings import embedding_dim
            self._dim = embedding_dim()
        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(text(
                f"CREATE TABLE IF NOT EXISTS {self.table} ("
                " id text PRIMARY KEY,"
                " nl text NOT NULL,"
                " sql text NOT NULL,"
                " source text NOT NULL DEFAULT 'learned',"
                f" embedding vector({int(self._dim)}) NOT NULL,"
                " created_at timestamptz NOT NULL DEFAULT now())"))
        self._ready = True

    def search(self, vector) -> Optional[dict]:
        # A few hundred rows: an exact scan is faster than maintaining an ANN index.
        with self.engine.connect() as conn:
            row = conn.execute(text(
                f"SELECT nl, sql, 1 - (embedding <=> CAST(:v AS vector)) AS score FROM {self.table}"
                " ORDER BY embedding <=> CAST(:v AS vector) LIMIT 1"),
                {"v": _vector_literal(vector)}).first()
        if row is None:
            return None
        return {"score": float(row.score), "nl": row.nl, "sql": row.sql}

    def existing_ids(self, ids: Iterable[str]) -> set:
        ids = list(ids)
        if not ids:
            return set()
        self.ensure_schema()
        with self.engine.connect() as conn:
            found = conn.execute(text(f"SELECT id FROM {self.table} WHERE id = ANY(:ids)"), {"ids": ids})
            return {r.id for r in found}

    def upsert(self, rows: list) -> None:
        if not rows:
            return
        self.ensure_schema()
        params = [{"id": r["id"], "nl": r["nl"], "sql": r["sql"], "source": r.get("source", "learned"),
                   "v": _vector_literal(r["vector"])} for r in rows]
        with self.engine.begin() as conn:
            conn.execute(text(
                f"INSERT INTO {self.table} (id, nl, sql, source, embedding)"
                " VALUES (:id, :nl, :sql, :source, CAST(:v AS vector))"
                " ON CONFLICT (id) DO UPDATE SET nl = EXCLUDED.nl, sql = EXCLUDED.sql,"
                " source = EXCLUDED.source, embedding = EXCLUDED.embedding"), params)

    def count(self) -> int:
        with self.engine.connect() as conn:
            return conn.execute(text(f"SELECT count(*) FROM {self.table}")).scalar_one()

    def ping(self) -> None:
        with self.engine.connect() as conn:
            conn.execute(text(f"SELECT 1 FROM {self.table} LIMIT 1"))

    def close(self) -> None:
        return None  # the engine is shared with query logging; its owner disposes it


def get_cache_store(location: Optional[str] = None):
    """
    ":memory:"      -> a fresh MemoryStore (tests, eval)
    DATABASE_URL    -> PgVectorStore on the owner engine (dev and production alike)
    nothing set     -> MemoryStore, with a warning (the cache works but is lost on restart)
    """
    if location == ":memory:":
        return MemoryStore()
    from app.config import get_settings
    if get_settings().database_url:
        from app.db.executor import get_engine
        return PgVectorStore(get_engine())
    logger.warning("DATABASE_URL is not set -- using an in-memory semantic cache")
    return MemoryStore()
