import logging
import time
from typing import Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from app.config import get_settings

logger = logging.getLogger("nl2sql.db")

_engine = None           # owner role: query_logs / review_queue
_readonly_engine = None  # nl2sql_readonly role: every user-driven query


def get_engine(database_url: str = None, pool_size: int = 5) -> Engine:
    global _engine
    if _engine is None:
        database_url = database_url or get_settings().database_url
        if not database_url:
            raise RuntimeError("DATABASE_URL not set -- cannot create DB engine")
        _engine = create_engine(database_url, pool_size=pool_size, pool_pre_ping=True)
    return _engine


def get_readonly_engine(pool_size: int = 5) -> Engine:
    global _readonly_engine
    if _readonly_engine is None:
        settings = get_settings()
        url = settings.readonly_database_url
        if not url:
            logger.warning("READONLY_DATABASE_URL not set -- user SQL runs with owner privileges")
            url = settings.database_url
        if not url:
            raise RuntimeError("Neither READONLY_DATABASE_URL nor DATABASE_URL is set")
        kwargs = {"pool_pre_ping": True}
        if not url.startswith("sqlite"):
            kwargs["pool_size"] = pool_size
        _readonly_engine = create_engine(url, **kwargs)
    return _readonly_engine


def _failure(start: float, error: str) -> dict:
    return {"success": False, "columns": [], "rows": [], "row_count": 0, "truncated": False,
            "execution_time_ms": round((time.perf_counter() - start) * 1000, 2), "error": error}


def execute_query(sql: str, engine: Engine = None, timeout_seconds: Optional[int] = None,
                  max_rows: Optional[int] = None) -> dict:
    """
    Returns {"success", "columns", "rows", "row_count", "truncated", "execution_time_ms", "error"}.
    On Postgres the query runs in its own READ ONLY transaction with a per-transaction
    statement timeout (SET LOCAL, so nothing leaks into pooled connections), and is
    always rolled back. At most max_rows rows are fetched; truncated says if more existed.
    """
    settings = get_settings()
    engine = engine or get_readonly_engine()
    timeout_seconds = timeout_seconds or settings.statement_timeout_s
    max_rows = max_rows or settings.max_result_rows

    start = time.perf_counter()
    try:
        with engine.connect() as conn:
            if engine.dialect.name == "postgresql":
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text(f"SET LOCAL statement_timeout = {int(timeout_seconds) * 1000}"))
            # server-side cursor: only the rows fetched below leave the database. A default
            # (client-side) cursor would download the whole result -- 100k orders -- first.
            result = conn.execution_options(stream_results=True, max_row_buffer=max_rows + 1).execute(text(sql))
            columns = list(result.keys()) if result.returns_rows else []
            fetched = result.fetchmany(max_rows + 1) if result.returns_rows else []
            conn.rollback()
    except OperationalError as e:
        return _failure(start, f"database connection error: {e}")
    except SQLAlchemyError as e:
        return _failure(start, str(e))

    truncated = len(fetched) > max_rows
    rows = [dict(zip(columns, row)) for row in fetched[:max_rows]]
    return {"success": True, "columns": columns, "rows": rows, "row_count": len(rows),
            "truncated": truncated, "execution_time_ms": round((time.perf_counter() - start) * 1000, 2),
            "error": None}
