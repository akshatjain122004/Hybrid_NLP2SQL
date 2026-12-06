import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from sqlalchemy import select, func, text

from app.router.langgraph_router import build_router
from app.validator.syntax_validator import validate_syntax
from app.validator.safety_guard import check_safety
from app.validator.whitelist import check_whitelist
from app.db.executor import get_engine, get_readonly_engine, execute_query
from app.db.result_formatter import format_result
from app.feedback.query_logger import ensure_log_table, log_query, query_logs
from app.feedback.miss_tracker import ensure_review_table, flag_for_review
from app.cache.cache_warmer import warm_cache, get_qdrant_client
from app.cache.semantic_cache import check_cache, add_to_cache
from app.config import Settings, get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("nl2sql")

EARLY_EXIT_SOURCES = ("rejected", "unsupported", "llm_unavailable")
STATIC_DIR = Path(__file__).resolve().parent / "static"


def should_cache_llm_answer(execution: dict) -> bool:
    """
    Only LLM answers that ran AND returned rows are written back to the cache. A 0-row
    answer is often a wrong filter (department = 'sales' vs 'Sales'); caching it would
    serve that SQL forever and the LLM would never get a second chance. It still goes to
    review_queue, so a human can confirm genuinely-empty answers.
    """
    return bool(execution.get("success")) and execution.get("row_count", 0) > 0


class QueryService:
    def __init__(self, router, qdrant_client, db_engine, readonly_engine):
        self.router = router
        self.qdrant_client = qdrant_client
        self.db_engine = db_engine              # owner role: query_logs / review_queue only
        self.readonly_engine = readonly_engine  # user-driven SQL runs here

    def process(self, raw_query: str) -> dict:
        t0 = time.perf_counter()
        cache_result = check_cache(raw_query, client=self.qdrant_client)
        logger.info(f"[cache_check] {(time.perf_counter()-t0)*1000:.1f}ms hit={cache_result['hit']} score={cache_result['score']:.3f}")

        intent_for_review, tokens = "cached", None
        if cache_result["hit"]:
            sql, source, confidence = cache_result["sql"], "cache", cache_result["score"]
        else:
            t = time.perf_counter()
            state = self.router.invoke({"raw_query": raw_query})
            logger.info(f"[router] {(time.perf_counter()-t)*1000:.1f}ms source={state['source']}")
            if state["source"] in EARLY_EXIT_SOURCES:
                return {"early_exit": True, "state": state}
            sql, source, confidence = state["sql"], state["source"], state.get("confidence")
            intent_for_review = state.get("intent", "unknown")
            tokens = state.get("tokens")

        t = time.perf_counter()
        syntax, safety, whitelist = validate_syntax(sql), check_safety(sql), check_whitelist(sql)
        logger.info(f"[validation] {(time.perf_counter()-t)*1000:.1f}ms syntax={syntax['valid']} safety={safety['safe']} whitelist={whitelist['allowed']}")

        if not (syntax["valid"] and safety["safe"] and whitelist["allowed"]):
            error_msg = (syntax["error"] or safety["reason"]
                         or f"blocked tables/columns: {whitelist['bad_tables']}{whitelist['bad_columns']}")
            return {"early_exit": False, "validation_failed": True, "sql": sql, "source": source,
                    "confidence": confidence, "error": error_msg, "tokens": tokens}

        t = time.perf_counter()
        execution = execute_query(sql, engine=self.readonly_engine)
        logger.info(f"[execute] {(time.perf_counter()-t)*1000:.1f}ms rows={execution['row_count']} success={execution['success']}")

        return {"early_exit": False, "validation_failed": False, "sql": sql, "source": source,
                "confidence": confidence, "execution": execution, "intent_for_review": intent_for_review,
                "tokens": tokens}


def _build_query_service_sync() -> QueryService:
    """
    All the heavy work -- spaCy, fastembed, Qdrant cache warming, DB
    connection -- lives here, deliberately NOT awaited in lifespan. Lifespan starts it as a
    background task once the port is bound (and the first /query awaits the same task), so
    uvicorn passes Render's health check immediately regardless of how long this takes.
    """
    t = time.perf_counter()
    router = build_router()
    logger.info(f"[lazy-init] router built in {(time.perf_counter()-t)*1000:.0f}ms")

    t = time.perf_counter()
    qdrant_client = get_qdrant_client()
    try:
        count = warm_cache(client=qdrant_client)
        logger.info(f"[lazy-init] cache ready ({count} new seeds upserted) in {(time.perf_counter()-t)*1000:.0f}ms")
    except Exception as e:
        logger.warning(f"[lazy-init] cache warm failed (non-fatal): {e}")

    t = time.perf_counter()
    db_engine = get_engine()
    ensure_log_table(db_engine)
    ensure_review_table(db_engine)
    logger.info(f"[lazy-init] DB engine + tables ready in {(time.perf_counter()-t)*1000:.0f}ms")

    return QueryService(router, qdrant_client, db_engine, readonly_engine=get_readonly_engine())


async def get_query_service(app: FastAPI) -> QueryService:
    if app.state.query_service is not None:
        return app.state.query_service
    async with app.state.init_lock:
        if app.state.query_service is not None:  # re-check -- another request may have won the race
            return app.state.query_service
        logger.info("Building router/cache/DB connections...")
        service = await asyncio.to_thread(_build_query_service_sync)
        app.state.query_service = service
        return service


async def _warm_up(app: FastAPI) -> None:
    """Background init after startup. A failure only logs: the first /query retries it."""
    try:
        await get_query_service(app)
        logger.info("[warm-up] query service ready")
    except Exception as e:
        logger.warning(f"[warm-up] failed, the first /query will retry: {e}")


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    success: bool
    nl_query: str
    sql: Optional[str] = None
    source: str
    columns: list = []
    rows: list = []
    row_count: int = 0
    truncated: bool = False
    execution_time_ms: float = 0.0
    confidence: Optional[float] = None
    tokens: Optional[dict] = None
    error: Optional[str] = None


def _flag_for_review_safely(engine, **kwargs) -> None:
    try:
        flag_for_review(engine, **kwargs)
    except Exception as e:
        logger.warning(f"[review_queue] insert failed (non-fatal): {e}")


router = APIRouter()


@router.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@router.post("/query", response_model=QueryResponse)
async def query_endpoint(request: Request, body: QueryRequest):
    start = time.perf_counter()
    raw_query = body.query.strip()
    if not raw_query:
        raise HTTPException(status_code=400, detail="query cannot be empty")

    service = await get_query_service(request.app)  # waits for the warm-up if it is still running
    db_engine = service.db_engine

    logger.info(f"Received query: {raw_query!r}")
    result = await asyncio.to_thread(service.process, raw_query)

    if result.get("early_exit"):
        state = result["state"]
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        await log_query(db_engine, nl_query=raw_query, sql_query=None, source=state["source"],
                        success=False, execution_time_ms=elapsed, error=state["error"])
        return QueryResponse(success=False, nl_query=raw_query, sql=None, source=state["source"],
                             execution_time_ms=elapsed, error=state["error"], tokens=state.get("tokens"))

    if result["validation_failed"]:
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        await log_query(db_engine, nl_query=raw_query, sql_query=result["sql"], source=result["source"],
                        success=False, execution_time_ms=elapsed, confidence=result["confidence"],
                        error=result["error"])
        return QueryResponse(success=False, nl_query=raw_query, sql=result["sql"], source=result["source"],
                             execution_time_ms=elapsed, confidence=result["confidence"], error=result["error"],
                             tokens=result.get("tokens"))

    execution = result["execution"]
    formatted = format_result(execution, source=result["source"], nl_query=raw_query)
    formatted["confidence"], formatted["sql"], formatted["tokens"] = result["confidence"], result["sql"], result.get("tokens")

    await log_query(db_engine, nl_query=raw_query, sql_query=result["sql"], source=result["source"],
                    success=execution["success"], row_count=execution["row_count"],
                    execution_time_ms=execution["execution_time_ms"], confidence=result["confidence"],
                    error=execution["error"])

    if result["source"] == "llm_fallback":
        await asyncio.to_thread(_flag_for_review_safely, db_engine, nl_query=raw_query, sql_query=result["sql"],
                                intent=result["intent_for_review"], confidence=result["confidence"] or 0.0)
        if should_cache_llm_answer(execution):
            add_to_cache(raw_query, result["sql"], client=service.qdrant_client)

    total_elapsed = round((time.perf_counter() - start) * 1000, 2)
    logger.info(f"Query complete in {total_elapsed}ms source={result['source']} rows={execution['row_count']}")

    return QueryResponse(**formatted)


@router.get("/metrics")
async def metrics(request: Request):
    service = await get_query_service(request.app)
    with service.db_engine.connect() as conn:
        total = conn.execute(select(func.count()).select_from(query_logs)).scalar() or 0
        if total == 0:
            return {"total_queries": 0, "cache_hit_rate": None, "llm_bypass_rate": None, "avg_latency_ms": None}

        cache_hits = conn.execute(
            select(func.count()).select_from(query_logs).where(query_logs.c.source == "cache")
        ).scalar() or 0
        llm_calls = conn.execute(
            select(func.count()).select_from(query_logs).where(query_logs.c.source == "llm_fallback")
        ).scalar() or 0
        avg_latency = conn.execute(select(func.avg(query_logs.c.execution_time_ms))).scalar()

    return {
        "total_queries": total,
        "cache_hit_rate": round(cache_hits / total, 4),
        "llm_bypass_rate": round(1 - (llm_calls / total), 4),
        "avg_latency_ms": round(avg_latency, 2) if avg_latency else None,
    }


@router.get("/health")
async def health():
    # deliberately does NOT call get_query_service -- health checks must stay instant
    # and must not trigger (or wait on) the heavy lazy initialization.
    return {"status": "ok"}


def _check_db() -> str:
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return "ok"
    except Exception as e:
        return f"error: {e}"


def _check_qdrant(service: Optional[QueryService]) -> str:
    # embedded Qdrant allows one client per folder: reuse the service's client when it exists
    own = service is None or service.qdrant_client is None
    try:
        client = get_qdrant_client() if own else service.qdrant_client
        try:
            client.get_collections()
        finally:
            if own:
                client.close()
        return "ok"
    except Exception as e:
        return f"error: {e}"


@router.get("/ready")
async def ready(request: Request):
    """Real dependency check. Never triggers lazy init. 503 only when the DB is down."""
    service = request.app.state.query_service
    db, qdrant = await asyncio.gather(asyncio.to_thread(_check_db),
                                      asyncio.to_thread(_check_qdrant, service))
    return JSONResponse({"db": db, "qdrant": qdrant}, status_code=200 if db == "ok" else 503)


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.query_service = None
        app.state.init_lock = asyncio.Lock()
        warm_up = None
        if settings.database_url:  # nothing to warm without a database (e.g. unit tests)
            warm_up = asyncio.create_task(_warm_up(app))
        logger.info("[startup] app ready, port binding immediately -- heavy init runs in the background")
        yield
        if warm_up is not None and not warm_up.done():
            warm_up.cancel()
        service = app.state.query_service
        if service is not None and getattr(service, "qdrant_client", None) is not None:
            service.qdrant_client.close()  # releases the embedded-mode folder lock

    app = FastAPI(title="Hybrid NL2SQL API", lifespan=lifespan)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                           allow_methods=["GET", "POST", "OPTIONS"],
                           allow_headers=["content-type", "authorization"])
    app.include_router(router)
    return app


app = create_app()
