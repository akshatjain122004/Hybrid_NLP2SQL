"""
Semantic cache lookups/inserts. The cache is an optimisation, never a dependency:
any Qdrant failure is logged and treated as a miss (lookup) or a no-op (insert),
so /query keeps answering through the compiler/LLM path.
"""
import logging
import re
import uuid
from typing import Optional

from qdrant_client.models import Distance, PointStruct, VectorParams

from app.cache.cache_warmer import collection_name, get_qdrant_client
from app.cache.embeddings import embed_one, embedding_dim
from app.config import get_settings

logger = logging.getLogger("nl2sql.cache")


def _miss(score: float = 0.0, error: Optional[str] = None) -> dict:
    return {"hit": False, "score": score, "sql": None, "matched_query": None, "error": error}


def _extract_numbers(text: str) -> set:
    return set(re.findall(r"\d+", text))


def check_cache(query: str, client=None, threshold: Optional[float] = None) -> dict:
    """Returns {"hit", "score", "sql", "matched_query", "error"}; never raises."""
    threshold = get_settings().cache_threshold if threshold is None else threshold
    try:
        client = client or get_qdrant_client()
        response = client.query_points(collection_name=collection_name(), query=embed_one(query), limit=1)
    except Exception as e:
        logger.warning(f"[cache] lookup failed, treating as miss: {e}")
        return _miss(error=str(e))

    if not response.points:
        return _miss()

    top = response.points[0]
    if top.score < threshold:
        return _miss(score=top.score)

    # Embeddings weight numeric literals weakly -- "40%" vs "10%" can score as
    # near-identical even though they change the query's meaning entirely.
    if _extract_numbers(query) != _extract_numbers(top.payload["nl"]):
        return _miss(score=top.score)

    return {"hit": True, "score": top.score, "sql": top.payload["sql"],
            "matched_query": top.payload["nl"], "error": None}


def add_to_cache(nl_query: str, sql: str, client=None) -> bool:
    """
    Writes a (query, sql) pair -- called after a successful LLM fallback so the next
    similar question hits the cache instead of the LLM. UUID ids never collide with
    the seed pairs' integer ids. Returns False (and logs) on any failure.
    """
    try:
        client = client or get_qdrant_client()
        name = collection_name()
        if not client.collection_exists(name):
            client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=embedding_dim(), distance=Distance.COSINE),
            )
        point = PointStruct(id=str(uuid.uuid4()), vector=embed_one(nl_query),
                            payload={"nl": nl_query, "sql": sql})
        client.upsert(collection_name=name, points=[point])
        return True
    except Exception as e:
        logger.warning(f"[cache] insert failed (non-fatal): {e}")
        return False
