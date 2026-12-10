"""
Semantic cache lookups/inserts. The cache is an optimisation, never a dependency:
any vector-store failure is logged and treated as a miss (lookup) or a no-op (insert),
so /query keeps answering through the compiler/LLM path.
"""
import logging
import re
import uuid
from functools import lru_cache
from typing import Optional

from app.cache.embeddings import embed_one
from app.cache.vector_store import get_cache_store
from app.config import get_settings
from app.pipeline.categorical_values import load_categorical_values
from app.pipeline.entity_extractor import RELATIVE_DATE_PATTERNS, SUPERLATIVE_ASC, SUPERLATIVE_DESC

logger = logging.getLogger("nl2sql.cache")


def _miss(score: float = 0.0, error: Optional[str] = None) -> dict:
    return {"hit": False, "score": score, "sql": None, "matched_query": None, "error": error}


@lru_cache(maxsize=1)
def _phrase_pattern() -> re.Pattern:
    """One whole-word alternation of every categorical value and relative date phrase,
    longest first, so "customer support" wins over any shorter overlapping value."""
    phrases = {v.lower() for values in load_categorical_values().values() for v in values}
    phrases |= set(RELATIVE_DATE_PATTERNS)
    alternation = "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))
    return re.compile(rf"\b(?:{alternation})\b")


def extract_literals(text: str) -> frozenset:
    """
    The parts of a question that change its answer but that embeddings weight weakly:
    numbers ("top 5" vs "top 10"), categorical values ("shipped" vs "cancelled"), relative
    date phrases ("this month" vs "last month") and sort direction ("top" vs "bottom").
    Two questions may share cached SQL only when these sets are equal.
    """
    lower = text.lower()
    literals = set(re.findall(r"\d+(?:\.\d+)?", lower))
    literals |= set(_phrase_pattern().findall(lower))
    words = set(re.findall(r"[a-z]+", lower))
    if words & SUPERLATIVE_DESC:
        literals.add("dir:desc")
    elif words & SUPERLATIVE_ASC:
        literals.add("dir:asc")
    return frozenset(literals)


def check_cache(query: str, client=None, threshold: Optional[float] = None) -> dict:
    """Returns {"hit", "score", "sql", "matched_query", "error"}; never raises."""
    threshold = get_settings().cache_threshold if threshold is None else threshold
    try:
        client = client or get_cache_store()
        top = client.search(embed_one(query))
    except Exception as e:
        logger.warning(f"[cache] lookup failed, treating as miss: {e}")
        return _miss(error=str(e))

    if top is None:
        return _miss()

    if top["score"] < threshold:
        return _miss(score=top["score"])

    # Embeddings weight literals weakly -- "shipped" vs "cancelled" orders, "top" vs
    # "bottom" 5 can score as near-identical while needing different SQL.
    if extract_literals(query) != extract_literals(top["nl"]):
        return _miss(score=top["score"])

    return {"hit": True, "score": top["score"], "sql": top["sql"],
            "matched_query": top["nl"], "error": None}


def add_to_cache(nl_query: str, sql: str, client=None) -> bool:
    """
    Writes a (query, sql) pair -- called after a successful LLM fallback so the next
    similar question hits the cache instead of the LLM. Random UUID ids never collide with
    the seed rows' deterministic uuid5 ids. Returns False (and logs) on any failure.
    """
    try:
        client = client or get_cache_store()
        client.upsert([{"id": str(uuid.uuid4()), "vector": embed_one(nl_query), "nl": nl_query,
                        "sql": sql, "source": "learned"}])
        return True
    except Exception as e:
        logger.warning(f"[cache] insert failed (non-fatal): {e}")
        return False
