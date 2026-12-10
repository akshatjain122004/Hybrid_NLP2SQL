import json
import logging
import uuid
from pathlib import Path

from app.cache.embeddings import embed
from app.cache.vector_store import get_cache_store

logger = logging.getLogger("nl2sql.cache")

SEED_PATH = Path(__file__).resolve().parents[2] / "data" / "seed_cache" / "nl_sql_pairs.json"


def seed_point_id(nl: str) -> str:
    """Deterministic id per seed question, so re-warming is an idempotent upsert."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "seed:" + nl.lower().strip()))


def warm_cache(client=None, seed_path: Path = SEED_PATH, force: bool = False) -> int:
    """
    Upserts every seed whose id is not in the store yet and returns how many it upserted.
    Rows learned from LLM answers live in the same table, so the row count says nothing
    about which seeds are present -- each seed id is checked instead.
    force=True re-embeds and upserts every seed.
    """
    client = client or get_cache_store()

    with open(seed_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    ids = [seed_point_id(p["nl"]) for p in pairs]
    present = set() if force else client.existing_ids(ids)
    missing = [i for i, point_id in enumerate(ids) if point_id not in present]
    if not missing:
        return 0

    embeddings = embed([pairs[i]["nl"] for i in missing])
    client.upsert([{"id": ids[i], "vector": vector, "nl": pairs[i]["nl"], "sql": pairs[i]["sql"],
                    "source": "seed"} for i, vector in zip(missing, embeddings)])
    return len(missing)


if __name__ == "__main__":
    print(f"Upserted {warm_cache()} new seed pairs.")
