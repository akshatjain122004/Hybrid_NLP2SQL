import json
import logging
import uuid
from pathlib import Path
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.cache.embeddings import embed, embedding_dim
from app.config import get_settings

logger = logging.getLogger("nl2sql.cache")

SEED_PATH = Path(__file__).resolve().parents[2] / "data" / "seed_cache" / "nl_sql_pairs.json"


def collection_name() -> str:
    return get_settings().qdrant_collection


def get_qdrant_client(location: Optional[str] = None) -> QdrantClient:
    """
    Resolution order:
      1. `location` argument  -- ":memory:" or a folder path (embedded on-disk Qdrant)
      2. QDRANT_URL           -- a Qdrant server (local docker or Qdrant Cloud, + QDRANT_API_KEY)
      3. QDRANT_PATH          -- embedded on-disk Qdrant; one process per folder
      4. nothing configured   -- in-memory (cache works, but is lost on restart)
    """
    if location == ":memory:":
        return QdrantClient(location=":memory:")
    if location:
        return QdrantClient(path=location)

    settings = get_settings()
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=5)
    if settings.qdrant_path:
        return QdrantClient(path=settings.qdrant_path)

    logger.warning("Neither QDRANT_URL nor QDRANT_PATH is set -- using an in-memory cache")
    return QdrantClient(location=":memory:")


def seed_point_id(nl: str) -> str:
    """Deterministic id per seed question, so re-warming is an idempotent upsert."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "seed:" + nl.lower().strip()))


def warm_cache(client: QdrantClient = None, seed_path: Path = SEED_PATH, force: bool = False) -> int:
    """
    Upserts every seed whose id is not in the collection yet and returns how many it upserted.
    Points learned from LLM answers live in the same collection, so the point count says
    nothing about which seeds are present -- each seed id is checked instead.
    force=True re-embeds and upserts every seed.
    """
    client = client or get_qdrant_client()
    name = collection_name()

    with open(seed_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=embedding_dim(), distance=Distance.COSINE),
        )

    ids = [seed_point_id(p["nl"]) for p in pairs]
    if force:
        missing = list(range(len(pairs)))
    else:
        present = {str(point.id) for point in client.retrieve(collection_name=name, ids=ids,
                                                               with_payload=False, with_vectors=False)}
        missing = [i for i, point_id in enumerate(ids) if point_id not in present]
    if not missing:
        return 0

    embeddings = embed([pairs[i]["nl"] for i in missing])
    points = [PointStruct(id=ids[i], vector=vector, payload={"nl": pairs[i]["nl"], "sql": pairs[i]["sql"]})
              for i, vector in zip(missing, embeddings)]
    client.upsert(collection_name=name, points=points)
    return len(points)


if __name__ == "__main__":
    _client = get_qdrant_client()
    print(f"Upserted {warm_cache(client=_client)} new seed pairs.")
    _client.close()
