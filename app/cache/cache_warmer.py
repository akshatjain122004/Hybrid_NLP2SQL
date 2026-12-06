import json
import logging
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


def warm_cache(client: QdrantClient = None, seed_path: Path = SEED_PATH, force: bool = False) -> int:
    client = client or get_qdrant_client()
    name = collection_name()

    with open(seed_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    if not force and client.collection_exists(name):
        existing_count = client.count(collection_name=name).count
        if existing_count >= len(pairs):
            return existing_count  # already warmed from a previous run -- skip re-embedding

    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=embedding_dim(), distance=Distance.COSINE),
        )

    embeddings = embed([p["nl"] for p in pairs])
    points = [PointStruct(id=i, vector=embeddings[i], payload=pairs[i]) for i in range(len(pairs))]
    client.upsert(collection_name=name, points=points)
    return len(points)


if __name__ == "__main__":
    _client = get_qdrant_client()
    print(f"Warmed cache with {warm_cache(client=_client)} seed pairs.")
    _client.close()
