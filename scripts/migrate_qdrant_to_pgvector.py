"""
One-off: copies the semantic cache -- seeds AND rows learned from LLM answers -- from Qdrant
(Qdrant Cloud, or a local embedded folder) into the pgvector table in Postgres. Vectors are
copied as they are, so nothing is re-embedded. Ids are preserved, so re-running is safe.

    python scripts/migrate_qdrant_to_pgvector.py                         # QDRANT_URL/KEY from .env
    python scripts/migrate_qdrant_to_pgvector.py --from-path .qdrant_data

Needs qdrant-client (requirements-dev.txt); the app itself no longer depends on it.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import os

from dotenv import load_dotenv

from app.cache.cache_warmer import seed_point_id
from app.config import PROJECT_ROOT

BATCH = 256


def migrate(src, dst, collection: str) -> int:
    """src: a QdrantClient; dst: a cache store (app.cache.vector_store). Returns rows copied."""
    if not src.collection_exists(collection):
        raise ValueError(f"source has no collection {collection!r}")
    copied, offset = 0, None
    while True:
        points, offset = src.scroll(collection_name=collection, limit=BATCH, offset=offset,
                                    with_payload=True, with_vectors=True)
        rows = []
        for p in points:
            nl, sql = p.payload["nl"], p.payload["sql"]
            source = "seed" if str(p.id) == seed_point_id(nl) else "learned"
            rows.append({"id": str(p.id), "vector": p.vector, "nl": nl, "sql": sql, "source": source})
        dst.upsert(rows)
        copied += len(rows)
        if offset is None:
            return copied


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-url", default=os.environ.get("QDRANT_URL"), help="source Qdrant URL")
    parser.add_argument("--api-key", default=os.environ.get("QDRANT_API_KEY"))
    parser.add_argument("--from-path", help="embedded Qdrant folder (source), instead of a URL")
    parser.add_argument("--collection", default=os.environ.get("QDRANT_COLLECTION") or "nl_sql_cache")
    args = parser.parse_args()

    from qdrant_client import QdrantClient
    from app.cache.vector_store import PgVectorStore
    from app.db.executor import get_engine

    if args.from_path:
        path = Path(args.from_path)
        src = QdrantClient(path=str(path if path.is_absolute() else PROJECT_ROOT / path))
    elif args.from_url:
        src = QdrantClient(url=args.from_url, api_key=args.api_key, timeout=30)
    else:
        parser.error("no source: pass --from-path, --from-url, or set QDRANT_URL in .env")

    dst = PgVectorStore(get_engine())
    try:
        copied = migrate(src, dst, args.collection)
        src_count = src.count(args.collection).count
    finally:
        src.close()
    dst_count = dst.count()
    print(f"copied {copied} rows; Qdrant has {src_count}, pgvector table has {dst_count}")
    return 0 if dst_count >= src_count else 1


if __name__ == "__main__":
    sys.exit(main())
