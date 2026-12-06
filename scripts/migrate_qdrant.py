"""
Copies the semantic cache -- seeds AND points learned from LLM answers -- from one Qdrant to
another, usually the local embedded folder to Qdrant Cloud. Ids are preserved, so re-running
is safe (upsert, no duplicates).

Stop uvicorn first: embedded Qdrant allows one process per folder.

    python scripts/migrate_qdrant.py --from-path .qdrant_data            # target: QDRANT_URL/KEY from .env
    python scripts/migrate_qdrant.py --from-path .qdrant_data --to-url https://...cloud.qdrant.io
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from app.config import PROJECT_ROOT, get_settings

BATCH = 256


def migrate(src: QdrantClient, dst: QdrantClient, collection: str) -> int:
    """Returns the number of points copied. Creates the destination collection if missing."""
    if not src.collection_exists(collection):
        raise ValueError(f"source has no collection {collection!r}")
    if not dst.collection_exists(collection):
        vectors = src.get_collection(collection).config.params.vectors
        dst.create_collection(collection_name=collection, vectors_config=vectors)

    copied, offset = 0, None
    while True:
        points, offset = src.scroll(collection_name=collection, limit=BATCH, offset=offset,
                                    with_payload=True, with_vectors=True)
        if points:
            dst.upsert(collection_name=collection,
                       points=[PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points])
            copied += len(points)
        if offset is None:
            return copied


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-path", default=".qdrant_data", help="embedded Qdrant folder (source)")
    parser.add_argument("--to-url", default=settings.qdrant_url, help="target Qdrant URL (default: QDRANT_URL)")
    parser.add_argument("--api-key", default=settings.qdrant_api_key, help="target API key (default: QDRANT_API_KEY)")
    parser.add_argument("--collection", default=settings.qdrant_collection)
    args = parser.parse_args()

    if not args.to_url:
        parser.error("no target: pass --to-url or set QDRANT_URL in .env")
    source_path = Path(args.from_path)
    source_path = source_path if source_path.is_absolute() else PROJECT_ROOT / source_path

    src = QdrantClient(path=str(source_path))
    dst = QdrantClient(url=args.to_url, api_key=args.api_key, timeout=30)
    try:
        copied = migrate(src, dst, args.collection)
        src_count = src.count(args.collection).count
        dst_count = dst.count(args.collection).count
    finally:
        src.close()
        dst.close()

    print(f"copied {copied} points; source has {src_count}, target has {dst_count}")
    return 0 if dst_count >= src_count else 1


if __name__ == "__main__":
    sys.exit(main())
