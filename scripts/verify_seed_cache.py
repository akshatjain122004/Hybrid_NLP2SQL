"""Runs every seed SQL on the read-only DB role. Exit 1 if any fails. Needs READONLY_DATABASE_URL."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import logging

from app.cache.cache_warmer import SEED_PATH
from app.db.executor import execute_query, get_readonly_engine


def main() -> int:
    logging.disable(logging.WARNING)
    pairs = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    engine = get_readonly_engine()
    failed, empty = [], []
    for pair in pairs:
        # LIMIT 1 wrapper: the query still plans and executes, but Postgres stops after the
        # first row instead of shipping e.g. all 100k orders to the client.
        probe_sql = f"SELECT * FROM ({pair['sql'].rstrip().rstrip(';')}) AS seed_check LIMIT 1"
        result = execute_query(probe_sql, engine=engine, max_rows=1)
        if not result["success"]:
            failed.append((pair["nl"], result["error"]))
        elif result["row_count"] == 0:
            empty.append(pair["nl"])

    print(f"{len(pairs) - len(failed)}/{len(pairs)} seed SQLs ran on the read-only role")
    if empty:
        print(f"{len(empty)} returned 0 rows (valid SQL; check the data covers them):")
        for nl in empty:
            print(f"  - {nl}")
    for nl, error in failed:
        print(f"FAILED {nl!r}: {error}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
