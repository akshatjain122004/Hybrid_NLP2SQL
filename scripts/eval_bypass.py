"""Offline LLM-bypass eval: python scripts/eval_bypass.py [--no-cache]. Writes data/eval/last_run.json."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import logging

from app.cache.cache_warmer import warm_cache
from app.cache.vector_store import get_cache_store
from app.eval.bypass import PROBE_PATH, RecordingLLM, load_probes, run_eval
from app.router.langgraph_router import build_router

LAST_RUN = PROBE_PATH.parent / "last_run.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-cache", action="store_true", help="skip the semantic cache (compiler only)")
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    llm = RecordingLLM()
    router = build_router(llm_client=llm)
    cache = None
    if not args.no_cache:
        cache = get_cache_store(":memory:")  # seeds only, reproducible, never touches the DB cache
        warm_cache(client=cache)

    report = run_eval(load_probes(), router, cache)
    report["llm_calls"] = llm.calls

    print(f"\n{'category':<15}{'bypassed':>10}{'total':>8}")
    for cat, c in report["by_category"].items():
        print(f"{cat:<15}{c['bypassed']:>10}{c['total']:>8}")
    print(f"\nby source:      {report['by_source']}")
    print(f"LLM calls:      {llm.calls}")
    print(f"bypass rate:    {report['bypass_rate']:.2%}  (target >= 80%)")
    print(f"table accuracy: {report['table_accuracy']:.2%}  (target >= 90%)")
    print(f"\nfailures ({len(report['failures'])}):")
    for f in report["failures"]:
        print(f"  [{f['category']}] {f['q']!r} -> {f['source']}: {f['reason']}"
              + (f"\n      {f['sql']}" if f["sql"] else ""))

    LAST_RUN.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {LAST_RUN.relative_to(Path.cwd()) if LAST_RUN.is_relative_to(Path.cwd()) else LAST_RUN}")
    if cache is not None:
        cache.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
