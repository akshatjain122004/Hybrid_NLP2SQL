"""
Real distinct values of the low-cardinality text columns (schema/categorical_values.json),
keyed "table.column". Used to turn proper nouns into WHERE filters and to tell the LLM which
values exist. Refresh the JSON when the data changes.
"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

VALUES_PATH = Path(__file__).resolve().parents[2] / "schema" / "categorical_values.json"


@lru_cache(maxsize=1)
def load_categorical_values() -> Dict[str, List[str]]:
    with open(VALUES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def known_values_by_column_name() -> Dict[str, set]:
    """{"country": {"usa", "india", ...}, ...} -- union of lowercased values of every
    "table.column" key that shares the column name."""
    merged: Dict[str, set] = {}
    for key, values in load_categorical_values().items():
        column = key.split(".", 1)[1]
        merged.setdefault(column, set()).update(v.lower() for v in values)
    return merged
