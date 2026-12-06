"""
Detects requests to change data ("delete all customers"). They are rejected up front:
the compiler would otherwise turn them into a SELECT on the same table, which silently
answers a different question.
"""
import re

WRITE_VERBS = ("delete", "remove", "drop", "insert", "update", "modify", "truncate",
               "erase", "alter", "create", "wipe", "overwrite")

_WRITE_REQUEST = re.compile(r"^\s*(?:please\s+)?(?:" + "|".join(WRITE_VERBS) + r")\b", re.IGNORECASE)


def is_write_request(normalized_query: str) -> bool:
    """True when the (normalized) question starts with a write verb, optionally after 'please'."""
    return bool(_WRITE_REQUEST.match(normalized_query))
