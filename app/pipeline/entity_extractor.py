import re
from datetime import datetime, timedelta

import spacy
from dateutil.relativedelta import relativedelta

_nlp = None

def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm")
    return _nlp

SUPERLATIVE_DESC = {"top", "highest", "most", "best", "largest", "biggest", "priciest", "latest", "newest",
                    "maximum", "max"}
SUPERLATIVE_ASC = {"bottom", "lowest", "least", "worst", "smallest", "cheapest", "oldest", "earliest",
                   "minimum", "min"}

# Aggregate keywords, checked in this order: "total number of customers" is a COUNT, not a SUM.
AGGREGATION_PATTERNS = [
    ("COUNT", r"\bhow many\b|\bcount\b|\bnumber of\b"),
    ("AVG", r"\baverage\b|\bavg\b|\bmean\b"),
    ("MAX", r"\bmaximum\b|\bmax\b"),
    ("MIN", r"\bminimum\b|\bmin\b"),
    ("SUM", r"\btotal\b|\bsum\b"),
]

# Superlatives that name the column as well as the direction ("cheapest" = price, lowest first).
# DATE_HINT means "the linked table's timestamp column".
DATE_HINT = "@date"
ORDER_HINTS = [
    (r"\b(?:most recent|latest|newest)\b", (DATE_HINT, "DESC")),
    (r"\b(?:oldest|earliest)\b", (DATE_HINT, "ASC")),
    (r"\b(?:best|top)[ -]selling\b|\bmost sold\b", ("quantity", "DESC")),
    (r"\b(?:cheapest|least expensive|lowest priced)\b", ("price", "ASC")),
    (r"\b(?:most expensive|priciest|highest priced)\b", ("price", "DESC")),
    (r"\b(?:best|highest|top)[ -]rated\b", ("rating", "DESC")),
    (r"\b(?:worst|lowest)[ -]rated\b", ("rating", "ASC")),
]

COMPARISON_PATTERN = re.compile(
    r"\b(more than|greater than|higher than|bigger than|above|over|exceeding|at least|"
    r"less than|lower than|smaller than|cheaper than|below|under|at most)\s+\$?(\d+(?:\.\d+)?)\b"
)
COMPARISON_OPS = {"at least": ">=", "at most": "<="}
LESS_WORDS = ("less than", "lower than", "smaller than", "cheaper than", "below", "under")

RELATIVE_DATE_PATTERNS = {
    "today": lambda now: (now.date(), now.date()),
    "yesterday": lambda now: ((now - timedelta(days=1)).date(),) * 2,
    "this week": lambda now: (now.date() - timedelta(days=now.weekday()), now.date()),
    "last week": lambda now: (
        now.date() - timedelta(days=now.weekday() + 7),
        now.date() - timedelta(days=now.weekday() + 1),
    ),
    "this month": lambda now: (now.date().replace(day=1), now.date()),
    "last month": lambda now: (
        now.date().replace(day=1) - relativedelta(months=1),
        now.date().replace(day=1) - timedelta(days=1),
    ),
    "this year": lambda now: (now.date().replace(month=1, day=1), now.date()),
    "last year": lambda now: (
        now.date().replace(month=1, day=1) - relativedelta(years=1),
        now.date().replace(month=1, day=1) - timedelta(days=1),
    ),
}


def extract_entities(text: str, now: datetime | None = None) -> dict:
    """
    Raw, intent-agnostic extraction. Output shape:
      numbers: list[int]        -- e.g. "top 5" -> [5]
      date_range: (str, str)|None
      date_phrase: str|None
      proper_nouns: list[str]   -- candidate WHERE filter values
      order_dir: "DESC"|"ASC"|None
      aggregation: "COUNT"|"SUM"|"AVG"|"MAX"|"MIN"|None
      order_hint: (column_name, "ASC"|"DESC")|None   -- "cheapest" -> ("price", "ASC")
      comparisons: list[(op, number)]                 -- "above 500" -> [(">", 500)]
    """
    now = now or datetime.now()
    doc = _get_nlp()(text)          # keep original case -- NER needs it
    lower = text.lower()

    entities = {
        "numbers": [int(n) for n in re.findall(r"\b\d+\b", text)],
        "date_range": None,
        "date_phrase": None,
        "proper_nouns": [],
        "order_dir": None,
        "aggregation": None,
        "order_hint": None,
        "comparisons": [],
    }

    for function, pattern in AGGREGATION_PATTERNS:
        if re.search(pattern, lower):
            entities["aggregation"] = function
            break

    for word, number in COMPARISON_PATTERN.findall(lower):
        op = COMPARISON_OPS.get(word) or ("<" if word in LESS_WORDS else ">")
        value = float(number) if "." in number else int(number)
        entities["comparisons"].append((op, value))

    # "orders with total amount above 900": "total amount" is the column, not a SUM
    if entities["comparisons"] and entities["aggregation"] == "SUM" and re.search(r"\btotal amount\b", lower) \
            and not re.search(r"\bsum\b|\btotal\b(?! amount)", lower):
        entities["aggregation"] = None

    for pattern, hint in ORDER_HINTS:
        if re.search(pattern, lower):
            entities["order_hint"] = hint
            break

    lower_tokens = {t.text.lower() for t in doc}
    if lower_tokens & SUPERLATIVE_DESC:
        entities["order_dir"] = "DESC"
    elif lower_tokens & SUPERLATIVE_ASC:
        entities["order_dir"] = "ASC"

    for phrase in sorted(RELATIVE_DATE_PATTERNS, key=len, reverse=True):
        if phrase in lower:
            start, end = RELATIVE_DATE_PATTERNS[phrase](now)
            entities["date_range"] = (str(start), str(end))
            entities["date_phrase"] = phrase
            break

    for ent in doc.ents:
        if ent.label_ in {"GPE", "ORG", "PERSON", "NORP"}:
            entities["proper_nouns"].append(ent.text)
    if not entities["proper_nouns"]:
        entities["proper_nouns"] = [t.text for t in doc if t.pos_ == "PROPN"]

    return entities