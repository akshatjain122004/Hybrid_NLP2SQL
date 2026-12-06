"""
Deterministic rules that sit between the schema linker / entity extractor and the compiler.

The intent classifier and the fuzzy linker are statistical; these rules use evidence that is
unambiguous when present ("how many", "above 500", "cheapest", a known status value) so that
plain questions compile instead of going to the LLM.
"""
import re
from typing import Dict, List, Optional, Tuple

from app.pipeline.categorical_values import known_values_by_column_name
from app.pipeline.entity_extractor import DATE_HINT

# Values that are also ordinary words. They become a filter only when their column is named:
# "employees in sales department" -> department filter; "total sales by category" -> no filter.
AMBIGUOUS_VALUES = frozenset({"sales"})

# Confidence given to an intent decided by a keyword rule rather than by the classifier.
RULE_INTENT_CONFIDENCE = 0.9

# The column a table is measured by when the question names none ("orders above 1000").
DEFAULT_MEASURE = {"orders": "total_amount", "products": "price", "payments": "amount",
                   "order_items": "quantity"}

# The column that identifies a row of a table in a GROUP BY ("by category" -> category_name).
NAME_COLUMN = {"categories": "category_name", "products": "product_name", "employees": "employee_name",
               "suppliers": "supplier_name", "customers": "customer_id", "orders": "order_id",
               "payments": "payment_id", "order_items": "order_item_id"}

# Revenue per category/product must come from line items: SUM(orders.total_amount) over a
# join to order_items repeats each order's total once per line.
LINE_REVENUE = "order_items.quantity * order_items.unit_price"

# Rows shown when ranking or grouping a table: "top 10 customers by spending".
GROUP_DISPLAY = {"customers": ["customers.customer_id", "customers.first_name", "customers.last_name"]}

# A hinted order column that lives on a table the question may not name ("top selling products").
HINT_TABLE = {"quantity": "order_items"}

# Words that ask for an aggregate but that the linker also maps to a column ("total" -> total_amount).
AGGREGATE_WORDS = frozenset({"total", "sum", "count", "number", "average", "mean",
                             "max", "maximum", "min", "minimum"})

NUMERIC_TYPES = ("decimal", "int")
GROUP_CUE = re.compile(r"\b(?:by|per|each|every)\s+([a-z_]+)(?:\s+([a-z_]+))?")
TOP_BOTTOM = {"top", "bottom"}


def display_columns(table: str) -> List[str]:
    return GROUP_DISPLAY.get(table, [f"{table}.{NAME_COLUMN[table]}"])


def _columns(schema: dict, table: str) -> dict:
    return schema["tables"].get(table, {}).get("columns", {})


def _candidates(match: dict) -> list:
    return match["matches"] if "matches" in match else [match]


def mentioned_tables(linked: dict) -> List[str]:
    """Tables named by a table word ("orders", "suppliers"), in query order."""
    tables = []
    for match in linked.values():
        for cand in _candidates(match):
            if cand.get("table") and not cand.get("column") and cand["table"] not in tables:
                tables.append(cand["table"])
    return tables


def _rehome(column: str, tables: List[str], schema: dict) -> Optional[Tuple[str, str]]:
    for table in tables:
        if column in _columns(schema, table):
            return table, column
    for table in tables:  # "amount" on orders means orders.total_amount
        for col in _columns(schema, table):
            if col.endswith("_" + column):
                return table, col
    return None


def ground_links(linked: dict, schema: dict) -> dict:
    """
    The linker maps a column name to one fixed table ("country" -> customers, "amount" ->
    payments). When the question names other tables, move the column onto one of them:
    "number of suppliers per country" -> suppliers.country. Multi-table synonyms ("name")
    keep only the candidates on mentioned tables.
    """
    tables = mentioned_tables(linked)
    if not tables:
        return linked

    grounded = {}
    for word, match in linked.items():
        if "matches" in match:
            kept = [c for c in match["matches"] if c.get("table") in tables]
            grounded[word] = {**match, "matches": kept or match["matches"]}
            continue
        if match.get("column") and match.get("table") not in tables:
            moved = _rehome(match["column"], tables, schema)
            if moved:
                match = {**match, "table": moved[0], "column": moved[1]}
        grounded[word] = match
    return grounded


def drop_aggregate_words(linked: dict, schema: dict) -> dict:
    """
    "total stock of all products": "total" links orders.total_amount, but the measure is stock.
    An aggregate word's column link is dropped when another numeric column is also linked, or
    when it points at a table the question doesn't name ("total payments by status").
    """
    def numeric(match):
        return any(c.get("column") and _columns(schema, c.get("table") or "").get(c["column"]) in NUMERIC_TYPES
                   and not c["column"].endswith("_id") for c in _candidates(match))

    tables = mentioned_tables(linked)
    has_other = any(numeric(m) for w, m in linked.items() if w not in AGGREGATE_WORDS)

    def keep(word, match):
        if word not in AGGREGATE_WORDS or not numeric(match):
            return True
        if has_other:
            return False
        return not tables or all(c.get("table") in tables for c in _candidates(match))

    return {w: m for w, m in linked.items() if keep(w, m)}


def find_categorical_filters(normalized_query: str, schema_links: dict, schema: dict) -> List[dict]:
    """
    Known values (schema/categorical_values.json) found as whole words, longest first, on a
    column of a linked table: "shipped orders" -> orders.status = 'shipped'. At most one filter
    per column. Each result also carries "matched", the words it consumed.
    """
    query = normalized_query.lower()
    pairs = [(value, column) for column, values in known_values_by_column_name().items() for value in values]
    pairs.sort(key=lambda p: len(p[0]), reverse=True)

    filters, used_spans, used_columns = [], [], set()
    for value, column_name in pairs:
        m = re.search(rf"\b{re.escape(value)}\b", query)
        if not m or any(m.start() < end and start < m.end() for start, end in used_spans):
            continue
        if value in AMBIGUOUS_VALUES and not re.search(rf"\b{re.escape(column_name)}\b", query):
            continue
        table = next((t for t in schema_links if column_name in _columns(schema, t)), None)
        if table is None:
            continue
        column = f"{table}.{column_name}"
        if column in used_columns:
            continue
        used_spans.append(m.span())
        used_columns.add(column)
        filters.append({"column": column, "operator": "=", "value": m.group(0), "matched": m.group(0)})
    return filters


def drop_value_words(linked: dict, filters: List[dict]) -> dict:
    """A word used as a filter value doesn't also name a table ("sales" department != orders)."""
    words = set()
    for f in filters:
        for w in f.get("matched", "").split():
            words.update({w, w.rstrip("s")})
    return {word: match for word, match in linked.items() if word not in words}


def _table_qualified_column(table_word: str, column_word: str, schema: dict, linker) -> Optional[str]:
    """"employee department" -> employees.department: the first word names a table and the
    second is (or ends) one of that table's columns."""
    singular = table_word[:-3] + "y" if table_word.endswith("ies") else table_word.rstrip("s")
    for form in (table_word, singular):
        match = linker.link_token(form)
        if not match:
            continue
        for cand in _candidates(match):
            table = cand.get("table")
            if table and not cand.get("column"):
                home = _rehome(column_word, [table], schema)
                if home:
                    return f"{home[0]}.{home[1]}"
    return None


def resolve_group_column(normalized_query: str, schema_links: dict, schema: dict, linker) -> Optional[str]:
    """The column after "by / per / each / every": "orders by status" -> orders.status,
    "by payment method" -> payments.payment_method (two words tried as one column first)."""
    for first, second in GROUP_CUE.findall(normalized_query.lower()):
        if second:
            bigram = f"{first}_{second}"
            home = _rehome(bigram, list(schema_links), schema)
            if home and home[1] == bigram:
                return f"{home[0]}.{home[1]}"
            exact = linker.synonym_match(bigram)
            if exact and exact.get("column"):
                return f"{exact['table']}.{exact['column']}"
            # "per employee department": a table word qualifying one of its own columns
            qualified = _table_qualified_column(first, second, schema, linker)
            if qualified:
                return qualified
        for form in (first, first[:-3] + "y" if first.endswith("ies") else first.rstrip("s")):
            match = linker.link_token(form)
            if not match:
                continue
            for cand in _candidates(match):
                table, column = cand.get("table"), cand.get("column")
                if column:
                    home = _rehome(column, list(schema_links), schema) or (table, column)
                    return f"{home[0]}.{home[1]}"
                if table:
                    return f"{table}.{NAME_COLUMN[table]}"
    return None


def is_top_n(raw: dict, lower_words: set) -> bool:
    if raw.get("order_hint") and not raw.get("aggregation"):
        return True
    compared = {v for _, v in raw.get("comparisons", [])}
    limit_numbers = [n for n in raw.get("numbers", []) if n not in compared]
    return bool(limit_numbers) and (raw.get("order_dir") is not None or bool(lower_words & TOP_BOTTOM))


def refine_intent(intent: str, confidence: float, raw: dict, query: str,
                  has_filters: bool, group_column: Optional[str],
                  schema_links: Optional[dict] = None) -> Tuple[str, float]:
    """Keyword evidence overrides the classifier; without evidence its answer stands, except
    that one bare table ("show customers") is always a lookup."""
    words = set(re.findall(r"[a-z]+", query.lower()))
    schema_links = schema_links or {}
    if is_top_n(raw, words):
        decided = "top_n"
    elif raw.get("aggregation") and group_column:
        decided = "group_by"
    elif raw.get("aggregation"):
        decided = "aggregation"
    elif raw.get("comparisons") or has_filters or raw.get("date_range"):
        decided = "filter"
    elif len(schema_links) == 1 and not any(schema_links.values()) and not raw.get("numbers"):
        decided = "lookup"
    else:
        return intent, confidence
    return decided, max(confidence if decided == intent else 0.0, RULE_INTENT_CONFIDENCE)


def measure_column(schema_links: dict, schema: dict, exclude: Optional[str] = None) -> Optional[str]:
    """First linked numeric, non-key column; else the default measure of a linked table."""
    for table, cols in schema_links.items():
        types = _columns(schema, table)
        for col in cols:
            name = f"{table}.{col}"
            if name != exclude and types.get(col) in NUMERIC_TYPES and not col.endswith("_id"):
                return name
    for table in schema_links:
        if table in DEFAULT_MEASURE:
            return f"{table}.{DEFAULT_MEASURE[table]}"
    return None


def hint_table(hint: Optional[tuple], schema_links: dict, schema: dict) -> Optional[str]:
    """Table to add so a hinted column exists: "top selling products" needs order_items."""
    if not hint or hint[0] == DATE_HINT:
        return None
    if any(hint[0] in _columns(schema, t) for t in schema_links):
        return None
    return HINT_TABLE.get(hint[0])


def hinted_order_column(hint: Optional[tuple], schema_links: dict, schema: dict) -> Optional[str]:
    if not hint:
        return None
    for table in schema_links:
        types = _columns(schema, table)
        if hint[0] == DATE_HINT:
            date_col = next((c for c, t in types.items() if t == "timestamp"), None)
            if date_col:
                return f"{table}.{date_col}"
        elif hint[0] in types:
            return f"{table}.{hint[0]}"
    return None
