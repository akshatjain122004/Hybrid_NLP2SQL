from typing import TypedDict, Optional

from langgraph.graph import StateGraph, END

from app.pipeline.normalizer import QueryNormalizer
from app.pipeline.write_intent import is_write_request
from app.pipeline.categorical_values import known_values_by_column_name
from app.pipeline.tokenizer import QueryTokenizer
from app.pipeline.schema_linker import SchemaLinker, to_schema_links
from app.pipeline.intent_classifier import classify_intent
from app.pipeline.entity_extractor import extract_entities
from app.pipeline.template_engine import compile_via_template
from app.pipeline.query_rules import (
    LINE_REVENUE, display_columns, drop_aggregate_words, drop_value_words, find_categorical_filters,
    ground_links, hint_table, hinted_order_column, measure_column, refine_intent, resolve_group_column,
)
from app.pipeline.ir_builder import build_ir
from app.pipeline.sql_compiler import compile_sql
from app.router.confidence_scorer import score_confidence
from app.llm.fallback_handler import call_llm_fallback
from app.db.schema_graph import build_schema_graph

HIGH_THRESHOLD = 0.75

UNSUPPORTED_MESSAGE = ("This system can only answer questions about existing data -- "
                       "it can't generate, insert, or modify records.")

def _find_categorical_column(proper_noun: str, schema_links: dict, schema: dict):
    """
    Matches a proper noun (e.g. "India") against the real values in
    schema/categorical_values.json -- pooled by column name, so a country known from
    suppliers.country also grounds customers.country -- then picks that column on a
    schema-linked table. Returns (column, value) or None.
    """
    lowered = proper_noun.lower()
    for column_name, known_values in known_values_by_column_name().items():
        if lowered in known_values:
            for table in schema_links:
                if column_name in schema["tables"].get(table, {}).get("columns", {}):
                    return f"{table}.{column_name}", proper_noun
    return None

class PipelineState(TypedDict, total=False):
    raw_query: str
    schema_links: dict
    intent: str
    intent_confidence: float
    entities: dict
    confidence: float
    signals: dict
    sql: Optional[str]
    source: str
    error: Optional[str]
    _linked: dict
    tokens: Optional[dict]
    write_request: bool


def _find_date_column(schema_links: dict, schema: dict) -> Optional[str]:
    for table in schema_links:
        for col, dtype in schema["tables"].get(table, {}).get("columns", {}).items():
            if dtype == "timestamp":
                return f"{table}.{col}"
    return None


NUMERIC_TYPES = ("decimal", "int")


def pick_order_column(schema_links: dict, schema: dict) -> Optional[str]:
    """First linked numeric column that isn't a key ("top 5 products by price" -> products.price)."""
    for table, cols in schema_links.items():
        types = schema["tables"].get(table, {}).get("columns", {})
        for col in cols:
            if types.get(col) in NUMERIC_TYPES and not col.endswith("_id"):
                return f"{table}.{col}"
    return None


def translate_entities(intent: str, raw_entities: dict, schema_links: dict, schema: dict,
                       categorical_filters: Optional[list] = None, group_column: Optional[str] = None) -> dict:
    entities = {}
    where = []

    if raw_entities.get("date_range"):
        date_col = _find_date_column(schema_links, schema)
        if date_col:
            where.append({"column": date_col, "operator": "BETWEEN", "value": raw_entities["date_range"]})

    for f in categorical_filters or []:
        where.append({"column": f["column"], "operator": "=", "value": f["value"]})
    for proper_noun in raw_entities.get("proper_nouns", []):
        match = _find_categorical_column(proper_noun, schema_links, schema)
        if match and all(w["column"] != match[0] for w in where):
            where.append({"column": match[0], "operator": "=", "value": match[1]})

    comparisons = raw_entities.get("comparisons", [])
    if comparisons:
        column = measure_column(schema_links, schema)
        if column:
            where.extend({"column": column, "operator": op, "value": value} for op, value in comparisons)

    if where:
        entities["where"] = where

    if intent == "top_n":
        compared = {v for _, v in comparisons}
        limits = [n for n in raw_entities.get("numbers", []) if n not in compared]
        if limits:
            entities["limit"] = limits[0]
        hint = raw_entities.get("order_hint")
        hinted = hinted_order_column(hint, schema_links, schema)
        order_col = hinted or pick_order_column(schema_links, schema)
        if order_col:
            entities["order_by"] = order_col
        entities["order_dir"] = hint[1] if hinted else (raw_entities.get("order_dir") or "DESC")
        subject = next(iter(schema_links), None)
        if not order_col and subject and len(schema_links) > 1:
            # "top 3 categories by number of products": rank the subject by its related rows
            entities["group_by"] = display_columns(subject)
            entities["aggregation"] = "COUNT"
            entities["aggregation_column"] = "*"
        elif order_col and subject and order_col.split(".")[0] != subject:
            # "top 10 customers by spending": rank the subject by an aggregate of the related table
            agg = "COUNT" if raw_entities.get("aggregation") == "COUNT" else "SUM"
            entities["group_by"] = display_columns(subject)
            entities["aggregation"] = agg
            entities["aggregation_column"] = "*" if agg == "COUNT" else order_col

    elif intent == "aggregation" and raw_entities.get("aggregation"):
        agg = raw_entities["aggregation"]
        entities["aggregation"] = agg
        column = "*" if agg == "COUNT" else measure_column(schema_links, schema)
        if column:
            entities["aggregation_column"] = column

    elif intent in ("group_by", "comparison") and group_column:
        agg = raw_entities.get("aggregation") or "COUNT"
        entities["group_by"] = [group_column]
        entities["aggregation"] = agg
        column = "*" if agg == "COUNT" else measure_column(schema_links, schema, exclude=group_column)
        if column:
            entities["aggregation_column"] = column

    return entities


def _use_line_revenue(entities: dict, schema_links: dict) -> dict:
    """Sales per category/product come from order_items, not from repeated order totals."""
    group_table = entities["group_by"][0].split(".")[0]
    if (entities.get("aggregation") == "SUM" and entities.get("aggregation_column") == "orders.total_amount"
            and group_table in ("categories", "products")):
        entities["aggregation_column"] = LINE_REVENUE
        keep = {w["column"].split(".")[0] for w in entities.get("where", [])}
        links = {t: c for t, c in schema_links.items() if t != "orders" or "orders" in keep}
        for table in (group_table, "products", "order_items"):
            links.setdefault(table, [])
        return links
    return schema_links


def _build_deps():
    return {
        "normalizer": QueryNormalizer(),
        "tokenizer": QueryTokenizer(),
        "linker": SchemaLinker(),
        "graph": build_schema_graph(),
    }


def preprocess_node(state, deps):
    raw = state["raw_query"]
    schema = deps["linker"].schema
    normalized = deps["normalizer"].normalize(raw)
    tokens = deps["tokenizer"].tokenize(normalized)
    linked = drop_aggregate_words(ground_links(deps["linker"].link_schema(tokens), schema), schema)
    schema_links = to_schema_links(linked)

    filters = find_categorical_filters(normalized, schema_links, schema)
    if filters:
        linked = drop_value_words(linked, filters)
        schema_links = to_schema_links(linked)
        for f in filters:
            schema_links.setdefault(f["column"].split(".")[0], [])

    raw_entities = extract_entities(raw)
    group_column = (resolve_group_column(normalized, schema_links, schema, deps["linker"])
                    if raw_entities.get("aggregation") and schema_links else None)
    intent_result = classify_intent(raw)
    intent, intent_confidence = refine_intent(intent_result["intent"], intent_result["confidence"],
                                              raw_entities, normalized, bool(filters), group_column,
                                              schema_links)
    if intent == "group_by" and group_column:
        schema_links.setdefault(group_column.split(".")[0], [])
    if intent == "top_n":
        extra = hint_table(raw_entities.get("order_hint"), schema_links, schema)
        if extra:
            schema_links.setdefault(extra, [])

    entities = translate_entities(intent, raw_entities, schema_links, schema,
                                  categorical_filters=filters, group_column=group_column)
    if intent == "group_by" and entities.get("group_by"):
        schema_links = _use_line_revenue(entities, schema_links)
    if intent in ("filter", "lookup") and entities.get("where"):
        # the filter column is a condition, not what the user asked to see
        filtered = {w["column"] for w in entities["where"]}
        schema_links = {t: [c for c in cols if f"{t}.{c}" not in filtered] for t, cols in schema_links.items()}

    return {
        **state,
        "schema_links": schema_links,
        "intent": intent,
        "intent_confidence": intent_confidence,
        "entities": entities,
        "_linked": linked,
    }


def write_guard_node(state, deps):
    raw = state["raw_query"]
    normalized = deps["normalizer"].normalize(raw)
    return {**state, "write_request": is_write_request(normalized) or is_write_request(raw)}


def write_gate(state):
    return "write" if state.get("write_request") else "read"


def unsupported_node(state):
    return {**state, "sql": None, "source": "unsupported", "tokens": None, "error": UNSUPPORTED_MESSAGE}


def safety_gate(state):
    return "unsafe" if not state["schema_links"] else "continue"


def compile_node(state, deps):
    intent, schema_links, entities = state["intent"], state["schema_links"], state["entities"]

    sql = compile_via_template(intent, entities, schema_links)
    ir = None
    if sql is None:
        ir = build_ir(intent, entities, schema_links, deps["graph"])
        sql = compile_sql(ir)

    confidence, signals = score_confidence(state["intent_confidence"], state["_linked"], entities, intent, ir,
                                           template_used=(ir is None))
    return {**state, "sql": sql, "confidence": confidence, "signals": signals}


def confidence_gate(state):
    return "high" if state["confidence"] >= HIGH_THRESHOLD else "low"


def finalize_high(state):
    return {**state, "source": "compiled", "error": None}


def fallback_node(state, deps, llm_client=None):
    result = call_llm_fallback(state["raw_query"], state["schema_links"], state["intent"],
                                state["entities"], client=llm_client)
    if result["error"]:
        return {**state, "sql": None, "source": "llm_unavailable", "tokens": None, "error": result["error"]}

    sql, tokens = result["sql"], result["tokens"]
    if sql.strip() == "NOT_SUPPORTED":
        return {**state, "sql": None, "source": "unsupported", "tokens": tokens,
                "error": UNSUPPORTED_MESSAGE}
    return {**state, "sql": sql, "source": "llm_fallback", "tokens": tokens, "error": None}


def reject_node(state):
    return {**state, "sql": None, "source": "rejected",
            "error": "No schema tables could be confidently linked -- rejected before compilation"}


def build_router(deps=None, llm_client=None):
    deps = deps or _build_deps()
    graph = StateGraph(PipelineState)

    graph.add_node("write_guard", lambda s: write_guard_node(s, deps))
    graph.add_node("unsupported", unsupported_node)
    graph.add_node("preprocess", lambda s: preprocess_node(s, deps))
    graph.add_node("compile", lambda s: compile_node(s, deps))
    graph.add_node("finalize_high", finalize_high)
    graph.add_node("fallback", lambda s: fallback_node(s, deps, llm_client))
    graph.add_node("reject", reject_node)

    graph.set_entry_point("write_guard")
    graph.add_conditional_edges("write_guard", write_gate, {"write": "unsupported", "read": "preprocess"})
    graph.add_conditional_edges("preprocess", safety_gate, {"unsafe": "reject", "continue": "compile"})
    graph.add_conditional_edges("compile", confidence_gate, {"high": "finalize_high", "low": "fallback"})
    graph.add_edge("finalize_high", END)
    graph.add_edge("fallback", END)
    graph.add_edge("reject", END)
    graph.add_edge("unsupported", END)

    return graph.compile()


def run_query(text: str, compiled_graph=None) -> dict:
    compiled_graph = compiled_graph or build_router()
    return compiled_graph.invoke({"raw_query": text})