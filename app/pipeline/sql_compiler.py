from app.pipeline.ir_builder import IR


def format_value(value):
    if isinstance(value, str):
        escaped = value.replace("'", "''")
        return f"'{escaped}'"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(format_value(v) for v in value) + ")"
    return f"'{value}'"


def render_condition(column: str, operator: str, value) -> str:
    """
    The one place a WHERE condition becomes SQL (compiler and templates both use it).
    String equality is case-insensitive by design: the data is mixed-case ('Shipped',
    'Customer Support') while user values arrive in any case.
    """
    op = operator.upper()
    if op == "BETWEEN":
        lo, hi = value
        return f"{column} BETWEEN {format_value(lo)} AND {format_value(hi)}"
    if op == "IN":
        return f"{column} IN {format_value(value)}"
    if op in ("=", "!=") and isinstance(value, str):
        return f"LOWER({column}) {op} LOWER({format_value(value)})"
    return f"{column} {operator} {format_value(value)}"


def compile_sql(ir: IR) -> str:
    if not ir.select:
        raise ValueError("IR has no SELECT columns")
    if not ir.from_:
        raise ValueError("IR has no FROM table")

    parts = [f"SELECT {', '.join(ir.select)}", f"FROM {ir.from_}"]

    for join in ir.joins:
        parts.append(f"JOIN {join['table']} ON {join['on']}")

    if ir.where:
        clauses = [render_condition(f"{cond.table}.{cond.column}", cond.operator, cond.value)
                   for cond in ir.where]
        parts.append("WHERE " + " AND ".join(clauses))

    if ir.group_by:
        parts.append(f"GROUP BY {', '.join(ir.group_by)}")

    if ir.order_by:
        parts.append(f"ORDER BY {ir.order_by} {ir.order_dir}")

    if ir.limit:
        parts.append(f"LIMIT {ir.limit}")

    return "\n".join(parts) + ";"
