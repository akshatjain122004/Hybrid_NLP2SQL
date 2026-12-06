"""
SQL safety guard: the query must be exactly one read-only SELECT (or UNION/INTERSECT/EXCEPT
of SELECTs). Checked on the parsed AST, not on raw text, so keywords inside string literals
('Drop Shipping Kit') are fine while SELECT ... INTO, DML hidden in a CTE, and server-side
functions that sleep, kill backends, read files or change settings are rejected.

This is one layer of several: the query also runs on a read-only role inside a READ ONLY
transaction (app/db/executor.py).
"""
import sqlglot
from sqlglot import exp

DANGEROUS_FUNCTIONS = frozenset({
    "pg_sleep", "pg_terminate_backend", "pg_cancel_backend", "pg_read_file",
    "pg_read_binary_file", "pg_ls_dir", "lo_import", "lo_export", "dblink",
    "dblink_exec", "set_config", "pg_reload_conf",
})

_FORBIDDEN_NODES = tuple(
    cls for cls in (
        getattr(exp, name, None)
        for name in ("Into", "Insert", "Update", "Delete", "Create", "Drop", "Alter",
                     "Command", "Merge", "Copy", "TruncateTable", "Grant")
    ) if cls is not None
)

_ALLOWED_ROOTS = (exp.Select, exp.SetOperation)


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    return node.sql_name().lower()


def check_safety(sql: str, dialect: str = "postgres") -> dict:
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=dialect) if s is not None]
    except Exception as e:
        return {"safe": False, "reason": f"unparseable: {e}"}

    if len(statements) != 1:
        return {"safe": False, "reason": "multiple statements are not allowed"}

    root = statements[0]
    if not isinstance(root, _ALLOWED_ROOTS):
        return {"safe": False, "reason": f"only SELECT statements allowed, got {type(root).__name__}"}

    for node in root.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            return {"safe": False, "reason": f"forbidden construct: {type(node).__name__.upper()}"}
        if isinstance(node, exp.Func) and _function_name(node) in DANGEROUS_FUNCTIONS:
            return {"safe": False, "reason": f"forbidden function: {_function_name(node)}"}

    return {"safe": True, "reason": None}
