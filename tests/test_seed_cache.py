import json

import pytest

from app.cache.cache_warmer import SEED_PATH, seed_point_id, warm_cache
from app.cache.semantic_cache import add_to_cache, check_cache
from app.cache.vector_store import get_cache_store
from app.eval.bypass import PROBE_PATH
from app.validator.safety_guard import check_safety
from app.validator.syntax_validator import validate_syntax
from app.validator.whitelist import check_whitelist

PAIRS = json.loads(SEED_PATH.read_text(encoding="utf-8"))


def test_seed_count():
    assert len(PAIRS) >= 150


def test_seed_nl_unique():
    nls = [p["nl"].lower().strip() for p in PAIRS]
    assert len(nls) == len(set(nls))


@pytest.mark.parametrize("pair", PAIRS, ids=[p["nl"] for p in PAIRS])
def test_all_seeds_pass_validators(pair):
    sql = pair["sql"]
    assert validate_syntax(sql)["valid"], validate_syntax(sql)["error"]
    assert check_safety(sql)["safe"], check_safety(sql)["reason"]
    whitelist = check_whitelist(sql)
    assert whitelist["allowed"], whitelist


@pytest.mark.parametrize("pair", PAIRS, ids=[p["nl"] for p in PAIRS])
def test_seed_text_equality_is_case_insensitive(pair):
    """Task 9 rule: a seed must never compare a text column with a bare = 'Value'."""
    import re
    for m in re.finditer(r"(\S+)\s*=\s*'[^']*'", pair["sql"]):
        assert m.group(1).upper().startswith("LOWER("), m.group(0)


def test_seeds_and_probes_do_not_overlap():
    probes = {p["q"].lower().strip() for p in json.loads(PROBE_PATH.read_text(encoding="utf-8"))}
    seeds = {p["nl"].lower().strip() for p in PAIRS}
    assert not probes & seeds


def test_seed_point_id_is_stable_and_case_insensitive():
    assert seed_point_id("Show all customers ") == seed_point_id("show all customers")
    assert seed_point_id("show all customers") != seed_point_id("show all orders")


def test_warm_adds_new_seed_after_learning(tmp_path):
    pairs = [{"nl": "show all customers", "sql": "SELECT * FROM customers;"},
             {"nl": "show all orders", "sql": "SELECT * FROM orders;"},
             {"nl": "list every supplier with their country", "sql": "SELECT supplier_name, country FROM suppliers;"}]
    first, second = tmp_path / "two.json", tmp_path / "three.json"
    first.write_text(json.dumps(pairs[:2]), encoding="utf-8")
    second.write_text(json.dumps(pairs), encoding="utf-8")

    client = get_cache_store(":memory:")
    assert warm_cache(client=client, seed_path=first) == 2
    for i in range(5):  # learned LLM answers push the row count past len(pairs)
        add_to_cache(f"learned question number {i}", "SELECT 1 FROM orders;", client=client)

    assert warm_cache(client=client, seed_path=second) == 1  # only the new seed
    assert check_cache(pairs[2]["nl"], client=client)["hit"] is True
    assert warm_cache(client=client, seed_path=second) == 0  # idempotent
    client.close()
