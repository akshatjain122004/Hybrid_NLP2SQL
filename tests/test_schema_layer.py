from app.pipeline.schema_linker import SchemaLinker

linker = SchemaLinker()

test_queries = [

    "show all customers",

    "top 10 products",

    "highest revenue",

    "supplier country",

    "average product price",

    "employee department",

    "customer city",

    "payment status",

    "orders last month",

    "quantity sold",

    "product rating",

    "vendor",

    "buyer",

    "staff",

    "goods",

    "inventory",

    "income",

    "telephone",

    "mail",

    "state"

]

for query in test_queries:

    print("=" * 70)

    print("QUERY :", query)

    tokens = []

    for word in query.split():

        tokens.append({

            "text": word,

            "lemma": word.lower()

        })

    result = linker.link_schema(tokens)

    for token, matches in result.items():

        print(f"\nTOKEN : {token}")

        for match in matches:

            print(match)

# --- Task 8: grounding (stop words, short-token fuzz, CWD-independent paths) -----------

import pytest

from app.pipeline.normalizer import QueryNormalizer
from app.pipeline.schema_linker import to_schema_links
from app.pipeline.tokenizer import QueryTokenizer


@pytest.fixture(scope="module")
def link():
    normalizer, tokenizer, schema_linker = QueryNormalizer(), QueryTokenizer(), SchemaLinker()

    def _link(text):
        return to_schema_links(schema_linker.link_schema(tokenizer.tokenize(normalizer.normalize(text))))
    return _link


def test_linker_ignores_stopword_in(link):
    links = link("list customers in india")
    assert "customers" in links
    assert "products" not in links


def test_linker_ignores_stopword_by(link):
    assert "products" in link("top 5 products by price")
    assert set(link("top 5 products by price")) == {"products"}


def test_linker_still_links_synonyms_and_columns(link):
    assert link("customer city") == {"customers": ["city"]}
    assert "employees" in link("employee department")


def test_linker_cwd_independent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert SchemaLinker().schema["tables"]


def test_router_list_customers_in_india(offline_router):
    result = offline_router.invoke({"raw_query": "list customers in india"})
    assert result["sql"] is not None
    assert "products" not in result["sql"]
    assert "customers.country" in result["sql"]
