import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
    "state",
    "top 10 customers",
]

for query in test_queries:

    print("=" * 70)

    print("QUERY :", query)

    tokens = []

    for word in query.split():

        tokens.append({"text": word, "lemma": word.lower()})

    result = linker.link_schema(tokens)

    for token, match in result.items():

        print()

        print("TOKEN :", token)

        print("Table  :", match["table"])
        print("Column :", match["column"])
        print("Score  :", match["score"])
        print("Source :", match["source"])
