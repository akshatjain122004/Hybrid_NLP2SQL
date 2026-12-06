import pytest

from app.pipeline.write_intent import is_write_request
from app.router.langgraph_router import UNSUPPORTED_MESSAGE


# --- Task 7: write requests are rejected, not rewritten to SELECT --------------------

@pytest.mark.parametrize("query", [
    "delete all customers",
    "can you please delete customers",
    "update the price of products",
    "drop table orders",
    "remove product 5",
    "insert a new customer named Bob",
])
def test_write_requests_are_unsupported(offline_router, query):
    result = offline_router.invoke({"raw_query": query})
    assert result["source"] == "unsupported"
    assert result["sql"] is None
    assert result["error"] == UNSUPPORTED_MESSAGE


@pytest.mark.parametrize("query", ["show deleted orders", "orders created this year"])
def test_read_questions_mentioning_write_words_are_answered(offline_router, query):
    assert offline_router.invoke({"raw_query": query})["source"] != "unsupported"


def test_is_write_request_needs_leading_verb():
    assert is_write_request("removed items list") is False
    assert is_write_request("list products to update") is False
    assert is_write_request("please delete all orders") is True
    assert is_write_request("Delete all orders") is True
