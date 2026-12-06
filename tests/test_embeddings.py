import math

from app.cache.embeddings import embed, embed_one, embedding_dim


def _cos(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def test_dim():
    assert embedding_dim() == 384
    assert len(embed_one("x")) == 384


def test_batch_matches_single():
    batch = embed(["show all customers"])
    assert len(batch) == 1 and _cos(batch[0], embed_one("show all customers")) > 0.999


def test_paraphrase_closer_than_unrelated():
    base = embed_one("show all customers")
    para = _cos(base, embed_one("show me every customer"))
    unrelated = _cos(base, embed_one("what is the weather today"))
    assert para > 0.80
    assert para > unrelated
