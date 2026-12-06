"""
Sentence embeddings for the semantic cache: fastembed (ONNX runtime), no torch.
Same model family as before (all-MiniLM-L6-v2, 384-d), at a fraction of the memory/image size.
"""
import threading
from typing import List

from app.config import get_settings

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_model = None
_lock = threading.Lock()


def _get_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from fastembed import TextEmbedding
                _model = TextEmbedding(EMBEDDING_MODEL, cache_dir=get_settings().fastembed_cache_path)
    return _model


def embed(texts: List[str]) -> List[List[float]]:
    return [vec.tolist() for vec in _get_model().embed(list(texts))]


def embed_one(text: str) -> List[float]:
    return embed([text])[0]


def embedding_dim() -> int:
    return len(embed_one("dimension probe"))
