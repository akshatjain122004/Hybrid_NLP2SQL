"""
Intent classifier: TF-IDF (word 1-2 grams) + multinomial logistic regression, evaluated with
numpy from models/intent_classifier.json. The model is trained with scikit-learn
(notebooks/01_intent_classifier.py) and exported by scripts/export_intent_model.py;
scikit-learn and scipy are not loaded at runtime (~76 MiB less RAM).
"""
import json
import re
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "intent_classifier.json"

_model = None


def _load() -> dict:
    global _model
    if _model is None:
        raw = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        _model = {
            "labels": raw["labels"],
            "pattern": re.compile(raw["token_pattern"]),
            "ngram_range": tuple(raw["ngram_range"]),
            "vocabulary": raw["vocabulary"],
            "idf": np.asarray(raw["idf"], dtype=np.float64),
            "coef": np.asarray(raw["coef"], dtype=np.float64),
            "intercept": np.asarray(raw["intercept"], dtype=np.float64),
        }
    return _model


def _features(text: str, model: dict) -> np.ndarray:
    """Same as TfidfVectorizer(lowercase, token_pattern, ngram_range, norm='l2', smooth idf)."""
    words = model["pattern"].findall(text.lower())
    low, high = model["ngram_range"]
    counts = np.zeros(len(model["idf"]), dtype=np.float64)
    for n in range(low, high + 1):
        for i in range(len(words) - n + 1):
            index = model["vocabulary"].get(" ".join(words[i:i + n]))
            if index is not None:
                counts[index] += 1.0
    weights = counts * model["idf"]
    norm = np.linalg.norm(weights)
    return weights / norm if norm > 0 else weights


def classify_intent(text: str) -> dict:
    model = _load()
    scores = model["coef"] @ _features(text, model) + model["intercept"]
    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    best = int(probabilities.argmax())
    return {"intent": model["labels"][best], "confidence": float(probabilities[best])}
