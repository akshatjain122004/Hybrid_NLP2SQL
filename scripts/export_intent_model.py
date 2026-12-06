"""
Exports models/intent_classifier.pkl (scikit-learn TF-IDF + LogisticRegression) to
models/intent_classifier.json, which app/pipeline/intent_classifier.py evaluates with numpy.
scikit-learn is only needed here and for training, not at runtime (saves ~76 MiB of RAM).
Run after every retrain: python scripts/export_intent_model.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import joblib

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
EXPORT_PATH = MODELS_DIR / "intent_classifier.json"


def build_export() -> dict:
    pipeline = joblib.load(MODELS_DIR / "intent_classifier.pkl")
    encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")
    vectorizer, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]

    # the numpy runtime implements exactly this configuration -- refuse anything else
    expected = {"analyzer": "word", "lowercase": True, "token_pattern": r"(?u)\b\w\w+\b", "ngram_range": (1, 2),
                "norm": "l2", "use_idf": True, "smooth_idf": True, "sublinear_tf": False, "binary": False,
                "stop_words": None, "strip_accents": None, "preprocessor": None, "tokenizer": None}
    actual = {k: vectorizer.get_params()[k] for k in expected}
    if actual != expected:
        raise ValueError(f"unsupported TfidfVectorizer settings: {actual}")
    if clf.coef_.shape[0] < 3:
        raise ValueError("binary LogisticRegression is not supported by the numpy runtime")

    return {
        "labels": [str(encoder.inverse_transform([c])[0]) for c in clf.classes_],
        "token_pattern": vectorizer.token_pattern,
        "ngram_range": list(vectorizer.ngram_range),
        "vocabulary": {term: int(i) for term, i in sorted(vectorizer.vocabulary_.items())},
        "idf": [float(x) for x in vectorizer.idf_],
        "coef": [[float(x) for x in row] for row in clf.coef_],
        "intercept": [float(x) for x in clf.intercept_],
    }


if __name__ == "__main__":
    EXPORT_PATH.write_text(json.dumps(build_export(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {EXPORT_PATH}")
