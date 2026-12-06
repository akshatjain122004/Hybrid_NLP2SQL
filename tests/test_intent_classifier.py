"""The runtime classifier is numpy-only; scikit-learn is a dev/training dependency."""
import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _export_module():
    spec = importlib.util.spec_from_file_location("export_intent_model", ROOT / "scripts" / "export_intent_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _texts():
    with open(ROOT / "data" / "training" / "intent_dataset.csv", encoding="utf-8") as f:
        texts = [row[0] for row in csv.reader(f)][1:]
    probes = json.loads((ROOT / "data" / "eval" / "probe_queries.json").read_text(encoding="utf-8"))
    return texts + [p["q"] for p in probes] + ["", "x", "TOP 5 Products!!", "how many ORDERS per status?"]


def test_numpy_classifier_matches_sklearn():
    pytest.importorskip("sklearn")
    import joblib
    from app.pipeline.intent_classifier import classify_intent

    pipeline = joblib.load(ROOT / "models" / "intent_classifier.pkl")
    encoder = joblib.load(ROOT / "models" / "label_encoder.pkl")
    texts = _texts()
    assert len(texts) > 100
    probas = pipeline.predict_proba(texts)
    for text, proba in zip(texts, probas):
        expected_intent = encoder.inverse_transform([pipeline.classes_[proba.argmax()]])[0]
        result = classify_intent(text)
        assert result["intent"] == expected_intent, text
        assert result["confidence"] == pytest.approx(float(proba.max()), abs=1e-9), text


def test_exported_model_is_current():
    """Retraining rewrites the .pkl; the JSON the app loads must be re-exported with it."""
    pytest.importorskip("sklearn")
    module = _export_module()
    on_disk = json.loads((ROOT / "models" / "intent_classifier.json").read_text(encoding="utf-8"))
    assert module.build_export() == on_disk


def test_runtime_never_imports_sklearn():
    code = ("import sys; from app.pipeline.intent_classifier import classify_intent; "
            "classify_intent('how many orders are there'); "
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('sklearn', 'scipy', 'joblib')); "
            "print(bad); sys.exit(1 if bad else 0)")
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
