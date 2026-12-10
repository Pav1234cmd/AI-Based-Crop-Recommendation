"""Model quality: the exported champion must pass the gate on the held-out clusters, and the gate must reject bad models."""
import json

import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder

from mlops.train import evaluate, gate_check, water_classes


def _test_metrics(params, split, model_dir):
    df, tr, te, _, _ = split
    bundle = joblib.load(model_dir / "model.joblib")
    le = LabelEncoder().fit(bundle["classes"])
    proba = bundle["pipeline"].predict_proba(te[params["data"]["features"]])
    return evaluate(le.transform(te["label"]), proba, bundle["classes"], water_classes(params))


def test_champion_passes_the_quality_gate(params, split, model_dir):
    m = _test_metrics(params, split, model_dir)
    g = gate_check(m, params["gate"])
    assert g["passed"], g["checks"]


def test_model_card_is_complete_and_consistent(params, split, model_dir):
    card = json.loads((model_dir / "model_card.json").read_text(encoding="utf-8"))
    for key in ("name", "version", "run_id", "git_commit", "data_sha256", "metrics_test", "gate", "features", "classes"):
        assert key in card
    from mlops.data import data_hash
    assert card["data_sha256"] == data_hash(params)
    assert card["gate"]["passed"] is True
    m = _test_metrics(params, split, model_dir)
    assert abs(card["metrics_test"]["f1_macro"] - m["f1_macro"]) < 1e-9, "card must report the real test metric"


def test_gate_rejects_a_model_that_guesses(params):
    rng = np.random.default_rng(0)
    classes = sorted(water_classes(params))
    y = np.repeat(np.arange(len(classes)), 20)
    proba = rng.dirichlet(np.ones(len(classes)), size=len(y))
    g = gate_check(evaluate(y, proba, classes, water_classes(params)), params["gate"])
    assert not g["passed"]
    assert not g["checks"]["top3_accuracy"]["passed"]


def test_costly_error_counts_low_water_sites_sent_to_high_water_crops(params):
    water = water_classes(params)
    classes = sorted(water)
    low = classes.index("chickpea"); high = classes.index("rice")
    y = np.array([low, low, high])
    proba = np.full((3, len(classes)), 1e-3)
    proba[0, high] = proba[1, low] = proba[2, high] = 1        # one chickpea site told "rice"
    m = evaluate(y, proba / proba.sum(1, keepdims=True), classes, water)
    assert m["costly_errors"] == 1 and m["low_water_rows"] == 2 and m["costly_error_rate"] == 0.5
