import numpy as np
import pytest
import shap

from src import config as C
from src.evaluate_models import rank_classes, top_k_accuracy
from src.explainability import explain_prediction, plain_language
from src.prediction import CropRecommender, ModelNotAvailableError, format_probability

VALUES = {"N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82, "ph": 6.5, "rainfall": 203}


@pytest.fixture(scope="module")
def rec():
    return CropRecommender.load()


def test_top3_output_shape_and_validity(rec):
    out = rec.recommend(VALUES)["top_k"]
    assert [t["rank"] for t in out] == [1, 2, 3]
    assert len({t["crop"] for t in out}) == 3 and all(t["crop"] in rec.classes for t in out)
    assert all(0 <= t["probability"] <= 1 for t in out)
    # rank 1 has the highest calibrated probability; ranks 2-3 may be ordered by the uncalibrated model when tied at 0.1% resolution
    assert out[0]["probability"] >= max(out[1]["probability"], out[2]["probability"])


def test_probabilities_sum_to_one(rec):
    X, _ = rec.validate(VALUES)
    p, _ = rec.predict_proba(X)
    assert p.shape == (1, 22) and abs(p.sum() - 1) < 1e-6


def test_prediction_is_deterministic(rec):
    assert rec.recommend(VALUES)["top_k"] == rec.recommend(VALUES)["top_k"]


def test_training_row_prediction_is_sensible(rec):
    """A textbook rice-like row should have rice in the top-3 (sanity, not an accuracy claim)."""
    assert "rice" in [t["crop"] for t in rec.recommend(VALUES)["top_k"]]


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(ModelNotAvailableError, match="train_models"):
        CropRecommender.load(tmp_path / "x.joblib", tmp_path / "y.json")


def test_corrupt_model_gives_clear_error(tmp_path):
    (tmp_path / "m.joblib").write_bytes(b"not a model")
    (tmp_path / "m.json").write_text("{}")
    with pytest.raises(ModelNotAvailableError):
        CropRecommender.load(tmp_path / "m.joblib", tmp_path / "m.json")


def test_top_k_accuracy_definition():
    p = np.array([[0.5, 0.3, 0.1, 0.1], [0.1, 0.2, 0.3, 0.4]])
    assert top_k_accuracy(np.array([1, 0]), p, k=3) == 0.5      # true=1 in top3 of row0; true=0 is rank 4 in row1


def test_ties_are_broken_by_secondary_probabilities_not_index():
    p = np.array([[0.0, 0.0, 1.0]]); base = np.array([[0.1, 0.3, 0.6]])
    assert list(rank_classes(p, base)[0]) == [2, 1, 0]


def test_format_probability():
    assert format_probability(0.9999) == ">99.9%" and format_probability(1e-9) == "<0.1%" and format_probability(0.5) == "50.0%"


def test_shap_explanation_is_additive_and_sorted(rec):
    X, _ = rec.validate(VALUES)
    crop = rec.predict_top_k(X)[0]["crop"]
    ex = explain_prediction(rec.bundle, X, [crop])[crop]
    base_p = rec.predict_proba(X)[1][0, rec.classes.index(crop)]
    assert abs(ex["expected_value"] + sum(c["shap_value"] for c in ex["contributions"]) - base_p) < 1e-3
    mags = [abs(c["shap_value"]) for c in ex["contributions"]]
    assert mags == sorted(mags, reverse=True) and len(mags) == 7
    assert plain_language(crop, ex["contributions"])


def test_rank_all_lists_every_crop_consistently_with_top3(rec):
    res = rec.recommend(VALUES)
    ranked = res["all_ranked"]
    assert [r["rank"] for r in ranked] == list(range(1, len(rec.classes) + 1))
    assert {r["crop"] for r in ranked} == set(rec.classes) and len(ranked) == 22
    assert [r["crop"] for r in ranked[:3]] == [t["crop"] for t in res["top_k"]]
    assert abs(sum(r["probability"] for r in ranked) - 1) < 1e-6
