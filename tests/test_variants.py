import ast
import json
from pathlib import Path

import pytest

from src import config as C
from src.data_preprocessing import InputValidationError
from src.prediction import CropRecommender, ModelNotAvailableError, RecommenderSet, choose_variant

WEATHER = {"temperature": 24.0, "humidity": 70.0, "rainfall": 120.0}
SOIL = {"N": 90, "P": 42, "K": 43, "ph": 6.5}


@pytest.fixture(scope="module")
def rset():
    return RecommenderSet.load()


@pytest.mark.parametrize("values,variant,ignored", [
    ({**WEATHER, **SOIL}, "full", []),
    ({**WEATHER, "N": 90, "P": 42, "K": 43}, "climate_npk", []),
    ({**WEATHER, "ph": 6.5}, "climate_ph", []),
    (WEATHER, "climate", []),
    ({**WEATHER, "N": 90}, "climate", ["N"]),                         # a lone N is never fed to a model
    ({**WEATHER, "N": 90, "ph": 6.5}, "climate_ph", ["N"]),
    ({**WEATHER, "N": 90, "P": 42, "ph": 6.5}, "climate_ph", ["N", "P"]),
    ({**WEATHER, "N": "", "P": None, "K": None, "ph": None}, "climate", []),
])
def test_choose_variant(values, variant, ignored):
    assert choose_variant(values) == (variant, ignored)


@pytest.mark.parametrize("missing", ["temperature", "humidity", "rainfall"])
def test_weather_is_always_required(missing):
    vals = {**WEATHER, **SOIL}; vals[missing] = None
    with pytest.raises(InputValidationError, match="Weather values are required"):
        choose_variant(vals)


def test_all_variants_trained_and_use_only_their_features(rset):
    assert set(rset.models) == set(C.VARIANTS)
    for name, rec in rset.models.items():
        assert rec.features == C.VARIANTS[name] and rec.variant == name
        assert rec.bundle["features"] == C.VARIANTS[name]


def test_weather_only_recommendation_needs_no_soil_values(rset):
    res = rset.recommend(dict(WEATHER))
    assert res["variant"] == "climate" and res["features"] == C.CLIMATE
    assert [t["rank"] for t in res["top_k"]] == [1, 2, 3] and len({t["crop"] for t in res["top_k"]}) == 3
    assert all(0 <= t["probability"] <= 1 for t in res["top_k"])
    assert list(res["input"].columns) == C.CLIMATE


def test_reported_mode_metrics_are_the_real_trained_numbers(rset):
    res = rset.recommend(dict(WEATHER))
    md = json.load(open(C.variant_paths("climate")[1]))
    sel = md["test_results_selected_calibrated"][md["calibration"]["selected_method"]]
    assert res["mode_metrics"] == {"top1": sel["accuracy"], "top3": sel["top3_accuracy"], "n_test": md["split"]["n_test"]}
    full = rset.recommend({**WEATHER, **SOIL})
    assert full["variant"] == "full"


def test_extra_soil_keys_are_ignored_not_used(rset):
    res = rset.recommend({**WEATHER, "N": 90})
    assert res["variant"] == "climate" and res["ignored"] == ["N"]
    assert "N" not in res["input"].columns


def test_invalid_values_for_used_features_are_rejected(rset):
    with pytest.raises(InputValidationError):
        rset.recommend({**WEATHER, "humidity": 150})
    with pytest.raises(InputValidationError):
        rset.recommend({**WEATHER, "ph": 20})
    with pytest.raises(InputValidationError):
        rset.recommend({**WEATHER, "N": -1, "P": 1, "K": 1})


def test_all_variants_share_the_same_leak_free_split():
    metas = [json.load(open(C.variant_paths(v)[1])) for v in C.VARIANTS]
    assert len({json.dumps(m["split"], sort_keys=True) for m in metas}) == 1
    assert metas[0]["split"]["overlap_check"] == {"shared_row_indices": 0, "identical_feature_rows_shared": 0}
    assert len({m["dataset"]["sha256"] for m in metas}) == 1


def test_variant_selection_used_training_cv_only():
    for v in C.VARIANTS:
        md = json.load(open(C.variant_paths(v)[1]))
        cv = md["cv_results"]
        best = max(cv, key=lambda m: round(cv[m]["f1_macro_mean"], 10))
        assert md["selected_model"] == best or md["selection_mode"] == "manual_override"


def test_shap_works_for_a_variant_with_fewer_features(rset):
    from src.explainability import explain_prediction
    res = rset.recommend(dict(WEATHER))
    crop = res["top_k"][0]["crop"]
    ex = explain_prediction(res["rec"].bundle, res["input"], [crop])[crop]
    assert [c["feature"] for c in ex["contributions"]] and {c["feature"] for c in ex["contributions"]} == set(C.CLIMATE)
    base_p = res["rec"].predict_proba(res["input"])[1][0, res["rec"].classes.index(crop)]
    assert abs(ex["expected_value"] + sum(c["shap_value"] for c in ex["contributions"]) - base_p) < 1e-3


def test_missing_variant_files_give_clear_error(tmp_path):
    with pytest.raises(ModelNotAvailableError, match="train_models"):
        CropRecommender.load(tmp_path / "x.joblib", tmp_path / "y.json", variant="climate")
    with pytest.raises(ModelNotAvailableError, match="Unknown model variant"):
        CropRecommender.load(variant="nonsense")


def test_organic_guidance_works_without_soil_values():
    from src import organic_guidance as og
    prof = json.load(open(C.METADATA_PATH))["crop_feature_profiles_training_split"]
    g = og.build_guidance("rice", {**WEATHER, "N": None, "P": None, "K": None, "ph": None}, prof)
    assert g["ph"] is None and g["nutrient_context"]["items"] == [] and g["nutrient_context"]["unavailable"]
    assert g["condition_context"]["items"]                       # weather-based advice still available
    g2 = og.build_guidance("rice", {**WEATHER, "ph": 5.0, "N": None, "P": None, "K": None}, prof)
    assert g2["ph"]["label"] == "acidic" and g2["nutrient_context"]["items"] == []


def test_app_has_no_bare_expressions_that_streamlit_would_print():
    """Regression: a bare `(st.info(..) if x else st.success(..))` made Streamlit print a DeltaGenerator dump on the page."""
    src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    bad = []

    def walk(body):
        for n in body:
            if isinstance(n, ast.Expr) and not isinstance(n.value, (ast.Constant, ast.Call)):
                bad.append((n.lineno, ast.get_source_segment(src, n)[:60]))
            for f in ("body", "orelse", "finalbody"):
                if isinstance(getattr(n, f, None), list):
                    walk(getattr(n, f))
            if isinstance(n, ast.Try):
                for h in n.handlers:
                    walk(h.body)
    walk(ast.parse(src).body)
    assert bad == [], bad


def test_streamlit_magic_is_disabled_in_config():
    cfg = (Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml").read_text()
    assert "magicEnabled = false" in cfg
