"""Preprocessing: decisions come from the training split and transforms are fitted on training data only."""
import numpy as np
from scipy.stats import skew
from sklearn.linear_model import LogisticRegression

from mlops.features import build_preprocessor, make_pipeline, skewed_columns


def test_skew_detection_finds_k_and_humidity(params, split):
    tr = split[1]
    cols = skewed_columns(tr[params["data"]["features"]], params["preprocessing"]["skew_threshold"])
    assert cols == ["K", "humidity"]


def test_power_transform_reduces_skew_and_standardises(params, split):
    feats = params["data"]["features"]
    X = split[1][feats]
    prep = build_preprocessor(feats, ["K", "humidity"], scale=True).fit(X)
    Z = prep.transform(X)
    assert not np.isnan(Z).any()
    assert abs(skew(Z[:, 0])) < abs(skew(X["K"])) / 5          # K: 2.29 -> ~0
    assert abs(skew(Z[:, 1])) < abs(skew(X["humidity"]))         # humidity: -1.13 -> ~-0.5
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-6) and np.allclose(Z.std(axis=0), 1, atol=1e-3)


def test_tree_models_get_raw_features(params):
    assert build_preprocessor(params["data"]["features"], ["K"], scale=False) == "passthrough"


def test_scaler_statistics_come_from_training_rows_only(params, split):
    feats = params["data"]["features"]
    tr, te = split[1], split[2]
    pipe = make_pipeline(feats, [], True, LogisticRegression(max_iter=200)).fit(tr[feats], tr["label"])
    scaler = pipe.named_steps["prep"].named_transformers_["scale"]
    assert np.allclose(scaler.mean_, tr[feats].mean().to_numpy())
    assert not np.allclose(scaler.mean_, te[feats].mean().to_numpy())
