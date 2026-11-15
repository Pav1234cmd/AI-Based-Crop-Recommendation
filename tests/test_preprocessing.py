import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.data_preprocessing import (DatasetError, InputValidationError, clean_dataset, count_near_duplicates,
                                    cross_split_overlap, load_dataset, quality_report, split_data, validate_model_input,
                                    validate_schema)

GOOD = {"N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82, "ph": 6.5, "rainfall": 200}


@pytest.fixture(scope="module")
def df():
    return clean_dataset(load_dataset())


def test_dataset_loads_with_expected_schema(df):
    assert list(df.columns) == C.FEATURES + [C.TARGET]
    assert df[C.TARGET].nunique() == 22 and len(df) == 2200


def test_missing_dataset_gives_clear_error(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.csv")


def test_missing_columns_rejected():
    with pytest.raises(DatasetError, match="missing required columns"):
        validate_schema(pd.DataFrame({"N": [1]}))


def test_quality_report_flags_problems():
    d = pd.DataFrame({"N": [1, 1, 5], "P": [1, 1, 5], "K": [1, 1, 5], "temperature": [20, 20, 25], "humidity": [50, 50, 60],
                      "ph": [6, 6, 7], "rainfall": [100, 100, 150], "label": ["a", "a", "b"]})
    q = quality_report(d)
    assert q.exact_duplicate_rows == 1 and q.n_classes == 2
    assert len(clean_dataset(d)) == 2


def test_near_duplicate_detector_finds_noisy_copies(df):
    sample = df.sample(100, random_state=0)
    noisy = sample.copy()
    noisy[C.FEATURES] = noisy[C.FEATURES] + 1e-4
    both = pd.concat([sample, noisy]).reset_index(drop=True)
    assert count_near_duplicates(both, both[C.TARGET]) >= 190      # the leakage pattern of the reference repo
    assert count_near_duplicates(sample, sample[C.TARGET]) < 5


def test_no_train_test_overlap(df):
    Xtr, Xte, ytr, yte = split_data(df)
    ov = cross_split_overlap(Xtr, Xte)
    assert ov == {"shared_row_indices": 0, "identical_feature_rows_shared": 0}
    assert len(Xtr) + len(Xte) == len(df)


def test_split_is_stratified_and_reproducible(df):
    Xtr, Xte, ytr, yte = split_data(df)
    assert (yte.value_counts() == yte.value_counts().iloc[0]).all()      # balanced classes stay balanced
    Xtr2, Xte2, *_ = split_data(df)
    assert list(Xtr.index) == list(Xtr2.index) and list(Xte.index) == list(Xte2.index)


def test_saved_split_matches_recomputed_split(df):
    """The split saved at training time must equal a fresh recomputation (no hidden changes)."""
    saved = pd.read_csv(C.METRICS_DIR / "test_row_indices.csv")["row_index"].tolist()
    _, Xte, _, _ = split_data(df)
    assert sorted(saved) == sorted(Xte.index.tolist())


def test_no_target_leakage_in_features():
    assert C.TARGET not in C.FEATURES
    assert C.FEATURES == ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


@pytest.mark.parametrize("field,bad", [("ph", 15), ("ph", -1), ("humidity", 120), ("rainfall", -5), ("N", -1), ("temperature", 200),
                                       ("K", "abc"), ("P", None), ("N", float("nan"))])
def test_invalid_inputs_rejected(field, bad):
    with pytest.raises(InputValidationError):
        validate_model_input({**GOOD, field: bad})


def test_valid_input_and_out_of_range_warning():
    X, warns = validate_model_input(GOOD, {f: {"min": 0, "max": 1000} for f in C.FEATURES})
    assert list(X.columns) == C.FEATURES and warns == []
    _, warns = validate_model_input(GOOD, {f: {"min": 0, "max": 10} for f in C.FEATURES})
    assert warns and "outside the range" in warns[0]
