"""Data stage: schema, size, manifest integrity and a split that cannot leak."""
import json
import shutil

import pandas as pd

from mlops import data as D


def test_dataset_meets_size_schema_and_quality(params, split):
    df = split[0]
    assert len(df) >= params["data"]["min_rows"]
    assert list(df.columns) == params["data"]["features"] + [params["data"]["target"]]
    assert df.isna().sum().sum() == 0 and df.duplicated().sum() == 0
    assert df[params["data"]["target"]].nunique() == 22


def test_manifest_matches_the_data(params):
    assert D.verify_manifest(params) == []


def test_manifest_detects_a_changed_file(params, tmp_path):
    copy = tmp_path / "data.csv"
    shutil.copy(D.p(params["data"]["path"]), copy)
    with open(copy, "a", encoding="utf-8") as fh:
        fh.write("1,1,1,20,50,6.5,100,rice\n")
    manifest = tmp_path / "manifest.json"
    m = json.loads(D.p(params["data"]["manifest"]).read_text(encoding="utf-8"))
    m["files"][0]["path"] = str(copy)
    manifest.write_text(json.dumps(m))
    fake = {**params, "data": {**params["data"], "manifest": str(manifest)}}
    assert D.verify_manifest(fake), "a modified data file must be reported"


def test_split_is_cluster_disjoint_and_covers_every_crop(params, split):
    df, tr, te, gtr, gte = split
    assert not set(gtr) & set(gte), "a cluster may never be on both sides"
    assert not set(tr.index) & set(te.index)
    assert len(tr) + len(te) == len(df)
    target = params["data"]["target"]
    assert set(te[target]) == set(tr[target]) == set(df[target])
    assert 0.15 <= len(te) / len(df) <= 0.25


def test_split_is_reproducible(params, split):
    df = split[0]
    _, te2, _, _ = D.split(df, params)
    pd.testing.assert_index_equal(split[2].index, te2.index)
