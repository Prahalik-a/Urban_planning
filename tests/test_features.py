"""Feature matrix: target-free, row-wise, exclusions absent, count equals the dictionary, valid values."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wardq import data as D
from wardq import features as F
from wardq.config import COMPONENTS, FEATURE_NAMES


def test_dictionary_exists_and_count_matches(features):
    assert F.FEATURE_DICTIONARY_PATH.exists(), "data/reference/feature_dictionary.csv is required"
    d = F.load_feature_dictionary()
    assert len(d) == features.shape[1] == len(F.rule_feature_names())
    assert list(d["feature"]) == list(features.columns)       # dictionary order
    assert set(d["direction"]) <= {-1, 0, 1}


def test_dictionary_domains_relabel_rule_domains():
    """The dictionary's domains are a one-to-one relabelling of the construction rules' domains."""
    d = F.load_feature_dictionary().set_index("feature")
    pairs = {(F.RULE_DOMAINS[f], d.loc[f, "domain"]) for f in d.index}
    rule_to_dict = {}
    for r, lab in pairs:
        rule_to_dict.setdefault(r, set()).add(lab)
    assert all(len(v) == 1 for v in rule_to_dict.values()), rule_to_dict
    assert len({next(iter(v)) for v in rule_to_dict.values()}) == len(rule_to_dict)


def test_feature_count_is_105(features):
    # 78 Census houselisting shares + 6 demographic + 16 infrastructure + 5 solid-waste features
    assert features.shape == (198, 105)


def test_feature_names_file_matches(features):
    assert FEATURE_NAMES.exists(), "run python scripts/01_build_dataset.py"
    assert FEATURE_NAMES.read_text(encoding="utf-8").split() == list(features.columns)


def test_ward_features_csv_matches_rules(features):
    assert F.load_ward_features().equals(features)


def test_no_nan_or_inf(features):
    assert np.isfinite(features.to_numpy(dtype=float)).all()


def test_excluded_features_absent(features):
    cols = set(features.columns)
    for c in F.EXCLUDED_FEATURES:
        assert c not in cols, c
    assert not any(k in c for c in cols for k in ("sc_", "st_", "2025", "hospital", "unemploy", "labour"))


def test_excluded_raw_columns_never_read():
    used = set(F.required_raw_columns())
    for c in [D.HOSPITAL, *D.BWSSB_2025, D.NON_WORKERS, D.LABOUR_FORCE, "score",
              "population census .csv_sc population", "population census .csv_st population",
              "population census .csv_sc male", "population census .csv_st female"]:
        assert c not in used, c


def test_features_do_not_use_the_target(wards, features):
    """Removing every target column from the input leaves the matrix unchanged."""
    no_target = wards.drop(columns=["wqs_2013", "rank_2013", *COMPONENTS])
    pd.testing.assert_frame_equal(F.build_features(no_target), features)
    shuffled = wards.copy()
    shuffled["wqs_2013"] = np.random.default_rng(0).permutation(shuffled["wqs_2013"].to_numpy())
    pd.testing.assert_frame_equal(F.build_features(shuffled), features)
    for c in features.columns:
        assert "wqs" not in c and "score" not in c and "rank" not in c


def test_features_are_row_wise(wards, features):
    """A ward's features do not depend on the other wards."""
    sub = wards.sample(n=37, random_state=1)
    pd.testing.assert_frame_equal(F.build_features(sub), features.loc[sub["ward_no"]])


def test_selected_formulas(wards, features):
    w = wards.set_index("ward_no").loc[17]
    x = features.loc[17]
    pop = w[F.RAW["pop"]]
    assert x["worker_ratio"] == pytest.approx(w[F.RAW["workers"]] / pop)
    assert x["sex_ratio"] == pytest.approx(1000 * w[F.RAW["female"]] / w[F.RAW["male"]])
    assert x["log_pop_growth"] == pytest.approx(np.log(pop / w["pop2001"]))
    assert x["lights_per_1k"] == pytest.approx(w[F.RAW["lights"]] / (pop / 1000))
    assert x["water_tap_treated"] == w[F.SV + "drinking water - tapwater from treated source"]


@pytest.mark.parametrize("break_it, message", [
    (lambda X: X.drop(columns=["asset_tv"]), "missing columns"),
    (lambda X: X.assign(extra_column=1.0), "unexpected columns"),
    (lambda X: X.assign(asset_tv="many"), "non-numeric"),
    (lambda X: X.assign(water_tap_treated=120.0), "water_tap_treated"),
    (lambda X: X.assign(fire_station=0.5), "fire_station"),
    (lambda X: X.assign(worker_ratio=np.nan), "worker_ratio"),
    (lambda X: X.assign(log_pop=np.inf), "log_pop"),
])
def test_validate_features_rejects_bad_input(features, break_it, message):
    with pytest.raises(ValueError, match=message):
        F.validate_features(break_it(features.copy()))


def test_validate_features_lists_every_problem(features):
    bad = features.drop(columns=["asset_tv", "asset_car"]).assign(water_tap_treated=-1.0)
    with pytest.raises(ValueError) as err:
        F.validate_features(bad)
    msg = str(err.value)
    assert "asset_tv" in msg and "asset_car" in msg and "water_tap_treated" in msg


def test_build_features_rejects_missing_raw_column(wards):
    with pytest.raises(ValueError, match="missing raw columns"):
        F.build_features(wards.drop(columns=[F.RAW["pop"]]))
