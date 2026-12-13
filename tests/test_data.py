"""Ward table: unique wards, official target (ward 1 = 3.63), zones, constituencies, names checked
against independent sources, duplicates, column accounting."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from wardq import data as D
from wardq import features as F
from wardq.config import DATA_PROCESSED, GEOJSON, OUTER_ZONES, RAW_DATASET, ZONES

EXPECTED_ZONE_COUNTS = {"Bommanahalli": 16, "Dasarahalli": 8, "East": 44, "Mahadevapura": 17,
                        "Rajarajeshwari": 14, "South": 53, "West": 35, "Yelahanka": 11}


def test_198_unique_wards(wards):
    assert len(wards) == 198
    assert wards["ward_no"].is_unique
    assert sorted(wards["ward_no"]) == list(range(1, 199))
    assert list(wards["ward_no"]) == sorted(wards["ward_no"])


def test_ward1_target_is_official_value(wards):
    assert wards.loc[wards["ward_no"] == 1, "wqs_2013"].item() == pytest.approx(3.63)


def test_only_ward1_corrected():
    rep = D.data_quality_report()
    assert rep["target"]["corrections"] == [{"ward_no": 1, "project_value": 3.36, "official_value": 3.63}]
    assert rep["target"]["wards_agreeing_with_project_file"] == 197


def test_target_and_components_equal_databook(wards):
    db = pd.read_csv(D.DATABOOK).rename(columns={"ward no": "ward_no"}).set_index("ward_no")
    w = wards.set_index("ward_no")
    for c in ["wqs_2013", "water_2013", "environment_2013", "sanitation_2013", "mobility_2013", "amenities_2013"]:
        assert np.array_equal(w[c].to_numpy(), db.loc[w.index, c].to_numpy()), c
    assert "score" not in wards.columns


def test_project_file_agrees_except_ward1(wards):
    raw = pd.read_csv(RAW_DATASET).drop_duplicates("ward no").set_index("ward no")
    diff = (raw.loc[wards["ward_no"], "score"].to_numpy() - wards["wqs_2013"].to_numpy())
    assert list(wards.loc[np.abs(diff) > 0.006, "ward_no"]) == [1]


def test_zones_complete_and_valid(wards):
    assert wards["zone"].notna().all()
    assert set(wards["zone"]) == set(ZONES)
    assert wards["zone"].value_counts().to_dict() == EXPECTED_ZONE_COUNTS
    assert (wards["outer_zone"] == wards["zone"].isin(OUTER_ZONES).astype(int)).all()
    # spot checks against the public BBMP ward list
    # (ward 45 Malleswaram: West; ward 1 Kempegowda: Yelahanka; ward 198 Hemmigepura: Rajarajeshwari)
    z = wards.set_index("ward_no")["zone"]
    assert z[45] == "West" and z[1] == "Yelahanka" and z[198] == "Rajarajeshwari"


def test_duplicates_identical_in_used_columns():
    raw = pd.read_csv(RAW_DATASET)
    used = [c for c in F.required_raw_columns() if c in raw.columns]
    dups = raw[raw["ward no"].duplicated(keep=False)]
    assert sorted(dups["ward no"].unique()) == [14, 153, 191]
    for _, g in dups.groupby("ward no"):
        assert (g[used].nunique() == 1).all()
        differing = [c for c in raw.columns if g[c].nunique() > 1]
        assert set(differing) <= set(D.BWSSB_2025)
    rep = D.data_quality_report()["duplicates"]
    assert rep["rows_in_file"] == 201 and rep["rows_after_dedup"] == 198 and rep["rows_removed"] == 3


def test_every_raw_column_is_used_or_excluded_with_reason():
    raw_cols = list(pd.read_csv(RAW_DATASET, nrows=1).columns)
    status = D.raw_column_status(raw_cols)
    assert set(status) == set(raw_cols)
    excluded = {c for c, s in status.items() if s["status"] == "excluded"}
    for c in [D.HOSPITAL, *D.BWSSB_2025, D.NON_WORKERS, D.LABOUR_FORCE, "score",
              "population census .csv_sc population", "population census .csv_st population"]:
        assert c in excluded, c
    assert all(s["reason"].strip() for s in status.values())
    with pytest.raises(ValueError, match="no documented use"):
        D.raw_column_status(raw_cols + ["an unexplained new column"])


def test_worker_column_verified():
    chk = D.data_quality_report()["census_worker_check"]
    assert chk["workers_plus_unemployed_equals_population"] == 198
    assert chk["labour_force_equals_population"] == 198
    lo, hi = chk["worker_ratio_range"]
    assert 0.3 < lo < hi < 0.65


def test_rank_is_tie_aware(wards):
    s = wards["wqs_2013"].to_numpy()
    expected = np.array([1 + np.sum(s > v) for v in s])
    assert np.array_equal(wards["rank_2013"].to_numpy(), expected)
    assert wards["rank_2013"].min() == 1
    ties = wards.groupby("wqs_2013")["rank_2013"].nunique()
    assert (ties == 1).all()


def test_ward_names_from_ward_layer(wards):
    with open(GEOJSON, encoding="utf-8") as fh:
        gj = json.load(fh)
    names = {int(f["properties"]["WARD_NO"]): str(f["properties"]["WARD_NAME"]).strip() for f in gj["features"]}
    assert len(names) == 198
    assert all(names[w] == n for w, n in zip(wards["ward_no"], wards["ward_name"]))


def test_processed_ward_file_matches(wards):
    p = DATA_PROCESSED / "wards.csv"
    if not p.exists():
        pytest.fail("data/processed/wards.csv not found: run python scripts/01_build_dataset.py")
    on_disk = pd.read_csv(p, float_precision="round_trip")
    pd.testing.assert_frame_equal(on_disk, wards[D.META_COLUMNS].reset_index(drop=True), check_dtype=False)


def test_report_is_json_serialisable():
    json.dumps(D.data_quality_report())


def test_databook_rank_is_carried_next_to_the_tie_aware_rank(wards):
    """Review VC-3: the Databook's published rank (which breaks ties) is kept as rank_2013_databook."""
    db = pd.read_csv(D.DATABOOK).rename(columns={"ward no": "ward_no"}).set_index("ward_no")
    w = wards.set_index("ward_no")
    assert np.array_equal(w["rank_2013_databook"].to_numpy(), db.loc[w.index, "wqs_2013_rank"].to_numpy())
    assert (w["rank_2013"] <= w["rank_2013_databook"]).all()
    assert (w["rank_2013"] != w["rank_2013_databook"]).sum() == \
        D.data_quality_report()["rank_2013"]["wards_differing_from_databook_rank_column"]


def test_constituency_corrections_are_documented(wards):
    """Reviews VC-4 / VF-08: the ward list puts ward 191 (Singasandra) in Bangalore South; the Databook
    places it in Anekal (its only BBMP ward). Ward 54 keeps the ward list's Mahadevapura. Every other
    ward agrees with the boundary layer's constituency (up to spelling)."""
    c = wards.set_index("ward_no")["constituency"]
    assert c[191] == "Anekal" and c[54] == "Mahadevapura"
    rep = D.data_quality_report()["constituencies"]
    assert [x["ward_no"] for x in rep["corrections"]] == [191]
    assert sorted(int(w) for w in rep["disagreements_with_boundary_layer"]) == [54, 191]
    assert rep["n_constituencies"] == c.nunique() == 28


def test_ward_names_agree_with_independent_sources(wards):
    """Review VC-7: the boundary layer's names (used everywhere) are checked against the Databook's and
    the ward list's names, which do not come from the layer; a layer numbered differently fails."""
    db = pd.read_csv(D.DATABOOK).rename(columns={"ward no": "ward_no"}).set_index("ward_no")["name"]
    wiki = pd.read_csv(D.ZONE_LOOKUP).rename(columns={"ward no": "ward_no"}).set_index("ward_no")["name_wiki"]
    t = wards[["ward_no", "ward_name"]].assign(name_databook=lambda d: db.loc[d["ward_no"]].to_numpy(),
                                               name_wiki=lambda d: wiki.loc[d["ward_no"]].to_numpy())
    report: dict = {}
    D._check_ward_names(t, report)
    assert report["ward_names"]["wards_passing"] == 198
    shifted = t.assign(ward_name=np.roll(t["ward_name"].to_numpy(), 1))
    with pytest.raises(ValueError, match="numbered differently"):
        D._check_ward_names(shifted, {})
    sims = [max(D.name_similarity(a, b), D.name_similarity(a, c)) for a, b, c in
            zip(shifted["ward_name"], shifted["name_databook"], shifted["name_wiki"])]
    assert sum(s >= D.NAME_SIMILARITY_MIN for s in sims) < 10
