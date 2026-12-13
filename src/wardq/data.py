"""
Ward table: one row per ward (198 BBMP wards, 2009-2022 delimitation) with the official target,
ward metadata and the raw input columns used by ``wardq.features``.

Sources (all in data/):
  raw/cleaned_dataset.csv            the project's merged census + municipal table (201 rows)
  raw/BBMP_oldWards.geojson          198-ward BBMP layer (DataMeet, CC BY-SA 2.5 India): ward names,
                                     centroid lat/lon, Census 2001 ward population (POP_TOTAL)
  reference/wqs2013_databook_categories.csv
                                     official Janaagraha Ward Quality Score Databook 2013: overall WQS
                                     2013 and its five components, for all 198 wards
  reference/ward_zone_lookup.csv     ward -> BBMP zone and assembly constituency (public ward list)

Data-quality rules (each one asserted; the outcome is in ``data_quality_report()``):
  * Wards 14, 153 and 191 appear twice in cleaned_dataset.csv. The duplicate rows are identical in
    every column used by the features; they differ only in the two BWSSB water columns of July 2025,
    which are excluded from the project (measured 12 years after the target; the duplicated rows
    disagree 4-11-fold, i.e. the water table was joined on a wrong key). The first row is kept.
  * The project's 'score' column is replaced by the official Databook WQS 2013. Exactly one ward
    differs: ward 1 (Kempegowda) carries 3.36 in the project file, 3.63 in the Databook (a digit
    transposition; the Databook value is the mean of its five component scores).
  * Zones come from the lookup (198/198, eight valid zone names). Ranks are tie-aware
    ('min' method, 1 = best) on the official WQS 2013; the Databook's own published rank, which
    breaks ties, is kept next to it as rank_2013_databook.
  * Ward names of the boundary layer must match the Databook's and the ward list's names (an
    independent check that the layer is numbered like the data).
  * Constituencies come from the ward list, with one documented correction (ward 191, see
    CONSTITUENCY_CORRECTIONS); the remaining disagreement with the boundary layer is recorded.
  * Every column of the raw file is either used by the features or excluded with a written reason
    (``raw_column_status()``); a new, unexplained column makes loading fail.
"""
from __future__ import annotations

import copy
import difflib
import json
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from . import features as feat
from .config import (COMPONENTS, DATABOOK, GEOJSON, N_WARDS, OUTER_ZONES, RAW_DATASET, TARGET,
                     ZONE_LOOKUP, ZONES, rel)

WARD_KEY = "ward no"            # ward number column in the raw and reference CSV files
PROJECT_SCORE = "score"         # the project's (uncorrected) target column in cleaned_dataset.csv
BWSSB_2025 = ("water_consumption_data_july_2025_0.csv_number of connections",
              "water_consumption_data_july_2025_0.csv_consumption in ml")
HOSPITAL = "bbmp hospital list.csv_area covered"
NON_WORKERS = feat.EMP + "no. of unemployed persons (seeking or available for work)"
LABOUR_FORCE = feat.EMP + "total labour force in the city (age 15-59) [employed + unemployed persons)"
TARGET_TOLERANCE = 0.006        # scores are published with two decimals

META_COLUMNS = ["ward_no", "ward_name", "zone", "outer_zone", "constituency", "lat", "lon", "pop2001",
                TARGET, *COMPONENTS, "rank_2013", "rank_2013_databook"]
NAME_SIMILARITY_MIN = 0.80      # boundary-layer name vs Databook / ward-list name (normalised, difflib)

# Constituency labels of the ward list (ward_zone_lookup.csv) that are corrected, with the evidence:
# ward -> (label in the ward list, corrected label, source).
CONSTITUENCY_CORRECTIONS: dict[int, tuple[str, str, str]] = {
    191: ("Bangalore South", "Anekal",
          "Janaagraha WQS Databook 2013 (executive summary: Anekal comprises only one ward, Singasandra, "
          "within BBMP limits; bottom-ten table: ward 191 in Anekal) and the 2020 delimitation note. "
          "The ward list gives Bangalore South and the DataMeet boundary layer Bommanahalli (AC 175)."),
}
# Wards whose (corrected) constituency still differs from the boundary layer's ASS_CONST1, with the
# label kept and why. Any other disagreement makes loading fail.
CONSTITUENCY_DISAGREEMENTS_KEPT: dict[int, str] = {
    54: "ward list: Mahadevapura (kept; public ward profiles name the Mahadevapura legislator); boundary layer: "
        "K.R. Puram",
    191: "corrected to Anekal (Databook); boundary layer: Bommanahalli",
}

# --------------------------------------------------------------------------------------------------
# Status of every column of data/raw/cleaned_dataset.csv that is NOT read by build_features
# --------------------------------------------------------------------------------------------------
_SV, _POP = feat.SV, feat.POP
_EXCLUDED: dict[str, str] = {
    PROJECT_SCORE: "Project copy of the target; replaced by the official Databook WQS 2013 "
                   "(ward 1 carried 3.36 instead of 3.63).",
    HOSPITAL: "Identifier-like fill value, not a measurement: 118 in most wards, the other values track "
              "the ward number (Spearman ~0.98).",
    BWSSB_2025[0]: "BWSSB July 2025: measured 12 years after the 2013 target, and the duplicated ward rows "
                   "disagree 4-11-fold (join error).",
    BWSSB_2025[1]: "BWSSB July 2025: measured 12 years after the 2013 target, and the duplicated ward rows "
                   "disagree 4-11-fold (join error).",
    NON_WORKERS: "Mislabelled: counts all census non-workers (workers + this column = population in every "
                 "ward), not unemployed people. Only worker_ratio = workers / population is used.",
    LABOUR_FORCE: "Mislabelled: identical to the total population in every ward.",
    _POP + "sc population": "Scheduled Caste population: excluded from all models and explanations (ethics; "
                            "caste composition is not a service measure).",
    _POP + "sc male": "Scheduled Caste population (sex split): excluded (ethics).",
    _POP + "sc female": "Scheduled Caste population (sex split): excluded (ethics).",
    _POP + "st population": "Scheduled Tribe population: excluded from all models and explanations (ethics; "
                            "tribe composition is not a service measure).",
    _POP + "st male": "Scheduled Tribe population (sex split): excluded (ethics).",
    _POP + "st female": "Scheduled Tribe population (sex split): excluded (ethics).",
    "ward-wise public goods.csv_population (2011)": "Exact duplicate of the census population column.",
    "ward-wise public goods.csv_households # (census 2011)": "Exact duplicate of the census household count.",
    "ward-wise public goods.csv_govt schools #": "Exact duplicate of 'number of schools by ward.csv_govt schools #'.",
    "waste_collection_vehicle_data_bengaluru_ason_01-01-2019.csv_collection vehicle details-frequency of trips /day":
        "Constant (2 trips per day in every ward).",
    _SV + "hh condition - total": "Constant (100%).",
    _SV + "kitchen facility total": "Constant (100%).",
    _SV + "hh residence - total": "Near-constant total of the 'hh residence' block (95-100%).",
    _SV + "hh residence - good": "Near-duplicate of 'hh condition - good' (r > 0.99).",
    _SV + "hh residence - livable": "Near-duplicate of 'hh condition - livable' (r > 0.99).",
    _SV + "hh residence - dilapidated": "Near-duplicate of 'hh condition - dilapidated' (r > 0.99).",
    _SV + "hh residence-cum-other-use good": "Sub-split of the residence-cum-other-use total (the total is used).",
    _SV + "hh residence-cum-other-use livable": "Sub-split of the residence-cum-other-use total (the total is used).",
    _SV + "hh residence-cum-other-use dilapidated": "Sub-split of the residence-cum-other-use total (the total is used).",
    _SV + "married couple - 1": "Reference category of the married-couples question (shares sum to 100%).",
    _SV + "married couple - 4": "Rare category (mean 0.2% of households).",
    _SV + "married couple - 5+": "Rare category (mean < 0.1% of households).",
    _SV + "lighting - other oil": "Rare residual category (mean < 0.1% of households).",
    _SV + "lighting - any other": "Rare residual category (mean < 0.1% of households).",
    _SV + "number of households not having latrine facility within the premises":
        "Exact complement (100 - latrine within premises).",
    _SV + "type of cooking fuel - cowdung cake": "Rare category (mean < 0.1% of households).",
    _SV + "type of cooking fuel - coal,lignite,charcoal": "Rare category (mean < 0.1% of households).",
    _SV + "type of cooking fuel - any other": "Rare residual category (mean < 0.1% of households).",
    _SV + "kitchen facility  - cooking inside house":
        "Sum of 'inside - has kitchen' and 'inside - does not have kitchen' (both used).",
    _SV + "kitchen facility  - cooking outside house: has kitchen": "Sub-split of 'cooking outside house' (used).",
    _SV + "kitchen facility  - cooking outside house: does not have kitchen":
        "Sub-split of 'cooking outside house' (used).",
    _SV + "kitchen facility  - cooking outside house: no cooking":
        "Identical to 'type of cooking fuel - no cooking' (used).",
    _SV + "type of structure of census house - serviceable":
        "Sub-split of 'total temporary' (temporary = serviceable + non-serviceable; total and "
        "non-serviceable are used).",
    _SV + "type of structure of census house - unclassifiable": "Rare residual category (mean 0.3% of households).",
}


def raw_column_status(columns: list[str]) -> dict[str, dict[str, str]]:
    """{raw column: {'status': 'key'|'used'|'excluded', 'reason': ...}} for every given column.
    Raises ValueError for a column that is neither used nor documented as excluded."""
    used = set(feat.required_raw_columns())
    out, unknown = {}, []
    for c in columns:
        if c == WARD_KEY:
            out[c] = {"status": "key", "reason": "Ward number (BBMP 2009-2022 delimitation)."}
        elif c in used:
            out[c] = {"status": "used", "reason": "Input of wardq.features.build_features."}
        elif c in _EXCLUDED:
            out[c] = {"status": "excluded", "reason": _EXCLUDED[c]}
        else:
            unknown.append(c)
    if unknown:
        raise ValueError(f"Raw columns with no documented use or exclusion reason: {unknown}")
    return out


# --------------------------------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------------------------------
def load_geo() -> pd.DataFrame:
    """Ward attributes from the 198-ward BBMP layer: ward_no, ward_name, lat, lon, pop2001 and the
    layer's assembly constituency (ac_layer)."""
    with open(GEOJSON, encoding="utf-8") as fh:
        gj = json.load(fh)
    rows = []
    for f in gj["features"]:
        p = f["properties"]
        rows.append({"ward_no": int(p["WARD_NO"]), "ward_name": str(p["WARD_NAME"]).strip(),
                     "lat": float(p["LAT"]), "lon": float(p["LON"]), "pop2001": float(p["POP_TOTAL"]),
                     "ac_layer": str(p["ASS_CONST1"]).strip()})
    geo = pd.DataFrame(rows).sort_values("ward_no").reset_index(drop=True)
    if len(geo) != N_WARDS or geo["ward_no"].duplicated().any() or \
            set(geo["ward_no"]) != set(range(1, N_WARDS + 1)):
        raise ValueError(f"{rel(GEOJSON)} must contain wards 1-{N_WARDS} exactly once")
    return geo


def load_databook() -> pd.DataFrame:
    """Official WQS 2013 (overall + five components), the Databook's ward name and its published
    WQS 2013 rank for the 198 wards."""
    db = pd.read_csv(DATABOOK).rename(columns={WARD_KEY: "ward_no"})
    cols = ["ward_no", TARGET, *COMPONENTS]
    missing = [c for c in cols + ["name", "wqs_2013_rank"] if c not in db.columns]
    if missing:
        raise ValueError(f"{rel(DATABOOK)} is missing columns {missing}")
    db = db[cols + ["wqs_2013_rank", "name"]].rename(columns={"name": "name_databook"}).copy()
    if len(db) != N_WARDS or db["ward_no"].duplicated().any() or db[cols].isna().any().any():
        raise ValueError(f"{rel(DATABOOK)} must have one complete row per ward ({N_WARDS})")
    return db


def load_zones() -> pd.DataFrame:
    """ward_no -> zone, constituency (public BBMP ward list, with CONSTITUENCY_CORRECTIONS applied)
    and the list's ward name (name_wiki)."""
    z = pd.read_csv(ZONE_LOOKUP).rename(columns={WARD_KEY: "ward_no", "zone_name": "zone",
                                                 "constituency_wiki": "constituency"})
    z = z[["ward_no", "zone", "constituency", "name_wiki"]].copy()
    z["constituency_list"] = z["constituency"]
    if len(z) != N_WARDS or z["ward_no"].duplicated().any():
        raise ValueError(f"{rel(ZONE_LOOKUP)} must have exactly one row per ward ({N_WARDS})")
    for ward, (listed, corrected, _) in CONSTITUENCY_CORRECTIONS.items():
        hit = z["ward_no"] == ward
        if hit.sum() != 1 or z.loc[hit, "constituency"].item() != listed:
            raise ValueError(f"{rel(ZONE_LOOKUP)}: expected ward {ward} in '{listed}' before the documented "
                             f"correction to '{corrected}'; the lookup has changed, review CONSTITUENCY_CORRECTIONS")
        z.loc[hit, "constituency"] = corrected
    return z


def normalise_ward_name(name: str) -> str:
    """Name key for comparisons: lower case, letters and digits only, the word 'ward' removed."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower()).replace("ward", "")


def name_similarity(a: str, b: str) -> float:
    """difflib ratio of two normalised ward names (1 = identical)."""
    return difflib.SequenceMatcher(None, normalise_ward_name(a), normalise_ward_name(b)).ratio()


def _check_ward_names(wards: pd.DataFrame, report: dict) -> None:
    """The boundary layer's names must match the Databook's or the ward list's name of the same ward
    number: an independent check that the layer (and so lat/lon, pop2001 and the map) is numbered
    like the data. A layer shifted by one ward fails this for almost every ward."""
    sim = np.array([max(name_similarity(g, d), name_similarity(g, w)) for g, d, w in
                    zip(wards["ward_name"], wards["name_databook"], wards["name_wiki"])])
    bad = wards.loc[sim < NAME_SIMILARITY_MIN, "ward_no"].tolist()
    if bad:
        raise ValueError(f"Ward names of {rel(GEOJSON)} do not match the Databook / ward list for wards {bad}: "
                         "the layer may be numbered differently from the data")
    k = int(np.argmin(sim))
    report["ward_names"] = {
        "check": f"boundary-layer name vs Databook or ward-list name, normalised difflib ratio >= "
                 f"{NAME_SIMILARITY_MIN}",
        "wards_passing": int((sim >= NAME_SIMILARITY_MIN).sum()),
        "lowest_similarity": {"ward_no": int(wards["ward_no"].iloc[k]), "ratio": round(float(sim[k]), 3)}}


def _check_constituencies(wards: pd.DataFrame, report: dict) -> None:
    """Compare the ward list's constituency with the boundary layer's: map every ward-list label to
    the layer label most of its wards carry; the wards that disagree must be exactly the documented
    ones (CONSTITUENCY_DISAGREEMENTS_KEPT), which include every corrected ward."""
    majority = wards.groupby("constituency_list")["ac_layer"].agg(lambda s: s.value_counts().index[0])
    disagree = sorted(wards.loc[wards["constituency_list"].map(majority) != wards["ac_layer"], "ward_no"].tolist())
    if disagree != sorted(CONSTITUENCY_DISAGREEMENTS_KEPT):
        raise ValueError(f"Constituency differs from the boundary layer for wards {disagree}; documented: "
                         f"{sorted(CONSTITUENCY_DISAGREEMENTS_KEPT)}")
    report["constituencies"] = {
        "source": f"{rel(ZONE_LOOKUP)} (ward list), corrected as listed",
        "n_constituencies": int(wards["constituency"].nunique()),
        "corrections": [{"ward_no": w, "ward_list": a, "corrected": b, "source": src}
                        for w, (a, b, src) in CONSTITUENCY_CORRECTIONS.items()],
        "disagreements_with_boundary_layer": {str(w): t for w, t in CONSTITUENCY_DISAGREEMENTS_KEPT.items()},
        "used_by_models": "none (shown in the dashboard; clusters of the constituency bootstrap check)"}


def _dedup(raw: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Drop duplicated ward rows after checking that they agree in every column the features use."""
    used = [c for c in feat.required_raw_columns() if c in raw.columns]
    dup_mask = raw[WARD_KEY].duplicated(keep=False)
    found = []
    for ward, g in raw[dup_mask].groupby(WARD_KEY):
        differing = [c for c in raw.columns if g[c].nunique(dropna=False) > 1]
        bad = [c for c in differing if c in used or c == PROJECT_SCORE]
        if bad:
            raise ValueError(f"Duplicated ward {ward} differs in columns used by the model: {bad}")
        if not set(differing) <= set(BWSSB_2025):
            raise ValueError(f"Duplicated ward {ward} differs in unexpected columns: {differing}")
        found.append({"ward_no": int(ward), "rows": int(len(g)), "differing_columns": differing,
                      "differing_values": {c: [float(v) for v in g[c]] for c in differing}})
    out = raw.drop_duplicates(subset=WARD_KEY, keep="first").reset_index(drop=True)
    report["duplicates"] = {
        "rows_in_file": int(len(raw)), "rows_after_dedup": int(len(out)),
        "duplicated_wards": found, "rows_removed": int(len(raw) - len(out)),
        "rule": "first row kept; duplicates are identical in every column used by the features "
                "(they differ only in the excluded BWSSB 2025 water columns)",
    }
    return out


def _check_workers(raw: pd.DataFrame, report: dict) -> None:
    """Verify that the 'employed persons' column really counts workers (see features.worker_ratio)."""
    pop = raw[feat.RAW["pop"]].astype(float)
    workers = raw[feat.RAW["workers"]].astype(float)
    non_workers = raw[NON_WORKERS].astype(float)
    labour = raw[LABOUR_FORCE].astype(float)
    if not np.allclose(workers + non_workers, pop):
        raise ValueError("Census worker check failed: workers + 'unemployed' != population")
    if not np.allclose(labour, pop):
        raise ValueError("Census check failed: 'labour force' is expected to equal the population")
    ratio = workers / pop
    report["census_worker_check"] = {
        "workers_plus_unemployed_equals_population": int(np.isclose(workers + non_workers, pop).sum()),
        "labour_force_equals_population": int(np.isclose(labour, pop).sum()),
        "worker_ratio_range": [round(float(ratio.min()), 4), round(float(ratio.max()), 4)],
        "conclusion": "'no. of employed persons' = census workers; 'unemployed' = non-workers; "
                      "'labour force' = population. Only worker_ratio is used.",
    }


def _hospital_note(raw: pd.DataFrame) -> dict:
    h = raw[HOSPITAL].astype(float)
    filled = h == h.mode().iloc[0]
    rho = stats.spearmanr(h[~filled], raw.loc[~filled, WARD_KEY]).statistic
    return {"fill_value": float(h.mode().iloc[0]), "wards_with_fill_value": int(filled.sum()),
            "spearman_other_values_vs_ward_no": round(float(rho), 3)}


@lru_cache(maxsize=1)
def _load() -> tuple[pd.DataFrame, dict]:
    report: dict = {"source": rel(RAW_DATASET)}
    raw = pd.read_csv(RAW_DATASET)
    status = raw_column_status(list(raw.columns))
    if WARD_KEY not in raw.columns or PROJECT_SCORE not in raw.columns:
        raise ValueError(f"{rel(RAW_DATASET)} must contain '{WARD_KEY}' and '{PROJECT_SCORE}'")
    raw = _dedup(raw, report)
    if len(raw) != N_WARDS or set(raw[WARD_KEY]) != set(range(1, N_WARDS + 1)):
        raise ValueError(f"Expected wards 1-{N_WARDS} once each after de-duplication, got {len(raw)} rows")
    _check_workers(raw, report)

    # ---- official target ------------------------------------------------------------------------
    db = load_databook()
    m = raw[[WARD_KEY, PROJECT_SCORE]].rename(columns={WARD_KEY: "ward_no"}).merge(db, on="ward_no",
                                                                                  how="left")
    diff = (m[PROJECT_SCORE] - m[TARGET]).abs() > TARGET_TOLERANCE
    corrections = [{"ward_no": int(r.ward_no), "project_value": float(r.score), "official_value": float(r.wqs_2013)}
                   for r in m.loc[diff].itertuples()]
    if [c["ward_no"] for c in corrections] != [1] or abs(corrections[0]["official_value"] - 3.63) > 1e-9:
        raise ValueError(f"Expected exactly one target correction (ward 1: 3.36 -> 3.63), found {corrections}")
    report["target"] = {
        "source": rel(DATABOOK), "column": TARGET,
        "corrections": corrections,
        "wards_agreeing_with_project_file": int((~diff).sum()),
        "note": "Ward 1 carried 3.36 (digit transposition); the Databook gives 3.63, the mean of its "
                "five component scores.",
    }

    # ---- metadata -----------------------------------------------------------------------------------
    geo = load_geo()
    zones = load_zones()
    wards = (raw.drop(columns=[PROJECT_SCORE]).rename(columns={WARD_KEY: "ward_no"})
             .merge(geo, on="ward_no", how="left")
             .merge(zones, on="ward_no", how="left")
             .merge(db, on="ward_no", how="left"))
    if wards["zone"].isna().any():
        raise ValueError(f"Zone missing for wards {wards.loc[wards['zone'].isna(), 'ward_no'].tolist()}")
    _check_ward_names(wards, report)
    _check_constituencies(wards, report)
    invalid = sorted(set(wards["zone"]) - set(ZONES))
    if invalid or set(wards["zone"]) != set(ZONES):
        raise ValueError(f"Zone names must be exactly {ZONES}; invalid: {invalid}")
    wards["outer_zone"] = wards["zone"].isin(OUTER_ZONES).astype(int)
    wards["rank_2013"] = wards[TARGET].rank(method="min", ascending=False).astype(int)
    # The Databook's own rank column breaks ties of the two-decimal scores (presumably on unrounded
    # scores, which are not published); it must lie inside each tie group, i.e. agree up to ties.
    rank_max = wards[TARGET].rank(method="max", ascending=False)
    inside = (wards["wqs_2013_rank"] >= wards["rank_2013"]) & (wards["wqs_2013_rank"] <= rank_max)
    if not inside.all():
        raise ValueError(f"Databook rank inconsistent with WQS 2013 for wards "
                         f"{wards.loc[~inside, 'ward_no'].tolist()}")
    rank_mismatch = int((wards["rank_2013"] != wards["wqs_2013_rank"]).sum())
    wards["rank_2013_databook"] = wards["wqs_2013_rank"].astype(int)

    used = feat.required_raw_columns()
    wards = wards[META_COLUMNS + [c for c in used if c not in META_COLUMNS]]
    wards = wards.sort_values("ward_no").reset_index(drop=True)

    report["zones"] = {"source": rel(ZONE_LOOKUP), "wards_with_zone": int(wards["zone"].notna().sum()),
                       "counts": {z: int(n) for z, n in wards["zone"].value_counts().sort_index().items()},
                       "outer_zones": list(OUTER_ZONES)}
    report["rank_2013"] = {"method": "tie-aware 'min' rank of the official WQS 2013, 1 = best",
                           "wards_differing_from_databook_rank_column": rank_mismatch,
                           "note": "every difference is inside a group of tied two-decimal scores: the "
                                   "Databook's published rank (rank_2013_databook) breaks ties, the "
                                   "tie-aware rank (rank_2013) keeps them"}
    hosp = _hospital_note(raw)
    excluded = [{"column": c, "reason": s["reason"]} for c, s in status.items() if s["status"] == "excluded"]
    report["columns"] = {"in_file": len(status),
                         "used_by_features": sum(s["status"] == "used" for s in status.values()),
                         "excluded": excluded, "hospital_area_covered": hosp}
    report["n_wards"] = int(len(wards))
    return wards, report


def load_wards() -> pd.DataFrame:
    """
    One row per ward (198), sorted by ward_no. Columns: ward_no, ward_name, zone, outer_zone,
    constituency, lat, lon, pop2001, wqs_2013 (official Databook), water_2013, environment_2013,
    sanitation_2013, mobility_2013, amenities_2013, rank_2013 (tie-aware), rank_2013_databook (the
    Databook's published rank, which breaks ties), then the raw input columns used by
    ``wardq.features`` (original names).
    """
    return _load()[0].copy()


def data_quality_report() -> dict:
    """Duplicates found/removed, target corrections, worker-column check, zone counts and every
    excluded raw column with its reason (JSON-serialisable)."""
    return copy.deepcopy(_load()[1])
