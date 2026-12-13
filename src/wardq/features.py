"""
Feature construction: the documented, target-free rules that turn the raw ward table into the
model matrix.

Rules (identical to the 'main' feature set of the paper's analysis, ``common.build_features``,
minus the exclusions listed below):

* Census 2011 Houselisting shares (% of households) are used as published; exact complements,
  constant totals and near-duplicates are left out (see ``data.raw_column_status()`` for the
  reason attached to every raw column).
* Demographics (Census 2011), public infrastructure (BBMP inventories, undated, after 2013) and
  solid waste (BBMP SWM, January 2019) are converted to rates, densities, shares or logs.
* Nothing is clipped, filled or rescaled: a raw value that makes a rule undefined (a ward area,
  road length or waste quantity of zero or less) is an error.
* Every rule is row-wise: a ward's features depend only on that ward's raw values. Nothing looks
  at the target or at other wards, so the matrix can be built once, outside cross-validation,
  without leakage. Anything that learns from data (scaling, selection, tuning) happens inside the
  model pipelines (``wardq.models``).

Excluded on purpose (never built here, asserted by the tests):

* Scheduled Caste / Scheduled Tribe population shares (``sc_share``, ``st_share``): caste and tribe
  composition is not a service measure and must not be presented as "lowering the score" of a
  ward (ethics). Removing them changes the paper's ridge R^2 by -0.0006.
* BWSSB water connections and consumption (July 2025): measured 12 years after the target, and the
  rows of the duplicated wards disagree 4-11-fold (a join error).
* The hospital "area covered" column: an identifier-like fill value (118 in 157 of 198 wards; the
  other values track the ward number), not a measurement.
* The census "unemployed" and "labour force" columns: "unemployed" counts all non-workers
  (workers + "unemployed" = population in every ward) and "labour force" is a copy of the total
  population. Only ``worker_ratio`` = workers / population is used.
* Spatial coordinates and the core/outer flag (``x_km``, ``y_km``, ``dist_centre_km``,
  ``outer_zone``): location is metadata for the spatial validation and the baselines, not a
  feature of the main model.

The authoritative list of features (with labels, units, domains and the reviewed direction of
"better") is ``data/reference/feature_dictionary.csv``; ``build_features`` asserts that the rules
produce exactly the features of the dictionary, in dictionary order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_REF, WARD_FEATURES, rel

# --------------------------------------------------------------------------------------------------
# Raw column names (exactly as they appear in data/raw/cleaned_dataset.csv)
# --------------------------------------------------------------------------------------------------
SV = "survey in house.csv_"          # Census 2011 Houselisting (HL) tables, % of households
POP = "population census .csv_"
EMP = "unemployment_rate_bengaluru_ason_01-03-2011_1.csv_"
RAW = {
    "area": "bbmp ward area and road length.csv_area (sq km)",
    "road": "bbmp ward area and road length.csv_road length (kms)",
    "lakes": "bengaluru lakes data by ward.csv_lakes #",
    "lake_area": "bengaluru lakes data by ward.csv_lake area (sq m)",
    "sweep": "bins_and_community_bins_ward_wise_data_bengaluru_ason01-01-2019.csv_bins-street sweeping waste (tpd)",
    "commwaste": "bins_and_community_bins_ward_wise_data_bengaluru_ason01-01-2019.csv_community bins/ compactor bins/ dhalaos etc-commercial waste quantity (tpd)",
    "busstops": "bus stops by ward.csv_bus stops\n#",
    "busroutes": "bus stops by ward.csv_bus routes\n#",
    "hh": "household_profile_bengaluru_ason_01-03-2011.csv_total no. of households",
    "schools": "number of schools by ward.csv_govt schools #",
    "parks": "parks by ward.csv_parks #",
    "park_area": "parks by ward.csv_park area (sq m)",
    "pop": POP + "population",
    "male": POP + "male",
    "female": POP + "female",
    "lights": "streetlights in bengaluru wards.csv_street lights\n#",
    # Census "main + marginal workers" (verified in data.py: workers + non-workers = population)
    "workers": EMP + "no. of employed persons",
    "playgrounds": "ward-wise public goods.csv_playgrounds #",
    "pg_area": "ward-wise public goods.csv_playground area (sq m)",
    "police": "ward-wise public goods.csv_police stations #",
    "fire": "ward-wise public goods.csv_fire stations #",
    "ttmc": "ward-wise public goods.csv_bmtc ttmc #",
    "waste": "waste_collection_vehicle_data_bengaluru_ason_01-01-2019.csv_waste quantity (tpd)",
    "vehicles": "waste_collection_vehicle_data_bengaluru_ason_01-01-2019.csv_collection vehicle details-nos of vehicle",
}
# Census 2001 ward population (BBMP ward layer, property POP_TOTAL); added to the ward table by data.py
POP2001 = "pop2001"

# Census 2011 Houselisting shares kept as features: (feature name, raw column suffix, domain).
HL = [
    # Water
    ("water_tap_treated", "drinking water - tapwater from treated source", "Water"),
    ("water_tap_untreated", "drinking water - tapwater from un-treated source", "Water"),
    ("water_well_covered", "drinking water - covered well", "Water"),
    ("water_well_uncovered", "drinking water - un-covered well", "Water"),
    ("water_handpump", "drinking water - handpump", "Water"),
    ("water_tubewell", "drinking water - tubewell/borehole", "Water"),
    ("water_spring", "drinking water - spring", "Water"),
    ("water_river_canal", "drinking water - river/canal", "Water"),
    ("water_tank_pond", "drinking water - tank/pond/lake", "Water"),
    ("water_other", "drinking water -  other sources", "Water"),
    ("water_within_premises", "drinking water source - within premises", "Water"),
    ("water_near_premises", "drinking water source - near premises", "Water"),
    ("water_away", "drinking water source - away", "Water"),
    # Sanitation
    ("lat_within_premises", "number of households having latrine facility within the premises", "Sanitation"),
    ("lat_flush_sewer", "flush lutrince connected to piped sewer system", "Sanitation"),
    ("lat_flush_septic", "flush lutrince connected to septic tank", "Sanitation"),
    ("lat_flush_other", "flush lutrince connected to other system", "Sanitation"),
    ("lat_pit_slab", "pit latrine with slab/ventilated improved pit", "Sanitation"),
    ("lat_pit_open", "pit latrine - without slab/  open pit", "Sanitation"),
    ("nightsoil_open_drain", "night soil disposed into open drain", "Sanitation"),
    ("nightsoil_human", "night soil removed by human", "Sanitation"),
    ("nightsoil_animal", "night soil serviced by animal", "Sanitation"),
    ("lat_public", "alternative source -public latrine", "Sanitation"),
    ("open_defecation", "alternative source - open", "Sanitation"),
    ("bath_bathroom", "bathing facility within the premises -bathroom", "Sanitation"),
    ("bath_no_roof", "bathing facility within the premises - enclosure without roof", "Sanitation"),
    ("bath_none", "bathing facility within the premises - no", "Sanitation"),
    ("drain_closed", "waste water outlet connected to closed drainage", "Sanitation"),
    ("drain_open", "waste water outlet connected to open drainage", "Sanitation"),
    ("drain_none", "waste water outlet connected to no drainage", "Sanitation"),
    # Housing
    ("house_good", "hh condition - good", "Housing"),
    ("house_livable", "hh condition - livable", "Housing"),
    ("house_dilapidated", "hh condition - dilapidated", "Housing"),
    ("house_mixed_use", "hh residence-cum-other-use total", "Housing"),
    ("struct_permanent", "type of structure of census house - permanent", "Housing"),
    ("struct_semipermanent", "type of structure of census house - semi-permanent", "Housing"),
    ("struct_temporary", "type of structure of census house - total temporary", "Housing"),
    ("struct_nonserviceable", "type of structure of census house - non-serviceable", "Housing"),
    ("own_owned", "ownership - owned", "Housing"),
    ("own_rented", "ownership -  rented", "Housing"),
    ("own_other", "ownership -  any others", "Housing"),
    ("kitchen_inside", "kitchen facility  - cooking inside house - has kitchen", "Housing"),
    ("kitchen_inside_none", "kitchen facility  - cooking inside house - does not have kitchen", "Housing"),
    ("kitchen_outside", "kitchen facility  - cooking outside house:", "Housing"),
    # Household composition
    ("hhsize_1", "hh size - 1", "Household composition"),
    ("hhsize_2", "hh size - 2", "Household composition"),
    ("hhsize_3", "hh size - 3", "Household composition"),
    ("hhsize_4", "hh size - 4", "Household composition"),
    ("hhsize_5", "hh size - 5", "Household composition"),
    ("hhsize_6_8", "hh size - 6-8", "Household composition"),
    ("hhsize_9p", "hh size - 9+", "Household composition"),
    ("couples_0", "married couple - none", "Household composition"),
    ("couples_2", "married couple - 2", "Household composition"),
    # NB: the name follows the paper's code; the census column is "exactly 3 married couples".
    ("couples_3p", "married couple - 3", "Household composition"),
    # Energy
    ("light_electric", "lighting - electricity", "Energy"),
    ("light_kerosene", "lighting - kerosene", "Energy"),
    ("light_solar", "lighting - solar energy", "Energy"),
    ("light_none", "lighting - no lighting", "Energy"),
    ("fuel_firewood", "type of cooking fuel - fire-wood", "Energy"),
    ("fuel_crop_residue", "type of cooking fuel - crop residue", "Energy"),
    ("fuel_kerosene", "type of cooking fuel -  kerosene", "Energy"),
    ("fuel_lpg_png", "type of cooking fuel -  lpg/png", "Energy"),
    ("fuel_electricity", "type of cooking fuel -  electricity", "Energy"),
    ("fuel_biogas", "type of cooking fuel - biogas", "Energy"),
    ("fuel_no_cooking", "type of cooking fuel - no cooking", "Energy"),
    # Assets & financial inclusion
    ("banking", "total number of households availing banking services", "Assets"),
    ("asset_radio", "availability of assets - radio/transistor", "Assets"),
    ("asset_tv", "availability of assets - television", "Assets"),
    ("asset_computer_net", "availability of assets computer/laptop - with internet", "Assets"),
    ("asset_computer_nonet", "availability of assets computer/laptop - without internet", "Assets"),
    ("phone_landline_only", "availability of assets landline only", "Assets"),
    ("phone_mobile_only", "availability of assets mobile only", "Assets"),
    ("phone_both", "availability of assets both", "Assets"),
    ("asset_bicycle", "hh with bicycle", "Assets"),
    ("asset_twowheeler", "hh - scooter/ motorcycle/moped", "Assets"),
    ("asset_car", "hh - car/ jeep/van", "Assets"),
    ("asset_all", "hh - households with tv, computer/laptop, telephone/mobile phone and scooter/ car", "Assets"),
    ("asset_none", "none of the assets specified in prev column", "Assets"),
]

# Derived (non-HL) features: name -> domain. The formulas are in build_features().
DERIVED = {
    # Demographics (Census 2011; growth uses the Census 2001 ward population)
    "log_pop": "Demographics",
    "log_density": "Demographics",
    "sex_ratio": "Demographics",
    "hh_size_mean": "Demographics",
    "worker_ratio": "Demographics",
    "log_pop_growth": "Demographics",
    # Public infrastructure (BBMP inventories, undated, after 2013)
    "log_area": "Public infrastructure",
    "road_density": "Public infrastructure",
    "lights_per_km": "Public infrastructure",
    "lights_per_1k": "Public infrastructure",
    "parks_per_1k": "Public infrastructure",
    "park_m2_per_cap": "Public infrastructure",
    "lakes_per_km2": "Public infrastructure",
    "lake_share_area": "Public infrastructure",
    "playgrounds_per_1k": "Public infrastructure",
    "pg_m2_per_cap": "Public infrastructure",
    "schools_per_1k": "Public infrastructure",
    "police_stations": "Public infrastructure",
    "fire_station": "Public infrastructure",
    "bmtc_ttmc": "Public infrastructure",
    "busstops_per_km2": "Public infrastructure",
    "log_busroutes": "Public infrastructure",
    # Solid waste (BBMP SWM, 2019)
    "waste_kg_cap": "Solid waste",
    "sweep_kg_cap": "Solid waste",
    "commwaste_kg_cap": "Solid waste",
    "vehicles_per_10k": "Solid waste",
    "vehicles_per_tonne": "Solid waste",
}

# Domain of every feature under the construction rules (the paper's grouping). The dictionary may
# use more descriptive domain labels, but must be a one-to-one relabelling of these (tested); the
# domain labels shown to users come from the dictionary (feature_domains()).
RULE_DOMAINS: dict[str, str] = {name: dom for name, _, dom in HL} | DERIVED

# Names that must never appear in the model matrix (documented above; checked by the tests).
EXCLUDED_FEATURES = ("sc_share", "st_share", "water_conn_per_hh_2025", "water_lpcd_2025",
                     "hospital_area_covered", "unemployed", "labour_force", "x_km", "y_km",
                     "dist_centre_km", "outer_zone", "lat", "lon")

# Value ranges used by validate_features (inclusive). Anything not listed must only be finite.
SHARE_FEATURES = tuple(name for name, _, _ in HL) + ("lake_share_area",)
BINARY_FEATURES = ("fire_station", "bmtc_ttmc")
NONNEGATIVE_FEATURES = ("sex_ratio", "hh_size_mean", "road_density", "lights_per_km", "lights_per_1k",
                        "parks_per_1k", "park_m2_per_cap", "lakes_per_km2", "playgrounds_per_1k",
                        "pg_m2_per_cap", "schools_per_1k", "police_stations", "busstops_per_km2",
                        "log_busroutes", "waste_kg_cap", "sweep_kg_cap", "commwaste_kg_cap",
                        "vehicles_per_10k", "vehicles_per_tonne")
UNIT_INTERVAL_FEATURES = ("worker_ratio",)
# Raw inputs that must be positive: every rate, density, ratio or log built from them divides by
# them or takes their log.
POSITIVE_RAW = ("pop", "male", "hh", "area", "road", "waste")

FEATURE_DICTIONARY_PATH = DATA_REF / "feature_dictionary.csv"
DICTIONARY_COLUMNS = ("feature", "label", "unit", "domain", "source", "period", "direction",
                      "actionable", "compositional_group", "justification")


def rule_feature_names() -> list[str]:
    """Feature names in rule order (HL shares first, then the derived features)."""
    return [name for name, _, _ in HL] + list(DERIVED)


def required_raw_columns() -> list[str]:
    """Every raw column (original name) read by build_features, in a fixed order."""
    return [SV + raw for _, raw, _ in HL] + list(RAW.values()) + [POP2001]


# --------------------------------------------------------------------------------------------------
# Feature dictionary
# --------------------------------------------------------------------------------------------------
def _parse_bool(series: pd.Series, column: str) -> pd.Series:
    if series.dtype == bool:
        return series
    mapping = {"true": True, "false": False, "1": True, "0": False}
    lowered = series.astype(str).str.strip().str.lower()
    bad = sorted(set(lowered) - set(mapping))
    if bad:
        raise ValueError(f"feature_dictionary.csv: column '{column}' must be True/False, found {bad}")
    return lowered.map(mapping).astype(bool)


def load_feature_dictionary() -> pd.DataFrame:
    """
    Read and check data/reference/feature_dictionary.csv.

    Columns: feature, label, unit, domain, source, period, direction (+1 higher is better,
    -1 lower is better, 0 context / not a service measure), actionable (bool),
    compositional_group (census question id or ''), justification.
    Raises FileNotFoundError / ValueError with a clear message if the file is missing or malformed.
    """
    if not FEATURE_DICTIONARY_PATH.exists():
        raise FileNotFoundError(f"Feature dictionary not found: {FEATURE_DICTIONARY_PATH}. It is part of "
                                "the repository (data/reference/); restore it from version control.")
    d = pd.read_csv(FEATURE_DICTIONARY_PATH, dtype={"compositional_group": str}, keep_default_na=False)
    missing = [c for c in DICTIONARY_COLUMNS if c not in d.columns]
    if missing:
        raise ValueError(f"feature_dictionary.csv is missing columns {missing}")
    if d["feature"].duplicated().any():
        raise ValueError(f"feature_dictionary.csv: duplicated features "
                         f"{sorted(d.loc[d['feature'].duplicated(), 'feature'])}")
    direction = pd.to_numeric(d["direction"], errors="raise").astype(int)
    if not direction.isin([-1, 0, 1]).all():
        raise ValueError("feature_dictionary.csv: direction must be -1, 0 or +1 for every feature")
    d["direction"] = direction
    d["actionable"] = _parse_bool(d["actionable"], "actionable")
    d["compositional_group"] = d["compositional_group"].fillna("").astype(str)
    empty_just = d.loc[d["justification"].astype(str).str.strip() == "", "feature"].tolist()
    if empty_just:
        raise ValueError(f"feature_dictionary.csv: empty justification for {empty_just}")
    return d.reset_index(drop=True)


def feature_names() -> list[str]:
    """
    The model's feature names in dictionary order. The dictionary must exist (FileNotFoundError
    otherwise; there is no fallback) and contain exactly the features produced by the rules.
    """
    rules = rule_feature_names()
    names = load_feature_dictionary()["feature"].tolist()
    missing, extra = sorted(set(rules) - set(names)), sorted(set(names) - set(rules))
    if missing or extra or len(names) != len(rules):
        raise ValueError(f"feature_dictionary.csv does not match the feature rules: missing from the "
                         f"dictionary {missing}; not produced by the rules {extra}")
    return names


def feature_domains() -> dict[str, str]:
    """feature -> domain label of the feature dictionary (the labels used in all user-facing output)."""
    d = load_feature_dictionary()
    return dict(zip(d["feature"], d["domain"]))


# --------------------------------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------------------------------
def build_features(wards: pd.DataFrame) -> pd.DataFrame:
    """
    Model matrix (index ``ward_no``, one column per feature, dictionary order) from the ward
    table of ``data.load_wards()`` (or any table with ``ward_no`` and the raw columns listed by
    ``required_raw_columns()``). Strictly row-wise and target-free. Raises ValueError for missing
    or non-numeric raw values and for a ward area, road length, waste quantity, population,
    household count or male population that is not positive (the rates would be undefined).
    """
    needed = ["ward_no"] + required_raw_columns()
    missing = [c for c in needed if c not in wards.columns]
    if missing:
        raise ValueError(f"build_features: input is missing raw columns {missing}")
    if wards["ward_no"].duplicated().any():
        raise ValueError("build_features: ward_no must be unique")
    df = wards.reset_index(drop=True)
    raw_num = df[needed[1:]].apply(pd.to_numeric, errors="coerce")
    bad = [c for c in needed[1:] if raw_num[c].isna().any()]
    if bad:
        raise ValueError(f"build_features: missing or non-numeric values in raw columns {bad}")
    not_positive = {RAW[k]: df.loc[raw_num[RAW[k]] <= 0, "ward_no"].tolist()
                    for k in POSITIVE_RAW if (raw_num[RAW[k]] <= 0).any()}
    if (raw_num[POP2001] <= 0).any():
        not_positive[POP2001] = df.loc[raw_num[POP2001] <= 0, "ward_no"].tolist()
    if not_positive:
        raise ValueError("build_features: these raw values must be positive (a rate or log would be undefined): "
                         + "; ".join(f"'{c}' (ward_no {w[:10]})" for c, w in not_positive.items()))

    f: dict[str, np.ndarray] = {}

    def col(key: str) -> pd.Series:
        return raw_num[RAW[key]].astype(float)

    for name, raw, _ in HL:
        f[name] = raw_num[SV + raw].to_numpy(dtype=float)

    pop = col("pop")
    area = col("area")
    hh = col("hh")
    per_1k = pop / 1000.0
    # Demographics
    f["log_pop"] = np.log(pop)
    f["log_density"] = np.log(pop / area)
    f["sex_ratio"] = 1000.0 * col("female") / col("male")
    f["hh_size_mean"] = pop / hh
    f["worker_ratio"] = col("workers") / pop
    f["log_pop_growth"] = np.log(pop / raw_num[POP2001].astype(float))
    # Public infrastructure
    f["log_area"] = np.log(area)
    f["road_density"] = col("road") / area
    f["lights_per_km"] = col("lights") / col("road")
    f["lights_per_1k"] = col("lights") / per_1k
    f["parks_per_1k"] = col("parks") / per_1k
    f["park_m2_per_cap"] = col("park_area") / pop
    f["lakes_per_km2"] = col("lakes") / area
    f["lake_share_area"] = 100.0 * (col("lake_area") / 1e6) / area
    f["playgrounds_per_1k"] = col("playgrounds") / per_1k
    f["pg_m2_per_cap"] = col("pg_area") / pop
    f["schools_per_1k"] = col("schools") / per_1k
    f["police_stations"] = col("police")
    f["fire_station"] = (col("fire") > 0).astype(float)
    f["bmtc_ttmc"] = (col("ttmc") > 0).astype(float)
    f["busstops_per_km2"] = col("busstops") / area
    f["log_busroutes"] = np.log1p(col("busroutes"))
    # Solid waste
    f["waste_kg_cap"] = 1000.0 * col("waste") / pop
    f["sweep_kg_cap"] = 1000.0 * col("sweep") / pop
    f["commwaste_kg_cap"] = 1000.0 * col("commwaste") / pop
    f["vehicles_per_10k"] = col("vehicles") / (pop / 1e4)
    f["vehicles_per_tonne"] = col("vehicles") / col("waste")

    X = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in f.items()},
                     index=pd.Index(df["ward_no"].astype(int).to_numpy(), name="ward_no"))
    X = X[feature_names()]
    validate_features(X)
    return X


def validate_features(X: pd.DataFrame) -> None:
    """
    Check a feature matrix against the dictionary.
    Raises ValueError listing every missing, extra, non-numeric and out-of-range column
    (out of range includes NaN and +-inf). Order of columns is not checked.
    """
    expected = feature_names()
    problems = []
    missing = [c for c in expected if c not in X.columns]
    extra = [c for c in X.columns if c not in expected]
    if missing:
        problems.append(f"missing columns: {missing}")
    if extra:
        problems.append(f"unexpected columns: {extra}")
    present = [c for c in expected if c in X.columns]
    non_numeric = [c for c in present if not pd.api.types.is_numeric_dtype(X[c])
                   or pd.api.types.is_bool_dtype(X[c])]
    if non_numeric:
        problems.append(f"non-numeric columns: {non_numeric}")
    out_of_range = []
    for c in present:
        if c in non_numeric:
            continue
        v = X[c].to_numpy(dtype=float)
        bad = ~np.isfinite(v)
        if c in SHARE_FEATURES:
            bad |= (v < 0) | (v > 100)
            rng = "0-100 (%)"
        elif c in BINARY_FEATURES:
            bad |= ~np.isin(v, (0.0, 1.0))
            rng = "0 or 1"
        elif c in UNIT_INTERVAL_FEATURES:
            bad |= (v < 0) | (v > 1)
            rng = "0-1"
        elif c in NONNEGATIVE_FEATURES:
            bad |= v < 0
            rng = ">= 0"
        else:
            rng = "finite"
        if bad.any():
            rows = [str(i) for i in X.index[bad][:5]]
            out_of_range.append(f"{c} (expected {rng}; {int(bad.sum())} row(s), e.g. index {', '.join(rows)})")
    if out_of_range:
        problems.append("out-of-range or non-finite values: " + "; ".join(out_of_range))
    if problems:
        raise ValueError("Invalid feature matrix -- " + " | ".join(problems))


def load_ward_features() -> pd.DataFrame:
    """data/processed/ward_features.csv (written by scripts/01_build_dataset.py) as a validated
    matrix with index ward_no, columns in dictionary order. Floats are read back exactly."""
    if not WARD_FEATURES.exists():
        raise FileNotFoundError(f"{rel(WARD_FEATURES)} not found: run python scripts/01_build_dataset.py")
    X = pd.read_csv(WARD_FEATURES, float_precision="round_trip").set_index("ward_no")
    names = feature_names()
    if list(X.columns) != names:
        raise ValueError(f"{rel(WARD_FEATURES)} does not match the feature dictionary: "
                         "re-run python scripts/01_build_dataset.py")
    validate_features(X)
    return X
