"""
Bengaluru ward quality dashboard (Streamlit).

Run from the repository root:

    streamlit run dashboard/app.py

Pages: Overview, Maps, Simulate rank, New year, same city, Map, Ward profile, Diagnostics, What-if,
Compare wards, Rankings, Scoring rule, About, Technical view.

The dashboard only READS artefacts written by the numbered scripts; it never re-estimates
anything, so every number it shows can be traced to a file:

  results/ward_table.csv               official WQS 2013 + components, zone, out-of-fold prediction,
                                       80% CV+ interval, residual            (scripts/02_benchmark.py)
  results/ward_diagnostics.csv         out-of-fold domain contributions      (scripts/06_ward_diagnostics.py)
  results/ward_deficits.csv            material deficits, indicators to examine (scripts/06)
  results/metrics.json                 the single source of headline numbers (scripts/02)
  models/final_model.joblib            final ridge model, loaded through wardq.models.load_final_model
                                       (version- and data-checked)            (scripts/05_train_final_model.py)
  data/processed/ward_features.csv     model inputs in their raw units        (scripts/01_build_dataset.py)
  data/reference/feature_dictionary.csv  labels, units, domains, directions, actionable flags
  data/raw/BBMP_oldWards.geojson       198-ward boundaries, 2009-2022 delimitation (DataMeet, CC BY-SA 2.5 IN)

Problems of the earlier dashboards that this file is built to avoid (owner's issue numbers):

  3   The map joins the 198 wards to the 198-ward 2009-2022 layer on properties.WARD_NO
      (tests/test_map.py checks every ward and name).
  4   What-if change = predict(modified) - predict(unmodified) of the final model, so it is exactly 0
      when nothing is changed. A model rank is shown only as a band, with the range of ranks that fits
      (see "Bands" below), never as a single rank.
  10  Every prediction shown comes from the benchmarked final model specification: out-of-fold
      predictions and intervals from results/, the fitted final model only for what-if changes.
  11  Zones come from the documented ward-zone lookup (through results/ward_table.csv).
  15  What-if: association wording, observed-range limits, compositional totals kept, linked inputs
      updated together, ward-bootstrap range of the change.
  22  Values are shown in raw units from the feature dictionary; no scaled value is displayed.
  23  Headline numbers are read from results/metrics.json only.

Also: no league-table labels (the two labels the earlier dashboards used), the official rank is tie-aware, no in-sample
predictions, no caste or tribe variables, and non-causal wording throughout.

Bands (a product decision taken after the map work, which supersedes the earlier "no rank" rule).
The page now shows rank information, as five bands of 20% counted from the lowest score up. Why: the
official score is an exact average of the five front scores (the Scoring rule page shows the check), but
the order is not stable between the 2010 and 2013 rounds, so one rank overclaims what the data support.
Between the two rounds the median ward moved 38 places, 68% moved more than 20 places, the rank
correlation was 0.49, 20 of the 40 wards in the bottom fifth of 2013 were also in it in 2010, and with
five bands the same band held 32% of the time and within one band 75% (docs/MODEL_CARD.md, "Bands").
A tie is never split across a band edge, so a band holds about 40 wards (38 to 41 here). A model rank appears only
next to its band and with the range of ranks that fits its interval. A band describes where a ward sits;
it is not a rating and not a decision rule, and within the core the model cannot separate wards at all.
"""
from __future__ import annotations

import io
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import shapely  # noqa: E402
import streamlit as st  # noqa: E402
from shapely.geometry import mapping, shape  # noqa: E402

from wardq import config as C  # noqa: E402
from wardq import features as F  # noqa: E402
from wardq import models as M  # noqa: E402
from wardq import validation as V  # noqa: E402
from wardq import uncertainty as U  # noqa: E402
from wardq.explain import CONTEXT_GROUP, NO_DEFICIT, NOT_INTERPRETED_GROUP  # noqa: E402
from wardq.validation import read_result_csv  # noqa: E402

TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import predict_from_inputs as P  # noqa: E402

# --------------------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------------------
APP_TITLE = "Bengaluru ward quality"
PAGES = ("Overview", "Maps", "Simulate rank", "New year, same city", "Map", "Ward profile",
         "Diagnostics", "What-if", "Compare wards", "Rankings", "Ward recommendation", "Scoring rule",
         "About", "Technical view")
MAP_TITLE = "Bengaluru, 198 wards (2009-2022 delimitation)"
FEATURE_ID_KEY = "properties.WARD_NO"
SIMPLIFY_DEG = 1e-5        # polygon simplification for display (about 1 m)
COORD_DECIMALS = 5         # coordinate rounding for display (about 1 m)
SAME_TOL = 1e-9            # a setting this close to the ward's value counts as unchanged
GROUP_TOL = 0.05           # percentage points: tolerance for a census question's total

TABLE_PATH = C.RESULTS / "ward_table.csv"
LEAKAGE_PATH = C.RESULTS / "leakage_demo.json"
DIAGNOSTICS_PATH = C.RESULTS / "ward_diagnostics.csv"
DEFICITS_PATH = C.RESULTS / "ward_deficits.csv"
WARDS_CSV = C.DATA_PROCESSED / "wards.csv"          # the 198 wards with the five front scores

# Artefact -> what produces it (shown when one is missing).
ARTEFACTS: dict[Path, str] = {
    C.WARD_FEATURES: "python scripts/01_build_dataset.py",
    TABLE_PATH: "python scripts/02_benchmark.py",
    C.METRICS_PATH: "python scripts/02_benchmark.py",
    C.FINAL_MODEL_PATH: "python scripts/05_train_final_model.py",
    C.MODEL_CARD_PATH: "python scripts/05_train_final_model.py",
    DIAGNOSTICS_PATH: "python scripts/06_ward_diagnostics.py",
    DEFICITS_PATH: "python scripts/06_ward_diagnostics.py",
    F.FEATURE_DICTIONARY_PATH: "restore data/reference/feature_dictionary.csv from the repository",
    C.GEOJSON: "restore data/raw/BBMP_oldWards.geojson from the repository",
    WARDS_CSV: "restore data/processed/wards.csv from the repository",
    C.DATABOOK: "restore data/reference/wqs2013_databook_categories.csv from the repository",
}

TABLE_COLUMNS = ("ward_no", "ward_name", "zone", "outer_zone", "constituency", "wqs_2013", "rank_2013",
                 "rank_2013_databook", *C.COMPONENTS, "pred_oof", "pi80_lo", "pi80_hi", "residual")
COMPONENT_LABELS = {"water_2013": "Water", "environment_2013": "Environment",
                    "sanitation_2013": "Sanitation", "mobility_2013": "Mobility",
                    "amenities_2013": "Amenities"}

OFFICIAL_LABEL = "Official WQS 2013"
OOF_LABEL = "Out-of-fold prediction"
RANK_LABEL = "Rank by official score, 2013"
RANK_HELP = ("Tie-aware rank of the published two-decimal score: wards with the same score share the best "
             "rank. The Databook's own rank breaks ties.")
INTERVAL_LABEL = "80% interval"

# label -> (ward_table column, colour-scale kind)
MAP_VARIABLES: dict[str, tuple[str, str]] = {
    "Official WQS 2013 (Janaagraha Databook)": ("wqs_2013", "score"),
    "Water component, 2013": ("water_2013", "component"),
    "Environment component, 2013": ("environment_2013", "component"),
    "Sanitation component, 2013": ("sanitation_2013", "component"),
    "Mobility component, 2013": ("mobility_2013", "component"),
    "Amenities component, 2013": ("amenities_2013", "component"),
    "Out-of-fold prediction (final model)": ("pred_oof", "score"),
    "Residual: official score minus out-of-fold prediction": ("residual", "residual"),
}

# The five fronts of the official 2013 score, in the Databook's order. Each front collects the marketed
# inputs that measure that service (feature dictionary); the two least favourable of them are shown in the
# hover text. Only inputs with a reviewed direction (+1/-1) can be judged, so context inputs stay out.
FRONT_LABELS = ("Water", "Environment", "Sanitation", "Mobility", "Amenities")
FRONT_COLUMNS = {label: column for column, label in COMPONENT_LABELS.items()}
FRONT_KEYS = tuple(FRONT_COLUMNS.values())      # the five front columns, in the Databook's order
FRONT_FEATURES: dict[str, tuple[str, ...]] = {
    "Water": ("water_tap_treated", "water_tap_untreated", "water_within_premises", "water_near_premises",
              "water_away", "water_tubewell", "water_handpump"),
    "Environment": ("vehicles_per_10k", "vehicles_per_tonne", "parks_per_1k", "park_m2_per_cap"),
    "Sanitation": ("drain_closed", "drain_open", "drain_none", "lat_flush_sewer", "lat_pit_open",
                   "lat_public", "open_defecation"),
    "Mobility": ("road_density", "lights_per_km", "busstops_per_km2", "log_busroutes"),
    "Amenities": ("playgrounds_per_1k", "pg_m2_per_cap"),
}
FRONT_NOTES: dict[str, str] = {
    "Water": "Household drinking water in Census 2011: the main source and where it is.",
    "Environment": "Municipal waste collection and public green space: collection vehicles, parks and park "
                    "area per resident.",
    "Sanitation": "Household sanitation and drainage in Census 2011: the kind of latrine and where waste "
                  "water goes.",
    "Mobility": "Roads and public transport: road density, streetlights per road-km, bus stops and bus routes.",
    "Amenities": "Public playgrounds per resident.",
}
LAND_COLOR = "#f2f0ec"         # land background of the map (light, so the wards stand out)

# Rank bands (product decision): five bands of 20% of the 198 wards, counted from the lowest score up:
# bottom, lower, middle, upper and top fifth. A position, not a rating.
# A tie is never split across a band edge, so a band holds about 40 wards (38 to 41 here). A position;
# it is not a rating of the ward, and within the core the model cannot separate wards.
BAND_LABELS = ("Bottom fifth", "Lower fifth", "Middle fifth", "Upper fifth", "Top fifth")
BAND_SHARE = 0.2
BAND_HELP = ("Five bands of 20% of the 198 wards, counted from the lowest score up. A tie is never split "
             "across a band edge, so a band holds about 40 wards (38 to 41 in these data). A band says where a "
             "ward sits; it is not a rating and not a decision rule.")
SIM_METHOD = ("Method: the model re-scores the 198 wards with this ward's inputs changed; the other wards "
              "are unchanged, so this is a model-based what-if, not a forecast.")

# Colours (validated reference palette of the data-viz guidelines): one-hue sequential ramp for
# magnitudes, blue/red with a grey midpoint for signed values, fixed categorical order.
SEQUENTIAL = [[0.0, "#cde2fb"], [1 / 6, "#9ec5f4"], [2 / 6, "#6da7ec"], [3 / 6, "#3987e5"],
              [4 / 6, "#256abf"], [5 / 6, "#184f95"], [1.0, "#0d366b"]]
DIVERGING = [[0.0, "#a32b2b"], [0.25, "#e66767"], [0.5, "#f0efec"], [0.75, "#6da7ec"],
             [1.0, "#184f95"]]
POSITIVE, NEGATIVE, NEUTRAL = "#2a78d6", "#e34948", "#898781"
HIGHLIGHT = "#eb6834"
ZONE_LINE = "#262624"
CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")

# Features shown first on the ward profile and in comparisons (all must be in the dictionary).
KEY_INDICATORS = ("water_tap_treated", "water_within_premises", "lat_flush_sewer", "lat_within_premises",
                  "drain_closed", "light_electric", "road_density", "lights_per_km", "busstops_per_km2",
                  "log_busroutes", "parks_per_1k", "vehicles_per_10k", "log_pop", "log_density",
                  "log_pop_growth", "hh_size_mean")

# What-if links between inputs (verified on the data by tests/test_dashboard.py).
LATRINE_WITHIN = ("lat_flush_sewer", "lat_flush_septic", "lat_flush_other", "lat_pit_slab", "lat_pit_open",
                  "nightsoil_open_drain", "nightsoil_human", "nightsoil_animal")
LATRINE_SUBTOTAL = "lat_within_premises"
ROAD_DENSITY, LIGHTS_PER_KM, LIGHTS_PER_1K = "road_density", "lights_per_km", "lights_per_1k"
VEHICLES_PER_10K, VEHICLES_PER_TONNE = "vehicles_per_10k", "vehicles_per_tonne"
# Inputs never set directly: they follow from other inputs.
DERIVED_INPUTS = {
    LATRINE_SUBTOTAL: "subtotal of the latrine types within the premises",
    LIGHTS_PER_1K: "same streetlights, counted per 1,000 residents of 2011",
    VEHICLES_PER_TONNE: "same collection vehicles, counted per tonne of daily waste",
}
GROUP_TITLES = {
    "water_source": "Main source of drinking water",
    "water_location": "Location of the drinking-water source",
    "latrine": "Type of latrine, or none within the premises",
    "drainage": "Waste-water outlet",
    "lighting": "Main source of lighting",
}

ASSOCIATION_NOTE = (
    "**Association, not cause.** The change shown is how the final model's prediction moves when these "
    "inputs take these values while every other input stays as it is. The model learned associations "
    "across 198 wards from census and municipal data; it does not know what an intervention would do. "
    "Inputs are correlated with each other, so some associations run against intuition. Treat the result "
    "as a question to examine in the field, not as an expected effect."
)
DIAGNOSTIC_CAVEAT = (
    "These diagnostics explain the model's **out-of-fold prediction** for this ward, not the official "
    "score. They list indicators associated with a lower predicted score; examine them in a field audit. "
    "They are neither causes nor advice on what to do."
)
MAP_ATTRIBUTION = ("Ward boundaries: DataMeet, Municipal_Spatial_Data, BBMP_oldWards.geojson "
                   "(CC BY-SA 2.5 India). Scores: Janaagraha, Ward Quality Score Databook 2013.")
PAPER_TITLE = ("How much of ward service quality can census data predict? Leakage-audited, spatially "
               "validated evidence from Bengaluru's 198 wards")


class ArtefactError(RuntimeError):
    """An input file of the dashboard is missing or inconsistent (the message says how to fix it)."""


# --------------------------------------------------------------------------------------------------
# Raw-unit display of model inputs
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Display:
    """How a log-scale feature is shown in its natural unit (monotone increasing transforms)."""
    label: str
    unit: str
    to_display: Callable[[np.ndarray], np.ndarray]
    from_display: Callable[[np.ndarray], np.ndarray]


LOG_DISPLAY: dict[str, Display] = {
    "log_pop": Display("Population, 2011", "persons", np.exp, np.log),
    "log_density": Display("Population density, 2011", "persons per km²", np.exp, np.log),
    "log_area": Display("Ward area", "km²", np.exp, np.log),
    "log_pop_growth": Display("Population growth 2001-2011", "% change",
                              lambda v: 100.0 * np.expm1(v), lambda d: np.log1p(np.asarray(d) / 100.0)),
    "log_busroutes": Display("Bus routes serving the ward", "routes", np.expm1, np.log1p),
}


def display_label(feature: str, dictionary: pd.DataFrame) -> str:
    return LOG_DISPLAY[feature].label if feature in LOG_DISPLAY else str(dictionary.at[feature, "label"])


def display_unit(feature: str, dictionary: pd.DataFrame) -> str:
    return LOG_DISPLAY[feature].unit if feature in LOG_DISPLAY else str(dictionary.at[feature, "unit"])


def to_display(feature: str, values):
    """Model units -> the unit shown to users (identity except for the log features)."""
    if feature in LOG_DISPLAY:
        return LOG_DISPLAY[feature].to_display(np.asarray(values, dtype=float))
    return np.asarray(values, dtype=float)


def from_display(feature: str, value: float) -> float:
    if feature in LOG_DISPLAY:
        return float(LOG_DISPLAY[feature].from_display(np.asarray(value, dtype=float)))
    return float(value)


def fmt_display(feature: str, value: float, dictionary: pd.DataFrame) -> str:
    """A displayed value, in its unit, with a precision that suits the unit."""
    v = float(value)
    unit = display_unit(feature, dictionary)
    if not math.isfinite(v):
        raise ValueError(f"non-finite value for {feature}")
    if unit.startswith("indicator"):
        return "yes" if v >= 0.5 else "no"
    if unit.startswith("%"):
        return f"{v:.1f}"
    if unit in ("persons", "persons per km²", "routes", "count"):
        return f"{v:,.0f}"
    a = abs(v)
    if a >= 100:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    if a >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def compare_to_median(value: float, median: float, direction: int) -> str:
    """Direction-aware wording (the dictionary's reviewed direction; 0 = context, no judgement)."""
    if math.isclose(value, median, rel_tol=1e-9, abs_tol=1e-12):
        return "equal"
    above = value > median
    if direction == 0:
        return "above" if above else "below"
    return "more favourable" if above == (direction > 0) else "less favourable"


def plural(noun: str) -> str:
    """'zone' -> 'zones', 'assembly constituency' -> 'assembly constituencies'."""
    return noun[:-1] + "ies" if noun.endswith("y") else noun + "s"


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def fmt_change(change: float) -> str:
    """A what-if change in WQS points: exactly '0.000' when nothing changed, and never a signed zero
    (a change too small for three decimals is shown with four)."""
    if change == 0:
        return "0.000"
    a = abs(change)
    return f"{change:+.3f}" if a >= 5e-4 else f"{change:+.4f}" if a >= 5e-5 else f"{change:+.1e}"


# --------------------------------------------------------------------------------------------------
# Loading and checking the artefacts (cached; the file stamps refresh the cache after a re-run)
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Data:
    wards: pd.DataFrame          # results/ward_table.csv, index ward_no
    X: pd.DataFrame              # data/processed/ward_features.csv (model units), index ward_no
    dictionary: pd.DataFrame     # feature dictionary, index feature
    diagnostics: pd.DataFrame    # results/ward_diagnostics.csv
    deficits: pd.DataFrame       # results/ward_deficits.csv, index ward_no
    metrics: dict                # results/metrics.json
    medians: pd.Series           # city medians in model units (as in the diagnostics)
    display_medians: pd.Series   # city medians in display units (median of the converted values)
    zone_display_medians: pd.DataFrame   # zone x feature medians in display units
    bands_official: pd.Series    # band of each ward on the official 2013 score
    bands_model: pd.Series       # band of each ward on the out-of-fold prediction
    path: str = "shipped"        # shipped | scored (path 1) | uploaded (path 2)
    year: str = "2013"
    label: str = ""              # how the numbers of this table were made, in plain words
    boundary: object | None = None   # uploaded Geometry for a crosswalk year


def _stamp(path: Path) -> int:
    return path.stat().st_mtime_ns


def missing_artefacts() -> list[str]:
    return [f"{C.rel(p)}  ->  {how}" for p, how in ARTEFACTS.items() if not p.exists()]


def _check_ward_set(name: str, wards: pd.Index, expected: pd.Index) -> None:
    if wards.duplicated().any():
        raise ArtefactError(f"{name} has duplicated wards.")
    if set(wards) != set(expected):
        raise ArtefactError(f"{name} does not cover the same {len(expected)} wards as results/ward_table.csv; "
                            "re-run the scripts in order (run_all.sh).")


def whatif_options(dictionary: pd.DataFrame) -> list[str]:
    """Inputs offered on the what-if page: actionable, and not derived from other inputs."""
    return [f for f in dictionary.index if dictionary.at[f, "actionable"] and f not in DERIVED_INPUTS]


def check_dashboard_dictionary(dictionary: pd.DataFrame) -> None:
    """The dashboard's assumptions about the dictionary; raises ArtefactError listing the problems."""
    problems = []
    logs = [f for f in dictionary.index if str(dictionary.at[f, "unit"]).startswith("log")]
    if sorted(logs) != sorted(LOG_DISPLAY):
        problems.append(f"log-scale features {sorted(logs)} differ from the dashboard's raw-unit "
                        f"conversions {sorted(LOG_DISPLAY)}")
    needed = set(KEY_INDICATORS) | set(LATRINE_WITHIN) | set(DERIVED_INPUTS) | {
        ROAD_DENSITY, LIGHTS_PER_KM, VEHICLES_PER_10K, "log_pop", "log_area", "waste_kg_cap"} \
        | {f for feats in FRONT_FEATURES.values() for f in feats}
    absent = sorted(needed - set(dictionary.index))
    if absent:
        problems.append(f"features used by the dashboard are missing from the dictionary: {absent}")
    else:
        groups = dictionary["compositional_group"]
        for f in whatif_options(dictionary):
            g = groups[f]
            if not g:
                continue
            if g not in GROUP_TITLES:
                problems.append(f"no title for the census question '{g}' of {f}")
            members = groups.index[groups == g]
            if not dictionary.loc[members, "actionable"].all():
                problems.append(f"census question '{g}' mixes actionable and context answers")
        for f in (ROAD_DENSITY, LIGHTS_PER_KM, VEHICLES_PER_10K):
            if groups[f]:
                problems.append(f"{f} is expected outside any census question")
        if any(groups[f] != "latrine" for f in LATRINE_WITHIN):
            problems.append("the latrine types within the premises must belong to the 'latrine' question")
        for front, feats in FRONT_FEATURES.items():
            judged = [f for f in feats if int(dictionary.at[f, "direction"]) != 0]
            if len(judged) < 2:
                problems.append(f"the {front} front needs two indicators with a reviewed direction")
    if problems:
        raise ArtefactError("feature_dictionary.csv does not match the dashboard: " + "; ".join(problems))


@st.cache_data(show_spinner="Loading the results ...")
def _load_data(stamps: tuple[int, ...]) -> Data:  # stamps only key the cache
    dictionary = F.load_feature_dictionary().set_index("feature")
    X = F.load_ward_features()
    wards = read_result_csv(TABLE_PATH)
    missing_cols = [c for c in TABLE_COLUMNS if c not in wards.columns]
    if missing_cols:
        raise ArtefactError(f"results/ward_table.csv lacks {missing_cols}; re-run python scripts/02_benchmark.py")
    wards = wards.set_index("ward_no").sort_index()
    if len(wards) != C.N_WARDS or wards.index.duplicated().any():
        raise ArtefactError(f"results/ward_table.csv must have {C.N_WARDS} unique wards, found {len(wards)}")
    if wards[[c for c in TABLE_COLUMNS if c != "ward_no"]].isna().any().any():
        raise ArtefactError("results/ward_table.csv has empty cells; re-run python scripts/02_benchmark.py")
    bad_zones = sorted(set(wards["zone"]) - set(C.ZONES))
    if bad_zones:
        raise ArtefactError(f"results/ward_table.csv has unknown zones {bad_zones}")
    _check_ward_set("data/processed/ward_features.csv", X.index, wards.index)
    X = X.loc[wards.index]

    diagnostics = read_result_csv(DIAGNOSTICS_PATH)
    _check_ward_set("results/ward_diagnostics.csv", pd.Index(diagnostics["ward_no"].unique()), wards.index)
    deficits = read_result_csv(DEFICITS_PATH).set_index("ward_no")
    _check_ward_set("results/ward_deficits.csv", deficits.index, wards.index)

    with open(C.METRICS_PATH, encoding="utf-8") as fh:
        metrics = json.load(fh)
    if metrics.get("final_model") != M.FINAL_MODEL or metrics.get("n_features") != X.shape[1] \
            or metrics.get("n_wards") != len(wards):
        raise ArtefactError("results/metrics.json does not describe the current final model and data; "
                            "re-run python scripts/02_benchmark.py")
    check_dashboard_dictionary(dictionary)
    medians = X.median()
    # Medians in the units shown: for a log input the median of exp(x) is not exp(median of x) when the
    # number of wards is even, so the converted values are summarised, not the converted median.
    shown = pd.DataFrame({f: to_display(f, X[f].to_numpy()) for f in X.columns}, index=X.index)
    display_medians = shown.median()
    zone_display_medians = shown.groupby(wards["zone"]).median()
    bands_official = band_positions(wards["wqs_2013"])
    bands_model = band_positions(wards["pred_oof"])
    return Data(wards, X, dictionary.loc[list(X.columns)], diagnostics, deficits, metrics, medians,
                display_medians, zone_display_medians, bands_official, bands_model)


def load_data() -> Data:
    missing = missing_artefacts()
    if missing:
        raise ArtefactError("Missing input files (run the command after the arrow):\n- " + "\n- ".join(missing))
    return _load_data(tuple(_stamp(p) for p in ARTEFACTS))


@st.cache_resource(show_spinner="Loading the final model ...")
def _load_final_model(stamps: tuple[int, ...]) -> dict:  # stamps only key the cache
    return M.load_final_model()


def load_final_model() -> dict:
    """The final model via wardq.models.load_final_model (raises FinalModelError with the fix)."""
    return _load_final_model(tuple(_stamp(p) for p in (C.FINAL_MODEL_PATH, C.MODEL_CARD_PATH, C.WARD_FEATURES)))


@st.cache_data(show_spinner=False)
def _load_model_card(stamp: int) -> dict:  # stamp only keys the cache
    with open(C.MODEL_CARD_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def load_final_model_card() -> dict:
    """models/model_card.json: the saved model's own record of its settings."""
    return _load_model_card(_stamp(C.MODEL_CARD_PATH))


@st.cache_data(show_spinner=False)
def _load_leakage(stamp: int) -> dict:  # stamp only keys the cache
    with open(LEAKAGE_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def load_leakage() -> dict:
    """results/leakage_demo.json: the leakage audit written by scripts/03_leakage_demo.py."""
    return _load_leakage(_stamp(LEAKAGE_PATH))


@dataclass(frozen=True)
class Geometry:
    geojson: dict                                    # simplified, WARD_NO as int
    names: dict[int, str]                            # WARD_NO -> WARD_NAME of the layer
    ward_lines: dict[int, tuple[list, list]]         # outline of each ward (lon, lat)
    zone_lines: dict[str, tuple[list, list]]         # outline of each zone (lon, lat)


def _round_coords(coords):
    if isinstance(coords[0], (int, float)):
        return [round(float(coords[0]), COORD_DECIMALS), round(float(coords[1]), COORD_DECIMALS)]
    return [_round_coords(c) for c in coords]


def _outline(geom) -> tuple[list, list]:
    """Exterior and interior rings as one line trace (None separates rings)."""
    lons, lats = [], []
    for poly in getattr(geom, "geoms", [geom]):
        for ring in (poly.exterior, *poly.interiors):
            xs, ys = ring.coords.xy
            lons += [round(v, COORD_DECIMALS) for v in xs] + [None]
            lats += [round(v, COORD_DECIMALS) for v in ys] + [None]
    return lons, lats


def normalise_name(name: str) -> str:
    """Ward name for comparisons: case, punctuation, spacing and the word 'ward' ignored."""
    text = "".join(ch if ch.isalnum() else " " for ch in str(name).casefold())
    return " ".join(w for w in text.split() if w != "ward")


@st.cache_resource(show_spinner="Loading the ward map ...")
def _load_geometry(stamp: int, ward_info: tuple[tuple[int, str, str], ...],
                   allow_fewer: bool = False) -> Geometry:
    """The 198-ward layer for display; refuses to draw if wards or names disagree with the data."""
    with open(C.GEOJSON, encoding="utf-8") as fh:
        raw = json.load(fh)
    shapes, names, feats = {}, {}, []
    for feat in raw["features"]:
        props = feat["properties"]
        ward = int(props["WARD_NO"])
        if ward != props["WARD_NO"] or ward in shapes:
            raise ArtefactError(f"{C.rel(C.GEOJSON)}: WARD_NO {props['WARD_NO']} is not a unique whole number")
        geom = shape(feat["geometry"])
        shapes[ward] = geom
        names[ward] = str(props["WARD_NAME"])
        simple = geom.simplify(SIMPLIFY_DEG, preserve_topology=True)
        feats.append({"type": "Feature",
                      "properties": {"WARD_NO": ward, "WARD_NAME": names[ward]},
                      "geometry": {"type": simple.geom_type,
                                   "coordinates": _round_coords(mapping(simple)["coordinates"])}})
    data_wards = {ward for ward, _, _ in ward_info}
    if data_wards - set(shapes):
        raise ArtefactError(f"{C.rel(C.GEOJSON)} has no polygon for wards "
                            f"{sorted(data_wards - set(shapes))}")
    if not allow_fewer and set(shapes) - data_wards:
        raise ArtefactError(f"{C.rel(C.GEOJSON)} and results/ward_table.csv disagree: polygons without data "
                            f"{sorted(set(shapes) - data_wards)}")
    # The data's ward names come from this layer and were checked against the Databook and the ward list
    # when the data were built (wardq.data); this check guards against a different layer file at run time.
    renamed = [w for w, _, name in ward_info if normalise_name(name) != normalise_name(names[w])]
    if renamed and not allow_fewer:      # an uploaded year may use its own spellings of the names
        raise ArtefactError(f"ward names differ between {C.rel(C.GEOJSON)} and the data for wards {renamed}")
    zones: dict[str, list] = {}
    for ward, zone, _ in ward_info:
        zones.setdefault(zone, []).append(shapes[ward])
    zone_lines = {z: _outline(shapely.union_all(gs)) for z, gs in sorted(zones.items())}
    ward_lines = {w: _outline(g) for w, g in shapes.items()}
    return Geometry({"type": "FeatureCollection", "features": feats}, names, ward_lines, zone_lines)


def load_geometry(wards: pd.DataFrame, allow_fewer: bool = False) -> Geometry:
    """The ward layer for display. An uploaded year may cover fewer than the 198 wards (allow_fewer)."""
    info = tuple((int(w), str(z), str(n)) for w, z, n in zip(wards.index, wards["zone"], wards["ward_name"]))
    return _load_geometry(_stamp(C.GEOJSON), info, allow_fewer)


def geometry_for(data: Data) -> Geometry:
    """The ward layer for display: the uploaded boundary for a crosswalk year, else the 198-ward layer."""
    if data.boundary is not None:
        return data.boundary
    return load_geometry(data.wards, allow_fewer=data.path != "shipped")


# --------------------------------------------------------------------------------------------------
# Small helpers on the data
# --------------------------------------------------------------------------------------------------
def ward_title(data: Data, ward: int) -> str:
    return f"Ward {ward} · {data.wards.at[ward, 'ward_name']}"


def has_model(data: Data) -> bool:
    """Every year is shown with the frozen 2013 model, so model numbers are always present."""
    return True


def source_phrase(data: Data) -> str:
    """Where the score column of this view comes from, in plain words."""
    if data.path == "shipped":
        return "the official 2013 score"
    if data.path == "scored":
        return "predicted by the 2013 model"
    return "from the uploaded file"


def rank_label(data: Data) -> str:
    """The label of the rank: the official 2013 rank, or the rank of an uploaded year's score."""
    if data.path == "shipped":
        return RANK_LABEL
    if data.path == "scored":
        return f"Rank by predicted score, {data.year}"
    return f"Rank by score, {data.year}"


def official_label(data: Data) -> str:
    """The label of the score: the published 2013 score, or an uploaded year's score with its source."""
    if data.path == "shipped":
        return OFFICIAL_LABEL
    if data.path == "scored":
        return f"Predicted score, {data.year} (2013 model)"
    return f"Score, {data.year} (from the uploaded file)"


def oof_label(data: Data) -> str:
    """The label of the 2013 model's prediction for this view."""
    return OOF_LABEL if data.path == "shipped" else f"2013 model prediction, {data.year}"


def model_for(data: Data) -> dict:
    """The model behind the numbers: always the saved 2013 final model."""
    return load_final_model()


def tie_count(data: Data, ward: int) -> int:
    """Number of OTHER wards with exactly the same published two-decimal score."""
    score = data.wards.at[ward, "wqs_2013"]
    return int((data.wards["wqs_2013"] == score).sum() - 1)


def rank_text(data: Data, ward: int) -> str:
    return f"{int(data.wards.at[ward, 'rank_2013'])} of {len(data.wards)}"


def databook_rank_text(data: Data, ward: int) -> str:
    return f"{int(data.wards.at[ward, 'rank_2013_databook'])} of {len(data.wards)}"


def band_positions(scores: pd.Series) -> pd.Series:
    """
    The band of every ward: five bands of 20% counted from the lowest score up.

    A band depends only on how many wards have a strictly lower score, so a tie is never split across a
    band edge and a band holds about 40 wards (38 to 41 here). The same scores always give the same bands.
    """
    s = pd.Series(np.asarray(scores, dtype=float), index=scores.index)
    n = len(s)
    if n == 0:
        return s
    below = {float(v): int((s < v).sum()) for v in np.unique(s.to_numpy())}
    band = {v: min(len(BAND_LABELS) - 1, int(below[v] / (BAND_SHARE * n))) for v in below}
    return s.map(lambda v: BAND_LABELS[band[float(v)]])


def band_for_score(score: float, others) -> str:
    """The band one ward's score falls in, against the other wards' scores (the rule of band_positions)."""
    other = np.asarray(others, dtype=float)
    n = len(other) + 1
    below = int((other < float(score)).sum())
    return BAND_LABELS[min(len(BAND_LABELS) - 1, int(below / (BAND_SHARE * n)))]


def band_index(band: str) -> int:
    return BAND_LABELS.index(band)


def model_rank(score: float, others) -> int:
    """Tie-aware rank of one score against the others: 1 = the highest, equal scores share the best rank."""
    return 1 + int((np.asarray(others, dtype=float) > float(score)).sum())


def model_rank_range(lo: float, hi: float, others) -> tuple[int, int]:
    """The (best, worst) model rank that fits an interval on the score: a higher score is a better rank."""
    return model_rank(hi, others), model_rank(lo, others)


def move_reliability(change_lo: float, change_hi: float, bands_moved: int) -> tuple[bool, str]:
    """Is a band move larger than the model's error? Returns (reliable, why not)."""
    why = []
    if float(change_lo) <= 0.0 <= float(change_hi):
        why.append("the range of the change contains zero")
    if int(bands_moved) == 0:
        why.append("the band does not change")
    return (not why), " and ".join(why)


def interval_text(row: pd.Series) -> str:
    return f"{row['pi80_lo']:.2f} to {row['pi80_hi']:.2f}"


def n_repeats(data: Data) -> int:
    return int(data.metrics["random_cv"]["n_repeats"])


def core_caveat(data: Data) -> str:
    """Caveat for a core ward: the model does not rank wards within the core (metrics.json)."""
    wg = data.metrics["within_group"]["core"]
    return (f"Core ward: among the {wg['n']} core wards the model does not separate better from worse wards "
            f"(R² {wg['r2_around_group_mean']:.2f} around the core mean, Spearman {wg['spearman']:.2f}; see "
            "About), so read this prediction and its diagnostics with caution.")


def coverage_caveat(data: Data) -> str:
    """How unevenly the 80% intervals cover different kinds of ward (metrics.json)."""
    q = data.metrics["intervals"]["conditional_coverage"]["by_observed_quintile"]
    return (f"The intervals have nearly constant width, so they miss more often for wards with very low or very "
            f"high official scores: in cross-validation they covered {q['Q1_lowest']:.0%} of the 40 "
            f"lowest-scoring and {q['Q5_highest']:.0%} of the 40 highest-scoring wards.")


def indicator_table(data: Data, ward: int, feats: list[str]) -> pd.DataFrame:
    """Ward value vs zone and city medians, in raw units, with direction-aware wording."""
    zone = data.wards.at[ward, "zone"]
    rows = []
    for f in feats:
        direction = int(data.dictionary.at[f, "direction"])
        value = float(to_display(f, data.X.at[ward, f]))
        city = float(data.display_medians[f])
        zmed = float(data.zone_display_medians.at[zone, f])
        rows.append({
            "Indicator": display_label(f, data.dictionary),
            "Unit": display_unit(f, data.dictionary),
            "Ward": fmt_display(f, value, data.dictionary),
            f"{zone} zone median": fmt_display(f, zmed, data.dictionary),
            "City median": fmt_display(f, city, data.dictionary),
            "Compared with the city median": compare_to_median(value, city, direction),
            "Domain": data.dictionary.at[f, "domain"],
            "Reading": {1: "higher is better", -1: "lower is better", 0: "context"}[direction],
            "feature": f,
        })
    return pd.DataFrame(rows)


def ward_indicators(data: Data, ward: int) -> list[dict]:
    raw = data.deficits.at[ward, "indicators"]
    items = json.loads(raw) if raw else []
    if not isinstance(items, list):
        raise ArtefactError(f"results/ward_deficits.csv: indicators of ward {ward} are not a JSON list")
    return items


# --------------------------------------------------------------------------------------------------
# What-if: constrained modification of the actionable inputs (pure functions, unit-tested)
# --------------------------------------------------------------------------------------------------
@dataclass
class WhatIf:
    x_orig: pd.Series           # the ward's inputs (model units)
    x_mod: pd.Series            # modified inputs; equal (bit for bit) where nothing changed
    reasons: dict[str, str]     # changed feature -> how it changed
    problems: list[str]         # settings that cannot be honoured (no change is computed)
    notes: list[str]            # caveats shown with the result


def _same(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= SAME_TOL * max(1.0, abs(float(b)))


def rebalance(weights: np.ndarray, target: float, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray | None, str]:
    """
    Shares that must add up to ``target``: proportional to ``weights`` (the ward's own shares),
    each kept inside [lo, hi] (the observed range) by clamping and re-distributing the rest
    among the others. Returns (values, "") or (None, reason) when it cannot be done.
    """
    w = np.asarray(weights, dtype=float)
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if target < lo.sum() - GROUP_TOL or target > hi.sum() + GROUP_TOL:
        return None, (f"the other answers would have to add up to {target:.1f}%, outside what their observed "
                      f"ranges allow ({lo.sum():.1f}% to {hi.sum():.1f}%)")
    x = np.zeros_like(w)
    fixed = np.zeros(len(w), dtype=bool)
    for _ in range(len(w) + 1):
        free = ~fixed
        rest = target - x[fixed].sum()
        wf = w[free]
        if wf.sum() > 0:
            x[free] = rest * wf / wf.sum()
        elif abs(rest) <= GROUP_TOL:
            x[free] = 0.0
        else:
            return None, ("every other answer is 0% in this ward, so it is not defined where the remaining "
                          "households would go; also select the answer that should take them")
        over = free & (x > hi + 1e-12)
        under = free & (x < lo - 1e-12)
        if not (over.any() or under.any()):
            return x, ""
        x[over], x[under] = hi[over], lo[under]
        fixed |= over | under
    return None, "the answers could not be balanced within their observed ranges"


def apply_whatif(x: pd.Series, settings: Mapping[str, float], X: pd.DataFrame,
                 dictionary: pd.DataFrame) -> WhatIf:
    """
    Apply what-if settings (feature -> value in model units) to one ward's inputs ``x``.

    * Only the what-if options can be set; values are clamped to the range observed across the
      wards (with a note).
    * Answers to one census question keep the ward's total for that question: the answers that are
      not set are re-scaled in proportion to the ward's own shares, inside their observed ranges.
    * Linked inputs follow: the latrine subtotal, streetlights per 1,000 residents (same streetlight
      count as set by streetlights per road-km and road density) and vehicles per tonne of waste
      (same vehicle count as vehicles per 10,000 residents).
    Nothing that is not affected is touched, so with no change ``x_mod`` equals ``x`` exactly.
    """
    options = set(whatif_options(dictionary))
    unknown = sorted(set(settings) - options)
    if unknown:
        raise ValueError(f"not adjustable on the what-if page: {unknown}")
    lo, hi = X.min(), X.max()
    groups = dictionary["compositional_group"]
    x_mod = x.copy()
    reasons: dict[str, str] = {}
    problems: list[str] = []
    notes: list[str] = []

    changed = []
    for f, v in settings.items():
        if _same(v, x[f]):
            continue
        clamped = min(max(float(v), float(lo[f])), float(hi[f]))
        if clamped != float(v):
            notes.append(f"{dictionary.at[f, 'label']} was limited to the range observed across the wards.")
        x_mod[f] = clamped
        reasons[f] = "set on this page"
        changed.append(f)

    for g in sorted({groups[f] for f in changed if groups[f]}):
        members = list(groups.index[groups == g])
        fixed = [f for f in members if f in settings]
        free = [f for f in members if f not in settings]
        title = GROUP_TITLES[g]
        total = float(x[members].sum())
        target = total - float(x_mod[fixed].sum())
        if target < -GROUP_TOL:
            problems.append(f"{title}: the answers you set add up to {x_mod[fixed].sum():.1f}%, more than this "
                            f"ward's total of {total:.1f}% for the question. Lower one of them.")
            continue
        if not free:
            if abs(target) > GROUP_TOL:
                problems.append(f"{title}: all answers are set and add up to {x_mod[fixed].sum():.1f}%, but they "
                                f"must add up to this ward's total of {total:.1f}%. Deselect one so it can "
                                "take up the difference.")
            continue
        values, why = rebalance(x[free].to_numpy(float), max(target, 0.0), lo[free].to_numpy(float),
                                hi[free].to_numpy(float))
        if values is None:
            problems.append(f"{title}: {why}.")
            continue
        at_limit = []
        for f, v in zip(free, values):
            if v != x[f]:
                x_mod[f] = float(v)
                reasons[f] = f"re-balanced: other answer to '{title}' (total kept at {total:.1f}%)"
                if v in (lo[f], hi[f]):
                    at_limit.append(str(dictionary.at[f, "label"]))
        if at_limit:
            notes.append(f"{title}: held at the observed limit while re-balancing: {', '.join(at_limit)}.")

    if any(f in reasons for f in LATRINE_WITHIN):
        delta = float(x_mod[list(LATRINE_WITHIN)].sum() - x[list(LATRINE_WITHIN)].sum())
        if delta != 0:
            x_mod[LATRINE_SUBTOTAL] = min(max(float(x[LATRINE_SUBTOTAL]) + delta, 0.0), 100.0)
            reasons[LATRINE_SUBTOTAL] = "follows: " + DERIVED_INPUTS[LATRINE_SUBTOTAL]
    if ROAD_DENSITY in reasons or LIGHTS_PER_KM in reasons:
        pop, area = math.exp(float(x["log_pop"])), math.exp(float(x["log_area"]))
        road_km = float(x_mod[ROAD_DENSITY]) * area
        lights = float(x_mod[LIGHTS_PER_KM]) * road_km                 # as in features.build_features
        x_mod[LIGHTS_PER_1K] = lights / (pop / 1000.0)
        reasons[LIGHTS_PER_1K] = "follows: " + DERIVED_INPUTS[LIGHTS_PER_1K]
        if ROAD_DENSITY in reasons and LIGHTS_PER_KM not in reasons:
            notes.append("Road density changed with streetlights per road-km held, so the number of "
                         "streetlights changes with the road length.")
    if VEHICLES_PER_10K in reasons:
        pop = math.exp(float(x["log_pop"]))
        vehicles = float(x_mod[VEHICLES_PER_10K]) * pop / 1e4
        waste_tpd = float(x["waste_kg_cap"]) * pop / 1000.0
        x_mod[VEHICLES_PER_TONNE] = vehicles / waste_tpd               # as in features.build_features
        reasons[VEHICLES_PER_TONNE] = "follows: " + DERIVED_INPUTS[VEHICLES_PER_TONNE]

    outside = [f for f in reasons if not (lo[f] - 1e-9 <= x_mod[f] <= hi[f] + 1e-9)]
    if outside:
        notes.append("Outside the range observed across the 198 wards (the prediction is an extrapolation): "
                     + ", ".join(str(dictionary.at[f, "label"]) for f in outside) + ".")
    if problems:
        x_mod = x.copy()
        reasons = {}
    return WhatIf(x, x_mod, reasons, problems, notes)


def whatif_change(final: dict, wi: WhatIf) -> tuple[dict, pd.DataFrame]:
    """
    Change of the final model's prediction, predict(modified) - predict(unmodified), with its
    ward-bootstrap range, and the exact per-input split (coefficient / scale x input change).
    """
    feats = list(final["features"])
    A = wi.x_orig[feats].to_frame().T.astype(float)
    B = wi.x_mod[feats].to_frame().T.astype(float)
    res = M.predict_change(final, A, B, level=float(final["bootstrap_level"])).iloc[0]
    pipe = final["pipeline"]
    per_unit = pd.Series(np.ravel(pipe.named_steps["model"].coef_) / pipe.named_steps["scale"].scale_,
                         index=feats)
    delta = B.iloc[0] - A.iloc[0]
    split = per_unit * delta
    if not math.isclose(float(split.sum()), float(res["change"]), rel_tol=0, abs_tol=1e-9):
        raise RuntimeError("the per-input split does not add up to the model's change; the final model is "
                           "not the linear pipeline the dashboard expects")
    summary = {"change": float(res["change"]), "lo": float(res["change_lo"]), "hi": float(res["change_hi"])}
    return summary, split[delta != 0]


# --------------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------------
def map_label(data: Data, variable: str) -> str:
    """The name of a map variable on this data: the 2013 names for the official view, its own year otherwise."""
    if data.path == "shipped":
        return variable
    column, _ = MAP_VARIABLES[variable]
    if column == "wqs_2013":
        return official_label(data)
    front = COMPONENT_LABELS.get(column)
    if front:
        return f"{front}, {data.year} (as uploaded)"
    if column == "pred_oof":
        return oof_label(data)
    if column == "residual":
        return f"Residual, {data.year} (score minus 2013 model prediction)"
    return variable


def map_figure(data: Data, geo: Geometry, variable: str, selected: int | None, show_zones: bool) -> go.Figure:
    """Choropleth of one ward_table column on the 198-ward layer (joined on properties.WARD_NO)."""
    label = map_label(data, variable)
    column, kind = MAP_VARIABLES[variable]
    t = data.wards
    z = t[column].astype(float)
    if kind == "residual":
        m = float(np.abs(z).max())
        scale, zmin, zmax = DIVERGING, -m, m
    elif kind == "score":            # official score and prediction share one scale
        both = pd.concat([t["wqs_2013"], t["pred_oof"]])
        scale, zmin, zmax = SEQUENTIAL, float(both.min()), float(both.max())
    else:
        scale, zmin, zmax = SEQUENTIAL, float(z.min()), float(z.max())
    custom = np.column_stack([
        t.index.astype(str), t["ward_name"], t["zone"], t["wqs_2013"].map("{:.2f}".format),
        t["pred_oof"].map("{:.2f}".format), t.apply(interval_text, axis=1)])
    fig = go.Figure(go.Choropleth(
        geojson=geo.geojson, featureidkey=FEATURE_ID_KEY, locations=t.index.to_numpy(dtype=int),
        z=z.to_numpy(), zmin=zmin, zmax=zmax, colorscale=scale,
        marker_line_color="rgba(255,255,255,0.75)", marker_line_width=0.5,
        colorbar=dict(title=dict(text=label.split(":")[0].split(" (")[0], side="right"), thickness=12,
                      len=0.75),
        customdata=custom,
        hovertemplate=("<b>Ward %{customdata[0]} · %{customdata[1]}</b><br>Zone: %{customdata[2]}<br>"
                       f"{label}: %{{z:.2f}}<br>{official_label(data)}: %{{customdata[3]}}<br>"
                       f"{oof_label(data)}: %{{customdata[4]}} (80% interval %{{customdata[5]}})<extra></extra>"),
        name=label))
    if show_zones:
        lons, lats = [], []
        for zlon, zlat in geo.zone_lines.values():
            lons += zlon
            lats += zlat
        fig.add_trace(go.Scattergeo(lon=lons, lat=lats, mode="lines", line=dict(color=ZONE_LINE, width=1.6),
                                    hoverinfo="skip", name="Zone boundaries", showlegend=False))
    if selected is not None:
        lon, lat = geo.ward_lines[selected]
        fig.add_trace(go.Scattergeo(lon=lon, lat=lat, mode="lines", line=dict(color=HIGHLIGHT, width=3),
                                    hoverinfo="skip", name="Selected ward", showlegend=False))
    orient_geos(fig)
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=0, b=0), dragmode="pan")
    return fig


def orient_geos(fig: go.Figure) -> None:
    """Offline basemap: the wards on a plain land background, no country borders, no coastlines, no tiles."""
    fig.update_geos(fitbounds="locations", visible=True, projection_type="mercator", showland=True,
                    landcolor=LAND_COLOR, showcountries=False, showcoastlines=False, showlakes=False,
                    showrivers=False, showframe=False, bgcolor="rgba(0,0,0,0)")


def front_weakest(data: Data, front: str) -> dict[int, list[tuple[str, str]]]:
    """
    For each ward, its two indicators in ``front`` with the least favourable city-wide position.

    The position is the ward's tie-aware rank across the 198 wards, read in the reviewed direction of the
    feature dictionary: rank 1 is the least favourable value (the lowest for +1, the highest for -1).
    Ties keep the dictionary order, so the choice is the same on every run.
    """
    feats = [f for f in FRONT_FEATURES[front] if f in data.X.columns]
    if not feats:
        return {}                      # an uploaded year has front scores only, not the indicators
    worse = pd.DataFrame(index=data.X.index)
    for f in feats:
        up = int(data.dictionary.at[f, "direction"]) > 0
        worse[f] = data.X[f].astype(float).rank(method="min", ascending=up)
    out: dict[int, list[tuple[str, str]]] = {}
    for ward in data.X.index:
        order = sorted(feats, key=lambda f: (float(worse.at[ward, f]), feats.index(f)))[:2]
        out[int(ward)] = [(f, fmt_value(data, f, float(data.X.at[ward, f]))) for f in order]
    return out


def fmt_value(data: Data, feature: str, value: float) -> str:
    """A feature value in its raw unit, with the unit (never a column name in the text)."""
    text = fmt_display(feature, to_display(feature, value), data.dictionary)
    unit = display_unit(feature, data.dictionary)
    return text if unit.startswith("indicator") else f"{text} {unit}"


def front_map_figure(data: Data, geo: Geometry, front: str, selected: int | None,
                     show_zones: bool = True) -> go.Figure:
    """Choropleth of one 2013 component on the 198-ward layer, on a fixed 0-10 scale of its own."""
    column = FRONT_COLUMNS[front]
    t = data.wards
    z = t[column].astype(float)
    weak = front_weakest(data, front)
    head = [t.index.astype(str), t["ward_name"], t["zone"], t["wqs_2013"].map("{:.2f}".format),
            t["pred_oof"].map("{:.2f}".format)]
    if weak:
        custom = np.column_stack(head + [
            [display_label(weak[int(w)][0][0], data.dictionary) for w in t.index],
            [weak[int(w)][0][1] for w in t.index],
            [display_label(weak[int(w)][1][0], data.dictionary) for w in t.index],
            [weak[int(w)][1][1] for w in t.index]])
        hover = ("<b>Ward %{customdata[0]} · %{customdata[1]}</b><br>Zone: %{customdata[2]}<br>"
                 f"{front}, {data.year}: %{{z:.2f}}<br>{official_label(data)}: %{{customdata[3]}}<br>"
                 f"{oof_label(data)}: %{{customdata[4]}}<br>"
                 "Two indicators with the least favourable position in the city:<br>"
                 "%{customdata[5]}: %{customdata[6]}<br>%{customdata[7]}: %{customdata[8]}"
                 "<extra></extra>")
    else:
        custom = np.column_stack(head[:4])
        hover = ("<b>Ward %{customdata[0]} · %{customdata[1]}</b><br>Zone: %{customdata[2]}<br>"
                 f"{front}, {data.year}: %{{z:.2f}}<br>{official_label(data)}: "
                 "%{customdata[3]}<extra></extra>")
    fig = go.Figure(go.Choropleth(
        geojson=geo.geojson, featureidkey=FEATURE_ID_KEY, locations=t.index.to_numpy(dtype=int),
        z=z.to_numpy(), zmin=0.0, zmax=10.0, colorscale=SEQUENTIAL,
        marker_line_color="rgba(255,255,255,0.75)", marker_line_width=0.5,
        colorbar=dict(title=dict(text=f"{front}, {data.year}", side="right"), thickness=12, len=0.75),
        customdata=custom, hovertemplate=hover,
        name=f"{front}, {data.year}"))
    if show_zones:
        lons, lats = [], []
        for zlon, zlat in geo.zone_lines.values():
            lons += zlon
            lats += zlat
        fig.add_trace(go.Scattergeo(lon=lons, lat=lats, mode="lines", line=dict(color=ZONE_LINE, width=1.2),
                                    hoverinfo="skip", name="Zone boundaries", showlegend=False))
    if selected is not None:
        lon, lat = geo.ward_lines[selected]
        fig.add_trace(go.Scattergeo(lon=lon, lat=lat, mode="lines", line=dict(color=HIGHLIGHT, width=3),
                                    hoverinfo="skip", name="Selected ward", showlegend=False))
    orient_geos(fig)
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0), dragmode="pan")
    return fig


def domain_figure(rows: pd.DataFrame) -> go.Figure:
    """Signed domain contributions (mean over CV repeats, SD as error bar), threshold at -TAU."""
    labels = [f"{d}: {v:+.2f}" + (" (material deficit)" if m else "")
              for d, v, m in zip(rows["domain"], rows["contrib_mean"], rows["material"])]
    colours = [NEUTRAL if k != "service" else (NEGATIVE if v < 0 else POSITIVE)
               for k, v in zip(rows["kind"], rows["contrib_mean"])]
    fig = go.Figure(go.Bar(
        x=rows["contrib_mean"], y=labels, orientation="h", marker_color=colours,
        error_x=dict(type="data", array=rows["contrib_sd"], color=NEUTRAL, thickness=1.2, width=4),
        customdata=np.column_stack([rows["contrib_sd"], rows["share_repeats_le_minus_tau"] * 100]),
        hovertemplate=("%{y}<br>Contribution: %{x:+.3f} WQS points (SD %{customdata[0]:.3f})<br>"
                       "Repeats at or below the threshold: %{customdata[1]:.0f}%<extra></extra>")))
    fig.add_vline(x=-C.TAU, line_dash="dash", line_color=NEGATIVE, line_width=1,
                  annotation_text=f"materiality threshold ({-C.TAU:.2f})", annotation_position="top")
    fig.add_vline(x=0, line_color=NEUTRAL, line_width=1)
    span = float(np.max(np.abs(rows["contrib_mean"]) + rows["contrib_sd"]))
    fig.update_layout(height=60 + 48 * len(rows), margin=dict(l=0, r=40, t=30, b=0), showlegend=False,
                      xaxis=dict(title="Contribution to the out-of-fold prediction (WQS points)",
                                 range=[-max(span, C.TAU) * 1.35, max(span, C.TAU) * 1.35], zeroline=False),
                      yaxis=dict(autorange="reversed"))
    return fig


def ranking_figure(t: pd.DataFrame) -> go.Figure:
    """Official scores in rank order with the out-of-fold prediction and its 80% interval (not ranked)."""
    t = t.sort_values(["rank_2013", "ward_no"])
    x = np.arange(1, len(t) + 1)
    names = (t["ward_no"].astype(str) + " · " + t["ward_name"]).to_numpy()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=t["pred_oof"], mode="markers", name="Out-of-fold prediction with 80% interval",
        marker=dict(color=NEUTRAL, size=5),
        error_y=dict(type="data", symmetric=False, array=t["pi80_hi"] - t["pred_oof"],
                     arrayminus=t["pred_oof"] - t["pi80_lo"], color="rgba(137,135,129,0.45)", thickness=1,
                     width=0),
        customdata=np.column_stack([names, t.apply(interval_text, axis=1)]),
        hovertemplate="%{customdata[0]}<br>Prediction %{y:.2f} (80% interval %{customdata[1]})"
                      "<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=x, y=t["wqs_2013"], mode="markers", name=OFFICIAL_LABEL,
        marker=dict(color=POSITIVE, size=8, line=dict(color="white", width=1)),
        customdata=np.column_stack([names, t["rank_2013"].astype(int).astype(str)]),
        hovertemplate="%{customdata[0]}<br>Official WQS 2013 %{y:.2f}, rank %{customdata[1]}<extra></extra>"))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      xaxis=dict(title="Wards in order of the official rank (1 = highest score)"),
                      yaxis=dict(title="WQS (0-10)"))
    return fig


def components_figure(data: Data, wards: list[int]) -> go.Figure:
    fig = go.Figure()
    labels = list(COMPONENT_LABELS.values())
    for colour, w in zip(CATEGORICAL, wards):
        values = data.wards.loc[w, list(COMPONENT_LABELS)].astype(float).to_numpy()
        fig.add_trace(go.Bar(x=labels, y=values, name=ward_title(data, w), marker_color=colour,
                             text=[f"{v:.2f}" for v in values], textposition="outside",
                             hovertemplate="%{x}: %{y:.2f}<extra>" + ward_title(data, w) + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, height=380,
                      margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(title="Component score (0-10)"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


# --------------------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------
# A new year for the same city: files are read in the session only and never written to disk
# --------------------------------------------------------------------------------------------------
MIN_UPLOAD_WARDS = 50        # path 2, and loading a scored year, need at least this many wards
SCORE_ALIASES = ("score", "total", "wqs", "predicted_score")
YEAR_ALIASES = ("year", "survey_year", "round", "data_year")
WARD_ALIASES = ("ward_no", "ward_number", "wardno", "ward_id", "ward", "wards", "no")
NAME_ALIASES = ("ward_name", "wardname", "name", "name_of_ward", "ward_label")
BOUNDARY_ID_KEYS = ("WARD_NO", "ward_no", "WARD_NO_2022", "WARD_ID", "ward_id", "WARD", "ward", "id", "ID",
                    "Ward_No", "WardNo")
COMPOSITE_MIN_SHARE = 1e-4   # an overlap below this share of the new ward is a boundary sliver
OVERLAP_SUM_TOL = 0.01       # overlaps must add up to the whole new ward within 1% of its area
UPLOAD_LIMITS = (
    "Every path uses the saved 2013 ridge model and its 80% CV+ interval. The 2013 weights stay frozen: "
    "nothing is fitted on your file, and the 2013 official view is never overwritten.\n"
    "A new year's bands have not been checked against a real survey: between the real 2010 and 2013 "
    "rounds the same band held for 32% of wards and a ward stayed within one band 75% of the time.\n"
    "The model cannot separate wards inside the core; those wards keep the core caveat.\n"
    "A year loaded here lives in this browser session only and is gone after a reload.")


def _norm(name) -> str:
    """Column name for matching: lower case, any run of punctuation and spaces becomes one underscore."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _columns(df: pd.DataFrame) -> dict[str, str]:
    """Normalised name -> the column name as it appears in the file."""
    return {_norm(c): str(c) for c in df.columns}


def _alias_hit(columns: dict[str, str], aliases) -> str | None:
    for alias in aliases:
        if alias in columns:
            return columns[alias]
    return None


def _number(raw) -> float | None:
    text = str(raw).strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _read_upload(raw: bytes) -> pd.DataFrame:
    """A CSV from memory (the bytes of the uploader); nothing is written to disk."""
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    except Exception as err:                                   # any parser error is reported plainly
        raise ValueError(f"The file cannot be read as CSV: {err}") from err
    if df.empty or not len(df.columns):
        raise ValueError("The file has no rows or no columns.")
    return df


def _rename_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Give the identifier columns the names the prediction tool expects (ward name -> ward_name)."""
    rename = {}
    for c in df.columns:
        n = _norm(c)
        if n == "ward name":
            rename[c] = "ward_name"
        elif n == "ward no":
            rename[c] = "ward_no"
    return df.rename(columns=rename) if rename else df


def _prep_features(df: pd.DataFrame):
    """Validate the 105 feature columns with the prediction tool's own checks."""
    return P.prepare_input(_rename_headers(df), fmt=P.FORMAT_FEATURES)


def _ward_ids(prep, n: int) -> tuple[list[int], list[str]]:
    ids = prep.ids
    col = next((c for c in ids.columns if _norm(c) in WARD_ALIASES), None)
    if col is None:
        return list(range(1, n + 1)), []
    problems, out, seen = [], [], set()
    for pos, raw in enumerate(ids[col]):
        text = str(raw).strip()
        value = _number(text)
        if value is None or value != int(value):
            problems.append(f"Row {pos + 1}: ward id '{text}' is not a whole number.")
            continue
        ward = int(value)
        if ward in seen:
            problems.append(f"Ward {ward} appears more than once.")
            continue
        seen.add(ward)
        out.append(ward)
    return out, problems


def _ward_names(prep, n: int) -> list[str]:
    for c in prep.ids.columns:
        if _norm(c) in NAME_ALIASES:
            return [str(v).strip() for v in prep.ids[c]]
    return [""] * n


def _year_value(df: pd.DataFrame) -> str:
    col = _alias_hit(_columns(df), YEAR_ALIASES)
    if col is None:
        return ""
    values = [str(v).strip() for v in df[col] if str(v).strip()]
    return values[0] if values else ""


@dataclass
class Upload:
    """One uploaded file, read into memory. ``kind`` says which path it belongs to."""
    kind: str                     # "features" (path 1) or "year" (path 2)
    raw: pd.DataFrame             # the file as read, for the path 1 download
    X: pd.DataFrame               # validated features, index ward id
    names: pd.Series              # ward name per ward id ("" when the file gives none)
    year: str                     # the year in the file, or "" when the file gives none
    problems: list[str]           # each one stops the page
    warnings: list[str]
    scores: pd.Series | None = None       # path 2 score column
    pred: pd.DataFrame | None = None      # path 1 predictions
    fronts: pd.DataFrame | None = None    # front scores when the file carries them
    score_column: str = ""
    boundary: object | None = None        # uploaded Geometry for a crosswalk year
    zones: dict | None = None             # ward id -> (zone, outer_zone, constituency)
    approximate: bool = False

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def n_wards(self) -> int:
        return len(self.X)


def _fronts_from(df: pd.DataFrame, index) -> pd.DataFrame | None:
    """Front scores when the file carries all five; otherwise None."""
    columns = _columns(df)
    aliases = {
        "water_2013": ("water", "water_2013", "water_score"),
        "environment_2013": ("environment", "environment_2013", "environment_score", "env"),
        "sanitation_2013": ("sanitation", "sanitation_2013", "sanitation_score"),
        "mobility_2013": ("mobility", "mobility_2013", "mobility_score"),
        "amenities_2013": ("amenities", "amenities_2013", "amenities_score", "amenity"),
    }
    data = {}
    for key, names in aliases.items():
        col = _alias_hit(columns, names)
        if col is None:
            return None
        vals = [_number(v) for v in df[col]]
        if any(v is None or not (0.0 <= v <= 10.0) for v in vals):
            return None
        data[key] = vals
    return pd.DataFrame(data, index=index)


def parse_features_upload(raw: bytes, final: dict) -> Upload:
    """Path 1: read a file of the 105 features for one or more wards and score it with the 2013 model."""
    try:
        df = _read_upload(raw)
    except ValueError as err:
        return Upload("features", pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), "", [str(err)], [])
    try:
        prep = _prep_features(df)
    except P.InputError as err:
        return Upload("features", df, pd.DataFrame(), pd.Series(dtype=float), _year_value(df),
                      [f"The file cannot be used: {err}"], [])
    n = len(prep.X)
    wards, problems = _ward_ids(prep, n)
    if problems:
        return Upload("features", df, pd.DataFrame(), pd.Series(dtype=float), _year_value(df), problems, [])
    X = prep.X.copy()
    X.index = pd.Index(wards, name="ward_no")
    names = pd.Series(_ward_names(prep, n), index=X.index)
    pred = P.predict_features(X, final)
    warnings = []
    n_out = int(pred["extrapolation"].sum())
    if n_out:
        warnings.append(f"{n_out} of {n} wards have features outside the 2013 training range; their "
                        "predictions are extrapolations and less reliable.")
    return Upload("features", df, X, names, _year_value(df), [], warnings, pred=pred,
                  fronts=_fronts_from(df, X.index))


def parse_year_upload(raw: bytes, final: dict) -> Upload:
    """Path 2: read a file of the 105 features plus that year's score column."""
    try:
        df = _read_upload(raw)
    except ValueError as err:
        return Upload("year", pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), "", [str(err)], [])
    columns = _columns(df)
    score_col = _alias_hit(columns, SCORE_ALIASES)
    if score_col is None:
        return Upload("year", df, pd.DataFrame(), pd.Series(dtype=float), _year_value(df),
                      ["I found no score column. Name it score, total, wqs or predicted_score, or run "
                       "path 1 first to score the features."], [])
    try:
        prep = _prep_features(df)
    except P.InputError as err:
        return Upload("year", df, pd.DataFrame(), pd.Series(dtype=float), _year_value(df),
                      [f"The file cannot be used: {err}"], [])
    n = len(prep.X)
    wards, problems = _ward_ids(prep, n)
    if problems:
        return Upload("year", df, pd.DataFrame(), pd.Series(dtype=float), _year_value(df), problems, [])
    scores = []
    for pos, raw_score in enumerate(df[score_col]):
        value = _number(raw_score)
        if value is None:
            problems.append(f"Row {pos + 1}: '{raw_score}' in {score_col} is not a number.")
        elif not (0.0 <= value <= 10.0):
            problems.append(f"Row {pos + 1}: score {value:g} in {score_col} is outside 0 to 10.")
        else:
            scores.append(float(value))
    if problems:
        return Upload("year", df, pd.DataFrame(), pd.Series(dtype=float), _year_value(df), problems, [])
    if n < MIN_UPLOAD_WARDS:
        return Upload("year", df, pd.DataFrame(), pd.Series(dtype=float), _year_value(df),
                      [f"Path 2 needs {MIN_UPLOAD_WARDS} or more wards; this file has {n}."], [])
    X = prep.X.copy()
    X.index = pd.Index(wards, name="ward_no")
    names = pd.Series(_ward_names(prep, n), index=X.index)
    return Upload("year", df, X, names, _year_value(df), [], [],
                  scores=pd.Series(scores, index=X.index), fronts=_fronts_from(df, X.index),
                  score_column=score_col)


def scored_csv(upload: Upload) -> str:
    """The path 1 download: the input file unchanged plus predicted_score, pi_lo and pi_hi."""
    out = upload.raw.copy()
    pred = upload.pred
    out["predicted_score"] = pred["pred_wqs"].to_numpy().round(4)
    out["pi_lo"] = pred["pi_lo"].to_numpy().round(4)
    out["pi_hi"] = pred["pi_hi"].to_numpy().round(4)
    return out.to_csv(index=False, lineterminator="\n")


def score_preview(upload: Upload) -> pd.DataFrame:
    """Path 1 preview: ward id, predicted score, interval and outside-range flag."""
    pred = upload.pred
    return pd.DataFrame({
        "Ward": upload.X.index.to_numpy(),
        "Name": upload.names.to_numpy(),
        "Predicted score (2013 model)": pred["pred_wqs"].to_numpy(),
        "80% interval low": pred["pi_lo"].to_numpy(),
        "80% interval high": pred["pi_hi"].to_numpy(),
        "Outside 2013 training range": ["yes (" + str(int(k)) + " features)" if k else "no"
                                        for k in pred["n_features_outside_range"]],
    })


def _rank(scores: pd.Series) -> pd.Series:
    """Tie-aware rank, 1 = the highest score (equal scores share the best rank)."""
    return scores.rank(method="min", ascending=False).astype(int)


def frozen_diagnostics(final: dict, X: pd.DataFrame, dictionary: pd.DataFrame,
                       wards: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Domain contributions and material deficits of the frozen 2013 model on a year's features."""
    feats = list(final["features"])
    pipe = final["pipeline"]
    per_unit = pd.Series(np.ravel(pipe.named_steps["model"].coef_) / pipe.named_steps["scale"].scale_,
                         index=feats)
    reference = pd.Series(final["medians"])[feats]
    contrib = X[feats].subtract(reference, axis=1).multiply(per_unit, axis=1)
    year_medians = X[feats].median()
    diag_rows, deficit_rows = [], []
    for ward in wards.index:
        sums: dict[str, float] = {}
        for feature in feats:
            direction = int(dictionary.at[feature, "direction"])
            domain = str(dictionary.at[feature, "domain"])
            coef = float(per_unit[feature])
            if direction == 0:
                key, kind = CONTEXT_GROUP, "context"
            elif np.sign(coef) != direction:
                key, kind = NOT_INTERPRETED_GROUP, "not_interpreted"
            else:
                key, kind = domain, "service"
            sums.setdefault(key, 0.0)
            sums[key] += float(contrib.at[ward, feature])
        for key, total in sums.items():
            kind = ("service" if key not in (CONTEXT_GROUP, NOT_INTERPRETED_GROUP)
                    else "context" if key == CONTEXT_GROUP else "not_interpreted")
            diag_rows.append({"ward_no": ward, "domain": key, "kind": kind,
                              "n_features": sum(1 for f in feats if str(dictionary.at[f, "domain"]) == key),
                              "contrib_mean": total, "contrib_sd": 0.0, "n_repeats": 1,
                              "n_repeats_le_minus_tau": int(total <= -C.TAU),
                              "share_repeats_le_minus_tau": 1.0 if total <= -C.TAU else 0.0,
                              "material": bool(total <= -C.TAU and kind == "service")})
        material = [k for k, v in sums.items()
                    if v <= -C.TAU and k not in (CONTEXT_GROUP, NOT_INTERPRETED_GROUP)]
        material.sort(key=lambda k: sums[k])
        items = []
        for feature in feats:
            direction = int(dictionary.at[feature, "direction"])
            if direction == 0 or str(dictionary.at[feature, "domain"]) not in material:
                continue
            if np.sign(float(per_unit[feature])) != direction:
                continue
            value, mid = float(X.at[ward, feature]), float(year_medians[feature])
            less_favourable = value < mid if direction > 0 else value > mid
            amount = float(contrib.at[ward, feature])
            if less_favourable and amount <= -C.TAU_INDICATOR:
                items.append({"feature": feature, "domain": str(dictionary.at[feature, "domain"]),
                              "value": value, "city_median": mid, "contrib_mean": amount})
        items.sort(key=lambda it: it["contrib_mean"])
        deficit_rows.append({
            "ward_no": ward, "ward_name": str(wards.at[ward, "ward_name"]),
            "main_deficit_domain": material[0] if material else NO_DEFICIT,
            "main_deficit_contrib_mean": float(sums[material[0]]) if material else 0.0,
            "n_material": len(material), "material_domains": json.dumps(material),
            "n_indicators": len(items), "indicators": json.dumps(items),
            "summary": (f"{material[0]}: {sums[material[0]]:+.2f} WQS points under the model"
                        if material else "No material deficit")})
    return pd.DataFrame(diag_rows), pd.DataFrame(deficit_rows).set_index("ward_no")


def build_year_data(upload: Upload, base: Data, source: str, boundary=None, zones=None,
                    approximate: bool = False) -> Data:
    """A Data object for an uploaded year; the saved 2013 model and weights are used throughout."""
    final = load_final_model()
    X = upload.X.astype(float)
    if source == "predicted":
        pred = upload.pred if upload.pred is not None else P.predict_features(X, final)
        scores = pd.Series(pred["pred_wqs"].to_numpy(), index=X.index)
    else:
        scores = upload.scores.astype(float)
        pred = P.predict_features(X, final)
    wards_no = X.index
    w = pd.DataFrame(index=wards_no)
    w["ward_name"] = [str(upload.names.get(x, "")).strip() or f"Ward {x}" for x in wards_no]
    zone_rows = []
    for x in wards_no:
        if zones and x in zones:
            zone_rows.append(zones[x])
        elif x in base.wards.index:
            r = base.wards.loc[x]
            zone_rows.append((str(r["zone"]), int(r["outer_zone"]), str(r["constituency"])))
        else:
            zone_rows.append(("Unknown", 0, "Unknown"))
    w["zone"] = [z[0] for z in zone_rows]
    w["outer_zone"] = [z[1] for z in zone_rows]
    w["constituency"] = [z[2] for z in zone_rows]
    w["wqs_2013"] = scores.to_numpy(dtype=float)
    w["rank_2013"] = _rank(w["wqs_2013"]).to_numpy()
    w["rank_2013_databook"] = w["rank_2013"]
    if upload.fronts is not None:
        for key in FRONT_KEYS:
            w[key] = upload.fronts[key].to_numpy(dtype=float)
    w["pred_oof"] = pred["pred_wqs"].to_numpy(dtype=float)
    w["pi80_lo"] = pred["pi_lo"].to_numpy(dtype=float)
    w["pi80_hi"] = pred["pi_hi"].to_numpy(dtype=float)
    w["residual"] = w["wqs_2013"] - w["pred_oof"]
    diagnostics, deficits = frozen_diagnostics(final, X, base.dictionary, w)
    shown = pd.DataFrame({f: to_display(f, X[f].to_numpy()) for f in X.columns}, index=X.index)
    display_medians = shown.median()
    zone_display_medians = shown.groupby(w["zone"]).median()
    bands_official = band_positions(w["wqs_2013"])
    bands_model = band_positions(w["pred_oof"])
    year = upload.year or "uploaded year"
    label = (f"predicted by the 2013 model ({year})" if source == "predicted"
             else f"from the uploaded file ({year})")
    path = "scored" if source == "predicted" else "uploaded"
    return Data(w, X, base.dictionary.loc[list(X.columns)], diagnostics, deficits, dict(base.metrics),
                X.median(), display_medians, zone_display_medians, bands_official, bands_model,
                path=path, year=str(year), label=label, boundary=boundary)


def template_features_csv() -> str:
    """The feature template shipped with the prediction tool (105 columns, one example ward)."""
    return (ROOT / "templates" / "input_template_features.csv").read_text(encoding="utf-8")


@dataclass
class Crosswalk:
    """Overlap map from a new ward boundary to the 198 old wards."""
    table: pd.DataFrame
    overlaps: dict[int, list[tuple[int, float]]]
    geoms: dict[int, object]
    names: dict[int, str]
    zones: dict[int, tuple[str, int, str]]
    features: pd.DataFrame | None = None
    pred: pd.DataFrame | None = None


def crosswalk_from_layer(raw: bytes) -> Crosswalk:
    """
    Area-weighted crosswalk from a new boundary file to the 198 old wards.

    For each new ward the old wards it overlaps are listed with the share of the new ward's area each
    covers. A new ward overlapping two or more old wards is a composite match; a new ward overlapping
    none of them gets no match and is left out; overlaps that do not add up to about the whole new ward
    are flagged. Nothing is guessed.
    """
    try:
        layer = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"The boundary file is not readable GeoJSON: {err}") from err
    if not isinstance(layer, dict) or layer.get("type") not in ("FeatureCollection", None):
        raise ValueError("The boundary file is not a GeoJSON FeatureCollection.")
    feats = layer.get("features")
    if not isinstance(feats, list) or not feats:
        raise ValueError("The boundary file has no features.")
    props0 = feats[0].get("properties") or {}
    id_key = next((k for k in BOUNDARY_ID_KEYS if k in props0), None)
    if id_key is None:
        raise ValueError("The boundary file has no ward identifier property. Add one of: "
                         + ", ".join(BOUNDARY_ID_KEYS[:6]) + ".")
    with open(C.GEOJSON, encoding="utf-8") as fh:
        old_raw = json.load(fh)
    old = {int(f["properties"]["WARD_NO"]): shapely.make_valid(shape(f["geometry"]))
           for f in old_raw["features"]}
    old_names = {int(f["properties"]["WARD_NO"]): str(f["properties"]["WARD_NAME"])
                 for f in old_raw["features"]}
    rows, overlaps, geoms, names = [], {}, {}, {}
    seen: set[int] = set()
    for pos, feat in enumerate(feats):
        props = feat.get("properties") or {}
        raw_id = props.get(id_key)
        if raw_id is None or str(raw_id).strip() == "":
            raise ValueError(f"Feature {pos + 1} has no {id_key} value.")
        num = _number(raw_id)
        if num is None or num != int(num):
            raise ValueError(f"Feature {pos + 1}: ward identifier '{raw_id}' in {id_key} is not a whole number.")
        wid = int(num)
        if wid in seen:
            raise ValueError(f"Ward {wid} appears more than once in the boundary file.")
        seen.add(wid)
        geometry = feat.get("geometry")
        if not geometry:
            raise ValueError(f"Feature {pos + 1} (ward {wid}) has no geometry.")
        try:
            geom = shapely.make_valid(shape(geometry))
        except Exception as err:
            raise ValueError(f"Feature {pos + 1} (ward {wid}) has an unreadable geometry: {err}") from err
        if geom.is_empty or geom.area <= 0:
            raise ValueError(f"Feature {pos + 1} (ward {wid}) has an empty geometry.")
        name = str(props.get("WARD_NAME", props.get("ward_name", props.get("name", "")))).strip()
        geoms[wid] = geom
        names[wid] = name
        area = float(geom.area)
        hits = []
        for old_id, old_geom in old.items():
            if geom.intersects(old_geom):
                share = float(geom.intersection(old_geom).area) / area
                if share > 1e-6:
                    hits.append((old_id, share))
        hits.sort(key=lambda pair: -pair[1])
        overlaps[wid] = hits
        covered = sum(s for _, s in hits)
        second = hits[1] if len(hits) > 1 and hits[1][1] >= COMPOSITE_MIN_SHARE else None
        if not hits or covered < COMPOSITE_MIN_SHARE:
            status = "no match"
        elif second is not None:
            status = "composite match"
        else:
            status = "one old ward"
        best = None if status == "no match" else hits[0]
        flag = ""
        if status == "no match":
            flag = "no overlap with the 198 old wards"
        elif abs(covered - 1.0) > OVERLAP_SUM_TOL:
            flag = f"overlaps add up to {100 * covered:.1f}% of the new ward"
        rows.append({"New ward": wid, "Name in the file": name,
                     "Old ward": best[0] if best else None,
                     "Old ward name": old_names[best[0]] if best else "no match",
                     "Share of the new ward (%)": round(100 * best[1], 1) if best else None,
                     "Second old ward": second[0] if second else None,
                     "Share of the second (%)": round(100 * second[1], 1) if second else None,
                     "Overlap sum (%)": round(100 * covered, 1),
                     "Status": status, "Flag": flag})
    return Crosswalk(pd.DataFrame(rows), overlaps, geoms, names, {})


def crosswalk_features(cw: Crosswalk, base: Data) -> tuple[pd.DataFrame, dict]:
    """Area-weighted features of each matched new ward from the 198 old wards."""
    status = cw.table.set_index("New ward")["Status"]
    rows, zones = {}, {}
    for wid, hits in cw.overlaps.items():
        if str(status.at[wid]) == "no match" or not hits:
            continue
        total = sum(s for _, s in hits)
        weights = [(old_id, s / total) for old_id, s in hits]
        rows[wid] = sum(base.X.loc[old_id] * wgt for old_id, wgt in weights)
        top = max(hits, key=lambda pair: pair[1])[0]
        r = base.wards.loc[top]
        zones[wid] = (str(r["zone"]), int(r["outer_zone"]), str(r["constituency"]))
    X = pd.DataFrame.from_dict(rows, orient="index")
    X.index = pd.Index(list(rows), name="ward_no")
    return X[list(base.X.columns)], zones


def score_crosswalk(cw: Crosswalk, base: Data, final: dict) -> Crosswalk:
    """Area-weighted features and 2013-model scores for the matched new wards."""
    X, zones = crosswalk_features(cw, base)
    cw.zones = zones
    cw.features = X
    cw.pred = P.predict_features(X, final) if len(X) else None
    return cw


def crosswalk_scored_csv(cw: Crosswalk) -> str:
    """The path 1 download for the matched new wards: id, name, weighted features and the three columns."""
    out = pd.DataFrame({"ward_no": cw.features.index,
                        "ward_name": [cw.names.get(w, "") for w in cw.features.index]})
    out = pd.concat([out.reset_index(drop=True), cw.features.reset_index(drop=True)], axis=1)
    out["predicted_score"] = cw.pred["pred_wqs"].to_numpy().round(4)
    out["pi_lo"] = cw.pred["pi_lo"].to_numpy().round(4)
    out["pi_hi"] = cw.pred["pi_hi"].to_numpy().round(4)
    return out.to_csv(index=False, lineterminator="\n")


def geometry_from_layer(cw: Crosswalk, zones: dict) -> Geometry:
    """The uploaded boundary as a Geometry, joined on the ward identifier (properties.WARD_NO)."""
    feats, ward_lines, zone_shapes = [], {}, {}
    for wid, geom in cw.geoms.items():
        if wid not in zones:
            continue
        simple = geom.simplify(SIMPLIFY_DEG, preserve_topology=True)
        feats.append({"type": "Feature",
                      "properties": {"WARD_NO": wid, "WARD_NAME": cw.names.get(wid, "")},
                      "geometry": {"type": simple.geom_type,
                                   "coordinates": _round_coords(mapping(simple)["coordinates"])}})
        ward_lines[wid] = _outline(geom)
        zone_shapes.setdefault(zones[wid][0], []).append(geom)
    zone_lines = {z: _outline(shapely.union_all(gs)) for z, gs in sorted(zone_shapes.items())}
    return Geometry({"type": "FeatureCollection", "features": feats}, dict(cw.names), ward_lines, zone_lines)


def uploaded_years() -> dict:
    """The uploaded years kept in this browser session (name -> Data)."""
    return st.session_state.setdefault("uploaded_years", {})


def add_uploaded_year(data: Data) -> str:
    """Keep an uploaded year in the session and switch the app to it."""
    store = uploaded_years()
    base_name = data.year if data.year and data.year != "uploaded year" else ""
    if not base_name:
        k = 1
        while f"uploaded year {k}" in store:
            k += 1
        base_name = f"uploaded year {k}"
    name, n = base_name, 2
    while name in store:
        name = f"{base_name} ({n})"
        n += 1
    from dataclasses import replace
    store[name] = replace(data, year=name)
    # The Year selector already exists in this run, so request the switch for the next run.
    st.session_state["pending_year_view"] = name
    return name


def page_new_year(data: Data, ward: int) -> None:
    """Score a year's wards, run the app on a year, or match changed wards to the 198 old wards."""
    st.header("New year, same city")
    st.markdown(
        "**Three paths for one year of data.** Every path uses the saved 2013 ridge model (alpha "
        "731.824222) and its 80% CV+ interval. The 2013 weights stay frozen: nothing is fitted on your "
        "file and the 2013 official view is never overwritten. A year you load lives in this session "
        "only and appears in the **Year** box in the sidebar beside **2013 official**.")
    st.download_button("Download the feature template CSV (105 columns, one example ward)",
                       template_features_csv(), file_name="input_template_features.csv",
                       mime="text/csv", key="ny_template")
    with st.expander("What this page cannot do, in plain words"):
        st.markdown(UPLOAD_LIMITS)
    final = load_final_model()
    base = load_data()

    st.subheader("Path 1: score a year's wards (features in, score out)")
    st.caption("Upload a CSV with one or more wards and the 105 feature columns named as in the template "
               "(templates/input_template_features.csv). ward_no, ward name or ward_name, and year are "
               "optional. No score column is needed. Column names are matched ignoring case and extra "
               "spaces. Rows outside the 2013 training range are allowed and flagged.")
    f1 = st.file_uploader("CSV of ward features for one year", type=["csv"], key="ny_features_file")
    if f1 is not None:
        up1 = parse_features_upload(f1.getvalue(), final)
        for m in up1.problems:
            st.error(m)
        for m in up1.warnings:
            st.warning(m)
        if up1.ok:
            st.caption(f"{up1.n_wards} wards; year {up1.year or 'not given'}. Scores are predicted by the "
                       "saved 2013 model, with its 80% CV+ interval.")
            st.dataframe(score_preview(up1), hide_index=True, key="ny_features_preview",
                         column_config={c: st.column_config.NumberColumn(format="%.2f")
                                        for c in ("Predicted score (2013 model)", "80% interval low",
                                                  "80% interval high")})
            st.download_button("Download the scored CSV (input plus predicted_score, pi_lo, pi_hi)",
                               scored_csv(up1), file_name="ward_scores_predicted.csv", mime="text/csv",
                               key="ny_scored_download")
            if up1.n_wards >= MIN_UPLOAD_WARDS:
                if st.button("Load this year into the app", key="ny_use_scored"):
                    add_uploaded_year(build_year_data(up1, base, "predicted"))
                    st.session_state["map_variable"] = list(MAP_VARIABLES)[0]
                    st.rerun()
            else:
                st.caption(f"Path 2 needs {MIN_UPLOAD_WARDS} or more wards to load a year into the app; "
                           f"this file has {up1.n_wards}.")

    st.subheader("Path 2: run the app on a year (score column in, full interface)")
    st.caption("Upload a CSV with the 105 feature columns and a score column named score, total, wqs or "
               "predicted_score (case and spaces ignored). ward_no, ward name or ward_name, and year are "
               "optional. The uploaded score column is that year's score. The saved 2013 weights are used "
               "for every model-based page (contributions, what-if, simulate rank, diagnostics). If the "
               "file has no score column, run path 1 first. Path 2 needs 50 or more wards.")
    f2 = st.file_uploader("CSV of ward features and that year's score", type=["csv"], key="ny_year_file")
    if f2 is not None:
        up2 = parse_year_upload(f2.getvalue(), final)
        for m in up2.problems:
            st.error(m)
        if up2.ok:
            source = ("predicted by the 2013 model" if _norm(up2.score_column) == "predicted_score"
                      else "from the uploaded file")
            st.caption(f"{up2.n_wards} wards; year {up2.year or 'not given'}; score column "
                       f"'{up2.score_column}' ({source}).")
            prev = pd.DataFrame({"Ward": up2.X.index, "Name": up2.names.to_numpy(),
                                 "Score": up2.scores.to_numpy()})
            st.dataframe(prev.head(10), hide_index=True, key="ny_year_preview")
            if st.button("Open the pages for this year", key="ny_use_year"):
                src = "predicted" if _norm(up2.score_column) == "predicted_score" else "uploaded"
                add_uploaded_year(build_year_data(up2, base, src))
                st.session_state["map_variable"] = list(MAP_VARIABLES)[0]
                st.rerun()

    st.subheader("Path 3: changed wards (crosswalk)")
    st.caption("Upload a GeoJSON of the new ward boundary (for example the 243 wards of 2022). The page "
               "intersects the polygons with the 198 old wards and builds area-weighted fractions. A new "
               "ward overlapping two or more old wards is flagged as a composite match. A new ward "
               "overlapping none of the old wards gets no match, is listed, and is left out. A ward whose "
               "overlaps do not add up to about 100% is flagged. The 2022 boundary layer is not in this "
               "repository; upload it here.")
    f3 = st.file_uploader("New ward boundary (GeoJSON)", type=["geojson", "json"], key="ny_layer")
    if f3 is not None:
        try:
            cw = crosswalk_from_layer(f3.getvalue())
        except ValueError as err:
            st.error(str(err))
        else:
            status = cw.table["Status"]
            n_one = int((status == "one old ward").sum())
            n_comp = int((status == "composite match").sum())
            n_none = int((status == "no match").sum())
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("New wards in the file", len(cw.table), border=True)
            c2.metric("Matched to one old ward", n_one, border=True)
            c3.metric("Composite match", n_comp, border=True)
            c4.metric("No match", n_none, border=True)
            st.dataframe(cw.table, hide_index=True, key="ny_crosswalk",
                         column_config={c: st.column_config.NumberColumn(format="%.1f")
                                        for c in ("Share of the new ward (%)", "Share of the second (%)",
                                                  "Overlap sum (%)")})
            if n_none:
                st.warning("No match for new wards "
                           + ", ".join(str(v) for v in cw.table.loc[status == "no match", "New ward"])
                           + ": their boundary does not overlap any of the 198 old wards. They are left out.")
            flagged = cw.table[cw.table["Flag"] != ""]
            if len(flagged):
                st.warning(f"{len(flagged)} new wards are flagged: "
                           + "; ".join(f"ward {int(r['New ward'])}: {r['Flag']}"
                                       for _, r in flagged.head(5).iterrows())
                           + (" ..." if len(flagged) > 5 else ""))
            st.download_button("Download the crosswalk as CSV", cw.table.to_csv(index=False),
                               file_name="ward_crosswalk.csv", mime="text/csv", key="ny_crosswalk_csv")
            cw = score_crosswalk(cw, base, final)
            if cw.pred is not None and len(cw.features):
                st.markdown(f"**Area-weighted features and scores for {len(cw.features)} matched new wards.** "
                            "Each new ward's features are the overlap-weighted average of the old wards it "
                            "overlaps; its score is predicted by the saved 2013 model. This is approximate: "
                            "area-weighted from old wards.")
                prev = pd.DataFrame({
                    "Ward": cw.features.index.to_numpy(),
                    "Name": [cw.names.get(w, "") for w in cw.features.index],
                    "Predicted score (2013 model)": cw.pred["pred_wqs"].to_numpy(),
                    "80% interval low": cw.pred["pi_lo"].to_numpy(),
                    "80% interval high": cw.pred["pi_hi"].to_numpy(),
                    "Outside 2013 training range": ["yes (" + str(int(k)) + " features)" if k else "no"
                                                    for k in cw.pred["n_features_outside_range"]],
                })
                st.dataframe(prev.head(10), hide_index=True, key="ny_crosswalk_scored",
                             column_config={c: st.column_config.NumberColumn(format="%.2f")
                                            for c in ("Predicted score (2013 model)", "80% interval low",
                                                      "80% interval high")})
                st.download_button("Download the scored new wards (area-weighted features plus predicted_score, "
                                   "pi_lo, pi_hi)", crosswalk_scored_csv(cw),
                                   file_name="ward_scores_crosswalk.csv", mime="text/csv",
                                   key="ny_crosswalk_scored_csv")
                if len(cw.features) >= MIN_UPLOAD_WARDS:
                    if st.button("Load these wards as a year", key="ny_use_crosswalk"):
                        geo = geometry_from_layer(cw, cw.zones)
                        up = Upload("features", pd.DataFrame(), cw.features,
                                    pd.Series([cw.names.get(w, "") for w in cw.features.index],
                                              index=cw.features.index), "", [], [], pred=cw.pred)
                        add_uploaded_year(build_year_data(up, base, "predicted", boundary=geo,
                                                          zones=cw.zones, approximate=True))
                        st.session_state["map_variable"] = list(MAP_VARIABLES)[0]
                        st.rerun()
                else:
                    st.caption(f"Path 2 needs {MIN_UPLOAD_WARDS} or more wards to load a year into the app; "
                               f"this crosswalk has {len(cw.features)} matched wards.")


def page_map(data: Data, ward: int) -> None:
    st.header(MAP_TITLE)
    try:
        geo = geometry_for(data)
    except ArtefactError as err:
        st.error(f"The map cannot be drawn: {err}")
        return
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    present = set(data.wards.columns)
    variables = [k for k, v in MAP_VARIABLES.items()
                 if v[0] in present and (has_model(data) or v[0] in ("wqs_2013", *FRONT_KEYS))]
    variable = c1.selectbox("Colour wards by", variables, key="map_variable",
                            format_func=lambda v: map_label(data, v))
    show_zones = c2.toggle("Zone boundaries", value=True, key="map_zones")
    left, right = st.columns([0.7, 0.3], gap="large")
    with left:
        st.plotly_chart(map_figure(data, geo, variable, ward, show_zones), key="map_chart",
                        config={"scrollZoom": True, "displaylogo": False})
        st.caption("Orange outline: the ward selected in the sidebar. Dark lines: the eight BBMP zones. "
                   "Scroll to zoom, drag to pan, hover for values. " + MAP_ATTRIBUTION)
    column, kind = MAP_VARIABLES[variable]
    row = data.wards.loc[ward]
    with right:
        st.subheader(ward_title(data, ward))
        st.caption(f"{row['zone']} zone · {row['constituency']} constituency")
        st.metric(official_label(data), f"{row['wqs_2013']:.2f}", border=True,
                  help=("Janaagraha Ward Quality Score Databook 2013, scale 0-10." if data.path == "shipped"
                        else f"The score for {data.year}, {source_phrase(data)}, on the 0-10 scale."))
        if column != "wqs_2013":
            st.metric(map_label(data, variable),
                      f"{row[column]:+.2f}" if kind == "residual" else f"{row[column]:.2f}", border=True)
        st.caption(f"{rank_label(data)}: {rank_text(data, ward)} (tie-aware). {oof_label(data)}: "
                   f"{row['pred_oof']:.2f} ({INTERVAL_LABEL} {interval_text(row)}).")
        if row["outer_zone"] == 0:
            st.caption(core_caveat(data))
    if kind == "residual":
        st.info(f"Residual = {official_label(data)} minus the {oof_label(data)}. Positive (blue): the "
                "score is higher than the census and municipal data predict; negative (red): lower. It "
                "collects everything the model does not capture, including survey noise. It is not a rating "
                "of the ward.")
    elif column == "pred_oof":
        wg = data.metrics["within_group"]["core"]
        how = ("the mean prediction of models that never saw this ward (repeated "
               f"5-fold cross-validation, {n_repeats(data)} repeats)" if data.path == "shipped"
               else "the saved 2013 model applied to this year's features")
        st.info(f"{oof_label(data)}: {how}. It shares the colour scale of the score. Typical error of the "
                f"2013 model: RMSE {data.metrics['random_cv']['rmse']:.2f} WQS points. Most of the "
                "pattern is the step between the core and the outer zones: among the "
                f"{wg['n']} core wards the predictions do not separate better from worse wards "
                f"(Spearman {wg['spearman']:.2f}).")
    st.subheader("Zones at a glance")
    zt = data.wards.groupby("zone").agg(
        wards=("ward_name", "size"), core_or_outer=("outer_zone", "first"),
        median_official=("wqs_2013", "median")).reset_index()
    total_label = "Median official WQS 2013" if data.path == "shipped" \
        else f"Median {official_label(data)}"
    config = {total_label: st.column_config.NumberColumn(format="%.2f")}
    names = {"zone": "Zone", "wards": "Wards", "core_or_outer": "Core or outer",
             "median_official": total_label}
    if has_model(data):
        zt["median_prediction"] = data.wards.groupby("zone")["pred_oof"].median().to_numpy()
        pred_col = "Median out-of-fold prediction" if data.path == "shipped" \
            else f"Median {oof_label(data)}"
        names["median_prediction"] = pred_col
        config[pred_col] = st.column_config.NumberColumn(format="%.2f")
    zt["core_or_outer"] = zt["core_or_outer"].map({0: "core", 1: "outer"})
    st.dataframe(zt.rename(columns=names), hide_index=True, key="zone_table", column_config=config)


def page_maps(data: Data, ward: int) -> None:
    """One map per front of the official 2013 score, one above the other, each on its own colour scale."""
    st.header("Maps")
    try:
        geo = geometry_for(data)
    except ArtefactError as err:
        st.error(f"The maps cannot be drawn: {err}")
        return
    fronts = [label for label in FRONT_LABELS if FRONT_COLUMNS[label] in data.wards.columns]
    if not fronts:
        st.info(f"This year ({data.year}) has no front scores, so there is no front to map. Upload a file "
                "with the five front columns to see the front maps.")
        return
    st.caption(f"One map per front of {data.year}, {source_phrase(data)}, coloured from 0 to 10 on that "
               "front's own scale. Hover over a ward for its values in that front. Orange outline: the ward "
               "selected in the sidebar. Dark lines: the eight BBMP zones. " + MAP_ATTRIBUTION)
    for front in fronts:
        st.subheader(f"{front}, 2013" if data.path == "shipped" else f"{front}, {data.year} (as uploaded)")
        st.caption(FRONT_NOTES[front])
        st.plotly_chart(front_map_figure(data, geo, front, ward), key=f"front_map_{FRONT_COLUMNS[front]}",
                        config={"scrollZoom": True, "displaylogo": False})
    st.caption("The fronts group the inputs that measure each service; they are not the Databook's own "
               "indicator list. The two indicators in the hover text are the ward's least favourable positions "
               "in the city on that front, by the reviewed direction of the feature dictionary. Associations, "
               "not causes.")


def page_profile(data: Data, ward: int) -> None:
    row = data.wards.loc[ward]
    st.header(ward_title(data, ward))
    st.caption(f"{row['zone']} zone ({'outer' if row['outer_zone'] == 1 else 'core'}) · "
               f"{row['constituency']} assembly constituency")
    c1, c2, c3 = st.columns(3)
    c1.metric(official_label(data), f"{row['wqs_2013']:.2f}", border=True,
              help=("Janaagraha Ward Quality Score Databook 2013 (survey 2012-13), scale 0-10, higher is better."
                    if data.path == "shipped" else
                    f"The score for {data.year}, {source_phrase(data)}, on the 0-10 scale."))
    ties = tie_count(data, ward)
    c2.metric(rank_label(data), rank_text(data, ward), border=True,
              help=(RANK_HELP if data.path == "shipped" else
                    f"Tie-aware rank of the {data.year} score among the {len(data.wards)} wards of this year."))
    c3.metric(oof_label(data), f"{row['pred_oof']:.2f}", border=True,
              help=("Mean prediction of the final model specification fitted without this ward "
                    "(repeated 5-fold cross-validation)." if data.path == "shipped" else
                    "The saved 2013 model applied to this year's features, with its 80% CV+ interval."))
    if data.path == "shipped":
        c2.caption((f"Shared with {ties} other ward{'s' if ties != 1 else ''} with the same score. " if ties
                    else "No other ward has the same score. ")
                   + f"Databook rank: {databook_rank_text(data, ward)}.")
        c3.caption(f"{INTERVAL_LABEL} {interval_text(row)} (nested CV+, bounds averaged over the "
                   f"{n_repeats(data)} repeats). Official minus prediction: {row['residual']:+.2f}. "
                   + coverage_caveat(data))
    else:
        c2.caption(f"Tie-aware rank among the {len(data.wards)} wards of {data.year}.")
        c3.caption(f"{INTERVAL_LABEL} {interval_text(row)} (saved 2013 CV+ interval). "
                   f"{official_label(data)} minus {oof_label(data)}: {row['residual']:+.2f}.")
        st.info(f"This year: {data.year}; scores {data.label}. The 2013 weights are used unchanged.")
    if row["outer_zone"] == 0:
        st.caption(core_caveat(data))

    have_fronts = all(c in data.wards.columns for c in COMPONENT_LABELS)
    st.subheader("Official component scores, 2013" if data.path == "shipped"
                 else f"Front scores, {data.year} (as uploaded)")
    zone = row["zone"]
    if have_fronts:
        comp = pd.DataFrame({
            "Component": list(COMPONENT_LABELS.values()),
            "Ward": [row[c] for c in COMPONENT_LABELS],
            f"{zone} zone median": [data.wards.loc[data.wards["zone"] == zone, c].median()
                                    for c in COMPONENT_LABELS],
            "City median": [data.wards[c].median() for c in COMPONENT_LABELS],
        })
        st.dataframe(comp, hide_index=True, key="component_table",
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in comp.columns[1:]})
        st.caption("Source: Janaagraha Ward Quality Score Databook 2013. The model never uses the "
                   "components." if data.path == "shipped" else
                   f"Front scores as uploaded for {data.year}, in 0-10. The score on the card above is "
                   f"{source_phrase(data)}.")
    if data.X.empty:
        return
    st.subheader("Key indicators (raw units)")
    st.dataframe(indicator_table(data, ward, list(KEY_INDICATORS)), hide_index=True, key="key_indicators",
                 column_order=["Indicator", "Unit", "Ward", f"{zone} zone median", "City median",
                               "Compared with the city median", "Reading"])
    st.caption("Census 2011 shares are % of households; infrastructure rates come from BBMP inventories "
               "(undated, after 2013) and waste rates from January 2019, per resident of 2011. 'More/less "
               "favourable' follows the reviewed direction of the feature dictionary; context variables are "
               "not judged.")
    with st.expander(f"All {data.X.shape[1]} model inputs"):
        st.dataframe(indicator_table(data, ward, list(data.X.columns)), hide_index=True, key="all_indicators",
                     column_order=["Domain", "Indicator", "Unit", "Ward", f"{zone} zone median", "City median",
                                   "Compared with the city median", "Reading"])


def group_inputs(data: Data) -> dict[str, str]:
    """For each diagnostics group, the inputs whose contributions it can add up (display labels)."""
    d = data.dictionary
    out = {}
    for g in dict.fromkeys(data.diagnostics["domain"]):
        if g == CONTEXT_GROUP:
            ctx = d.index[d["direction"].astype(int) == 0]
            out[g] = (f"all {len(ctx)} context inputs (direction 0), from: "
                      + ", ".join(dict.fromkeys(d.loc[ctx, "domain"])))
        elif g == NOT_INTERPRETED_GROUP:
            out[g] = "any service input in a repeat where its fold-model coefficient runs against the reviewed " \
                     "direction"
        else:
            members = [f for f in d.index if d.at[f, "domain"] == g and int(d.at[f, "direction"]) != 0]
            out[g] = ", ".join(display_label(f, d) for f in members)
    return out


def open_simulator(domain: str, features: list[str]) -> None:
    """Button callback: open the Simulate rank page with this domain's inputs already selected."""
    st.session_state["sim_from"] = domain
    st.session_state["sim_features"] = list(features)
    st.session_state["page"] = "Simulate rank"


def page_diagnostics(data: Data, ward: int) -> None:
    st.header(f"Diagnostics: {ward_title(data, ward)}")
    st.info(DIAGNOSTIC_CAVEAT)
    if data.path != "shipped":
        st.caption(f"Computed with the frozen 2013 model weights on the {data.year} features (scores "
                   f"{data.label}). The weights are fixed, so there are no cross-validation repeats.")
    if data.wards.at[ward, "outer_zone"] == 0:
        st.caption(core_caveat(data))
    rows = data.diagnostics[data.diagnostics["ward_no"] == ward].copy()
    rows["order"] = (rows["kind"] != "service").astype(int)
    rows = rows.sort_values(["order"], kind="stable")
    d = data.deficits.loc[ward]
    main = str(d["main_deficit_domain"])
    n_flagged = int((data.deficits["main_deficit_domain"] != NO_DEFICIT).sum())
    reps = n_repeats(data)
    k_min = math.ceil(C.STABILITY * reps - 1e-9)
    if main == NO_DEFICIT:
        st.markdown("#### No material deficit identified")
        if data.path == "shipped":
            st.caption("No service domain lowers this ward's out-of-fold prediction by at least "
                       f"{C.TAU:.2f} WQS points in at least {k_min} of the {reps} cross-validation repeats.")
        else:
            st.caption(f"No service domain lowers this ward's 2013-model prediction by at least "
                       f"{C.TAU:.2f} WQS points.")
    else:
        material = json.loads(d["material_domains"])
        st.markdown(f"#### Material deficit{'s' if len(material) > 1 else ''}: {', '.join(material)}")
        if data.path == "shipped":
            st.caption(f"Largest: {main} ({float(d['main_deficit_contrib_mean']):+.2f} WQS points in the "
                       f"out-of-fold prediction). Rule: a service domain whose contributions add up to at most "
                       f"{-C.TAU:.2f} WQS points in at least {k_min} of the {reps} cross-validation repeats.")
        else:
            st.caption(f"Largest: {main} ({float(d['main_deficit_contrib_mean']):+.2f} WQS points in the "
                       f"2013-model prediction). Rule: a service domain whose frozen 2013-model contributions "
                       f"add up to at most {-C.TAU:.2f} WQS points.")
    st.caption(f"Across the city, {n_flagged} of {len(data.deficits)} wards have at least one material deficit.")
    if main != NO_DEFICIT:
        domain_feats = [f for f in whatif_options(data.dictionary)
                        if data.dictionary.at[f, "domain"] == main]
        if domain_feats:
            st.button(f"Open Simulate rank with the {main} inputs ready to change",
                      key=f"diag_sim_{ward}", on_click=open_simulator, args=(main, domain_feats),
                      help="Goes to Simulate rank with this ward and the inputs of the domain named above.")
        else:
            st.caption(f"No input of the {main} domain can be changed on a what-if page.")

    st.subheader("Contribution of each domain to the predicted score")
    st.plotly_chart(domain_figure(rows), key="domain_chart", config={"displaylogo": False})
    if data.path == "shipped":
        st.caption("Each service bar adds up the contributions of that domain's service indicators (direction "
                   "≠ 0 in the feature dictionary; listed in the table below): how far they move this ward's "
                   f"prediction away from the city-average prediction (out of fold, mean over {reps} repeats; "
                   "the error bar is the SD over repeats). Blue raises, red lowers the prediction. A service "
                   "indicator counts in its domain only in repeats where its coefficient has the expected sign; "
                   "otherwise it goes to the grey 'not interpreted' bar. All other inputs form the grey context "
                   "bar. Neither grey bar is ever reported as a deficit.")
    else:
        st.caption("Each service bar adds up the contributions of that domain's service indicators (direction "
                   "≠ 0 in the feature dictionary; listed in the table below): how far they move this ward's "
                   "2013-model prediction away from the city-average prediction, using the frozen 2013 weights "
                   "on this year's features (no repeats). Blue raises, red lowers the prediction. A service "
                   "indicator counts in its domain only where its frozen coefficient has the expected sign; "
                   "otherwise it goes to the grey 'not interpreted' bar. All other inputs form the grey context "
                   "bar. Neither grey bar is ever reported as a deficit.")
    inputs = group_inputs(data)
    table = rows[["domain", "contrib_mean", "contrib_sd", "share_repeats_le_minus_tau", "material"]].rename(
        columns={"domain": "Domain", "contrib_mean": "Contribution (WQS points)", "contrib_sd": "SD over repeats",
                 "share_repeats_le_minus_tau": "Share of repeats at or below the threshold",
                 "material": "Material deficit"})
    table["Inputs counted"] = table["Domain"].map(inputs)
    st.dataframe(table, hide_index=True, key="domain_table",
                 column_config={"Contribution (WQS points)": st.column_config.NumberColumn(format="%+.3f"),
                                "SD over repeats": st.column_config.NumberColumn(format="%.3f"),
                                "Share of repeats at or below the threshold":
                                    st.column_config.NumberColumn(format="percent")})

    st.subheader("Indicators to examine")
    items = ward_indicators(data, ward)
    if not items:
        st.write("None listed for this ward.")
    else:
        if data.path == "shipped":
            st.caption("Indicators associated with a lower predicted score; examine in a field audit. Listed "
                       f"only if the indicator is a service measure, lowers the prediction in at least {k_min} "
                       f"of the {reps} repeats and by at least {C.TAU_INDICATOR:.2f} WQS points on average, lies "
                       "on the less favourable side of the city median, belongs to a material domain, and the "
                       f"models that explained this ward (none of which saw it) give it the expected sign in at "
                       f"least {k_min} of the {reps} repeats.")
        else:
            st.caption("Indicators associated with a lower 2013-model prediction; examine in a field audit. "
                       f"Listed only if the indicator is a service measure, lowers the prediction by at least "
                       f"{C.TAU_INDICATOR:.2f} WQS points, lies on the less favourable side of this year's city "
                       "median, belongs to a material domain, and its frozen 2013 coefficient has the expected "
                       "sign.")
        ind = pd.DataFrame([{
            "Indicator": display_label(it["feature"], data.dictionary), "Domain": it["domain"],
            "Ward": fmt_display(it["feature"], to_display(it["feature"], it["value"]), data.dictionary),
            "City median": fmt_display(it["feature"], data.display_medians[it["feature"]], data.dictionary),
            "Unit": display_unit(it["feature"], data.dictionary),
            "Contribution (WQS points)": float(it["contrib_mean"]),
            "feature": it["feature"]} for it in items])
        show_all = len(ind) <= 5 or st.toggle(f"Show all {len(ind)} indicators", key=f"diag_all_{ward}")
        st.dataframe(ind if show_all else ind.head(5), hide_index=True, key="indicator_table",
                     column_order=["Indicator", "Domain", "Ward", "City median", "Unit",
                                   "Contribution (WQS points)"],
                     column_config={"Contribution (WQS points)": st.column_config.NumberColumn(format="%+.3f")})
    with st.expander("How to read these diagnostics"):
        if data.path == "shipped":
            st.markdown(
                "- The explanations come from the final model specification (ridge regression) fitted **without** "
                f"this ward, in every fold of a repeated 5-fold cross-validation ({reps} repeats), and are "
                "averaged. Nothing in them depends on this ward's own official score. They are deterministic: "
                "re-running gives the same numbers.\n"
                "- A contribution is the model coefficient times the ward's distance from the training mean, so "
                "the contributions add up exactly to the prediction.\n"
                "- The diagnostics describe the prediction, not the official score. A ward with a high official "
                "score can still have a material deficit in its prediction, and the other way round.\n"
                f"- 'At least {k_min} of {reps} repeats' only removes the noise of how wards are split into folds; "
                "it does not measure how uncertain the coefficients themselves are.\n"
                "- Inputs are correlated (for example, sewer connections and closed drainage), so a domain's "
                "contribution reflects the pattern of the ward's census answers, not a single cause.")
        else:
            st.markdown(
                "- The explanations apply the saved 2013 ridge model (its frozen weights and training medians) "
                f"to the {data.year} features. The weights are fixed, so there are no cross-validation repeats.\n"
                "- A contribution is the model coefficient times the ward's distance from the 2013 training "
                "mean, so the contributions add up exactly to the 2013-model prediction.\n"
                "- The diagnostics describe the 2013-model prediction, not the uploaded score. A ward with a "
                "high score can still have a material deficit in its prediction, and the other way round.\n"
                "- Inputs are correlated (for example, sewer connections and closed drainage), so a domain's "
                "contribution reflects the pattern of the ward's census answers, not a single cause.")


def expected_sign(wi: WhatIf, dictionary: pd.DataFrame) -> int:
    """Sign of the change one would expect from the reviewed directions of the inputs set on the page
    (+1: they were moved towards 'better'), 0 when they point both ways."""
    total = sum(int(dictionary.at[g, "direction"]) * np.sign(float(wi.x_mod[g]) - float(wi.x_orig[g]))
                for g, r in wi.reasons.items() if r == "set on this page")
    return int(np.sign(total))


def whatif_note(f: str, reason: str, part: float, expected: int, direction: int, coef: float) -> str:
    """Note shown next to one input of the what-if table: an input whose model coefficient runs against
    its reviewed direction, or a linked context input whose association runs against the change the
    reviewed directions of the inputs set would lead one to expect."""
    if direction != 0 and np.sign(coef) != direction:
        return "model coefficient has the opposite sign to the expected direction (correlated inputs)"
    if reason.startswith("follows") and direction == 0 and part != 0 and expected != 0 and np.sign(part) != expected:
        return ("linked input (context, not a service measure); its association with the score runs against "
                "the expected direction of the inputs set")
    return ""


# --------------------------------------------------------------------------------------------------
# Overview, Ward recommendation and Technical view: every number read from a shipped file
# --------------------------------------------------------------------------------------------------
def per_unit_coefficients(final: dict) -> pd.Series:
    """Each input's coefficient in the model's raw units (coefficient / scale), the amount one unit moves it."""
    pipe = final["pipeline"]
    return pd.Series(np.ravel(pipe.named_steps["model"].coef_) / pipe.named_steps["scale"].scale_,
                     index=list(final["features"]))


def observed_best(data: Data, per_unit: pd.Series, feature: str) -> float:
    """The level the model likes best on this input among the values a real ward reaches (min or max)."""
    values = data.X[feature]
    return float(values.max()) if float(per_unit[feature]) >= 0 else float(values.min())


def level_name(level: str) -> str:
    return "best value any ward reaches" if level == "best" else "halfway from this ward to that value"


def front_case_settings(data: Data, final: dict, ward: int, front: str, level: str) -> dict[str, float]:
    """Set one front's inputs to a level; one answer per census question keeps the question's total."""
    x = data.X.loc[ward]
    per_unit = per_unit_coefficients(final)
    options = set(whatif_options(data.dictionary))
    groups = data.dictionary["compositional_group"]
    settings = {}
    for f in FRONT_FEATURES[front]:
        if f not in options:
            continue
        best = observed_best(data, per_unit, f)
        settings[f] = float(best if level == "best" else 0.5 * (float(x[f]) + best))
    # Leaving every answer of one census question set would overshoot its total, so the answer with the
    # largest modelled gain is set and the others are re-balanced by apply_whatif (the question keeps its total).
    pick = {}
    for g in {groups[f] for f in settings if groups[f]}:
        members = [f for f in settings if groups[f] == g]
        pick[g] = max(members, key=lambda f: abs(float(per_unit[f]) * (settings[f] - float(x[f]))))
    return {f: v for f, v in settings.items() if not groups[f] or pick[groups[f]] == f}


def case_verdict(lo: float, hi: float, moved: int) -> str:
    """The plain verdict of one what-if case, in the two wordings the page uses."""
    reliable, _ = move_reliability(lo, hi, moved)
    return ("the band moves and the change range stays above zero" if reliable
            else "inside the model's error")


def front_cases(data: Data, final: dict, ward: int) -> pd.DataFrame:
    """The ten front cases of the What-if page: five fronts at the best value and at the halfway level."""
    x = data.X.loc[ward]
    old_band = str(data.bands_model[ward])
    others = data.wards["pred_oof"].drop(ward)
    base = float(data.wards.at[ward, "pred_oof"])
    rows = []
    for front in FRONT_LABELS:
        for level in ("best", "half"):
            settings = front_case_settings(data, final, ward, front, level)
            wi = apply_whatif(x, settings, data.X, data.dictionary)
            if wi.problems:
                rows.append({"Front": front, "Level": level_name(level), "Inputs set": 0,
                             "New score": np.nan, "Change": np.nan, "Change range": "cannot be set",
                             "Old band": old_band, "New band": "-", "Bands moved": 0,
                             "Verdict": "inside the model's error", "front": front, "level": level})
                continue
            summary, _ = whatif_change(final, wi)
            new_score = base + summary["change"]
            new_band = band_for_score(new_score, others)
            moved = band_index(new_band) - band_index(old_band)
            rows.append({"Front": front, "Level": level_name(level), "Inputs set": len(wi.reasons),
                         "New score": new_score, "Change": summary["change"],
                         "Change range": f"{fmt_change(summary['lo'])} to {fmt_change(summary['hi'])}",
                         "Old band": old_band, "New band": new_band, "Bands moved": moved,
                         "Verdict": case_verdict(summary["lo"], summary["hi"], moved),
                         "front": front, "level": level})
    return pd.DataFrame(rows).sort_values(["Bands moved", "Change"], ascending=[False, False],
                                         kind="stable").reset_index(drop=True)


def best_allowed_settings(data: Data, final: dict, ward: int) -> dict[str, float]:
    """
    The setting that maximises this ward's predicted score, using only values a real ward reaches.

    The model is linear, so each input's best level is one of its two observed extremes, picked by the sign
    of its coefficient. A census question's answers must add up to this ward's total, so each question is
    re-balanced inside the observed ranges, in proportion to those best levels (the highest ones keep most).
    """
    x = data.X.loc[ward]
    per_unit = per_unit_coefficients(final)
    options = whatif_options(data.dictionary)
    groups = data.dictionary["compositional_group"]
    target = x.copy()
    for f in options:
        target[f] = observed_best(data, per_unit, f)
    for g in sorted({groups[f] for f in options if groups[f]}):
        members = [f for f in options if groups[f] == g]
        lo, hi = data.X[members].min(), data.X[members].max()
        values, _ = rebalance(np.maximum(target[members].to_numpy(dtype=float), 0.0),
                              float(x[members].sum()), lo.to_numpy(dtype=float), hi.to_numpy(dtype=float))
        if values is None:
            target[members] = x[members]
        else:
            target[members] = values
    return {f: float(target[f]) for f in options if not _same(float(target[f]), float(x[f]))}


def best_allowed(data: Data, final: dict, ward: int) -> tuple[WhatIf, dict, pd.DataFrame]:
    """The best the model allows: the setting, its change with the bootstrap range, and the per-input split."""
    settings = best_allowed_settings(data, final, ward)
    x = data.X.loc[ward]
    wi = apply_whatif(x, settings, data.X, data.dictionary)
    if wi.problems:                      # pragma: no cover - the settings are built to be settable
        raise ArtefactError("the best setting cannot be applied: " + "; ".join(wi.problems))
    lo, hi = data.X.min(), data.X.max()
    outside = [f for f in wi.x_mod.index
               if not (lo[f] - 1e-9 <= float(wi.x_mod[f]) <= hi[f] + 1e-9)]
    if outside:
        # The linked inputs follow from the ones set. Pull their drivers back inside the observed range so
        # that every value of the setting is a value a real ward reaches.
        settings = dict(settings)
        for _ in range(4):
            for f in outside:
                drivers = [ROAD_DENSITY, LIGHTS_PER_KM] if f == LIGHTS_PER_1K else \
                          [VEHICLES_PER_10K] if f == VEHICLES_PER_TONNE else []
                cut = (hi[f] / float(wi.x_mod[f])) if float(wi.x_mod[f]) > hi[f] else \
                      (lo[f] / float(wi.x_mod[f])) if float(wi.x_mod[f]) < lo[f] else 1.0
                for d in drivers:
                    if d in settings:
                        settings[d] = float(settings[d]) * cut
            wi = apply_whatif(x, settings, data.X, data.dictionary)
            outside = [f for f in wi.x_mod.index
                       if not (lo[f] - 1e-9 <= float(wi.x_mod[f]) <= hi[f] + 1e-9)]
            if not outside:
                break
    summary, split = whatif_change(final, wi)
    return wi, summary, split


def deficit_summary(data: Data, ward: int) -> tuple[list[str], float]:
    """The material deficit fronts of a ward, and how far they add up to lower its out-of-fold prediction."""
    raw = data.deficits.at[ward, "material_domains"]
    domains = json.loads(raw) if raw else []
    rows = data.diagnostics[(data.diagnostics["ward_no"] == ward) & (data.diagnostics["material"])]
    return list(domains), float(rows["contrib_mean"].sum())


def biggest_lever(data: Data, per_unit: pd.Series, ward: int) -> str | None:
    """The actionable input whose observed best level is associated with the largest rise in the score."""
    x = data.X.loc[ward]
    gains = {}
    for f in whatif_options(data.dictionary):
        change = float(per_unit[f]) * (observed_best(data, per_unit, f) - float(x[f]))
        if change > 0:
            gains[f] = change
    return max(gains, key=gains.get) if gains else None


def recommendation_table(data: Data, final: dict, limit: int = 20) -> pd.DataFrame:
    """
    The wards to look at first. Rule, in one sentence: the bottom band first, then the wards with more
    material deficit fronts, then the ones whose deficits add up to more.
    """
    per_unit = per_unit_coefficients(final)
    rows = []
    for ward in data.wards.index:
        domains, size = deficit_summary(data, ward)
        rows.append({"ward": int(ward), "band": str(data.bands_official[ward]),
                     "band_index": band_index(str(data.bands_official[ward])),
                     "n_fronts": len(domains), "deficit_size": size, "domains": domains})
    ordered = pd.DataFrame(rows).sort_values(
        ["band_index", "n_fronts", "deficit_size"], ascending=[True, False, True], kind="stable").head(limit)
    out = []
    for _, r in ordered.iterrows():
        ward = int(r["ward"])
        lever = biggest_lever(data, per_unit, ward)
        if lever is None:
            out.append({"Ward": ward, "Zone": data.wards.at[ward, "zone"], "Band": r["band"],
                        "Deficit fronts": ", ".join(r["domains"]) or "none",
                        "Biggest lever": "no input raises the prediction",
                        "Change associated with it": np.nan, "Band change": "none",
                        "Reliability": "inside the model's error", "feature": ""})
            continue
        settings = {lever: observed_best(data, per_unit, lever)}
        wi = apply_whatif(data.X.loc[ward], settings, data.X, data.dictionary)
        if wi.problems:
            out.append({"Ward": ward, "Zone": data.wards.at[ward, "zone"], "Band": r["band"],
                        "Deficit fronts": ", ".join(r["domains"]) or "none",
                        "Biggest lever": display_label(lever, data.dictionary),
                        "Change associated with it": np.nan, "Band change": "cannot be set",
                        "Reliability": "inside the model's error", "feature": lever})
            continue
        summary, _ = whatif_change(final, wi)
        base_band = str(data.bands_model[ward])
        new_score = float(data.wards.at[ward, "pred_oof"]) + summary["change"]
        new_band = band_for_score(new_score, data.wards["pred_oof"].drop(ward))
        moved = band_index(new_band) - band_index(base_band)
        out.append({"Ward": ward, "Zone": data.wards.at[ward, "zone"], "Band": r["band"],
                    "Deficit fronts": ", ".join(r["domains"]) or "none",
                    "Biggest lever": display_label(lever, data.dictionary),
                    "Change associated with it": summary["change"],
                    "Band change": (f"{base_band} to {new_band}" if moved else
                                    f"none (stays {base_band})"),
                    "Reliability": case_verdict(summary["lo"], summary["hi"], moved),
                    "feature": lever})
    return pd.DataFrame(out)


def test_function_count() -> int:
    """The number of test functions defined in tests/ (pytest runs more cases through parametrisation)."""
    total = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        total += len(re.findall(r"^def test_", path.read_text(encoding="utf-8"), flags=re.M))
    return total


def ledger_rows(data: Data, card: dict) -> list[dict[str, str]]:
    """Every number shown on the pages, where it comes from and the file it is read from."""
    m = data.metrics
    rc, lz, iv, bl = m["random_cv"], m["lozo"], m["intervals"], m["baselines"]
    return [
        {"Number": "Wards covered", "Value": str(m["n_wards"]),
         "Where it comes from": "one row per BBMP ward of the 2009-2022 layering",
         "File": "results/metrics.json (n_wards)"},
        {"Number": "Mean 2013 total" if data.path == "shipped" else f"Mean {data.year} score",
         "Value": f"{data.wards['wqs_2013'].mean():.1f}",
         "Where it comes from": ("mean of the published official scores" if data.path == "shipped"
                                 else f"mean of the {data.year} scores, {data.label}"),
         "File": "data/processed/wards.csv"},
        {"Number": "Wards in each band", "Value": ", ".join(
            f"{label} {int((data.bands_official == label).sum())}" for label in BAND_LABELS),
         "Where it comes from": "the band rule on the official scores", "File": "results/ward_table.csv"},
        {"Number": "Cross-validated R²", "Value": f"{rc['r2_mean']:.6f}",
         "Where it comes from": f"pooled out-of-fold, repeated 5-fold, {rc['n_repeats']} repeats",
         "File": "results/metrics.json (random_cv.r2_mean)"},
        {"Number": "R² 95% CI", "Value": f"{rc['r2_ci95'][0]:.3f} to {rc['r2_ci95'][1]:.3f}",
         "Where it comes from": "ward bootstrap", "File": "results/metrics.json (random_cv.r2_ci95)"},
        {"Number": "Leave-one-zone-out R²", "Value": f"{lz['r2_mean']:.6f}",
         "Where it comes from": "each zone predicted by a model fitted on the other seven",
         "File": "results/metrics.json (lozo.r2_mean)"},
        {"Number": "RMSE / MAE", "Value": f"{rc['rmse']:.6f} / {rc['mae']:.6f}",
         "Where it comes from": "out-of-fold error in WQS points", "File": "results/metrics.json"},
        {"Number": "Spearman / bottom-20% precision",
         "Value": f"{rc['spearman']:.6f} / {rc['bottom20_precision']:.2f}",
         "Where it comes from": "rank agreement, and the share of the bottom 20% found",
         "File": "results/metrics.json"},
        {"Number": "80% interval coverage and width",
         "Value": f"{iv['coverage']:.3f}; {iv['mean_width']:.2f} WQS points",
         "Where it comes from": iv["method"], "File": "results/metrics.json (intervals)"},
        {"Number": "Baselines", "Value": f"null {bl['null']:.3f}, population growth {bl['growth_ols']:.3f}, "
         f"core/outer {bl['core_outer']:.3f}", "Where it comes from": "simple models on the same folds",
         "File": "results/metrics.json (baselines)"},
        {"Number": "Core-ward skill", "Value": f"R² {m['within_group']['core']['r2_around_group_mean']:.2f}, "
         f"Spearman {m['within_group']['core']['spearman']:.2f}",
         "Where it comes from": "predictions inside the core wards",
         "File": "results/metrics.json (within_group.core)"},
        {"Number": "Penalty and seed", "Value": f"alpha {card['alpha']:.1f}, seed {card['seed']}",
         "Where it comes from": "the saved final model", "File": "models/model_card.json"},
        {"Number": "New-year path 1: predicted score and 80% interval", "Value": "computed per ward",
         "Where it comes from": "the saved 2013 model on the uploaded features (no fitting on the file)",
         "File": "models/final_model.joblib"},
        {"Number": "New-year path 2: score column, bands and ranks", "Value": "computed per ward",
         "Where it comes from": "the uploaded score column; bands and tie-aware ranks recomputed from it",
         "File": "no file: the uploaded CSV stays in the session (dashboard/app.py)"},
        {"Number": "Crosswalk: overlap shares, composite and no-match flags", "Value": "computed per ward",
         "Where it comes from": "the uploaded boundary intersected with the 198 old wards by area",
         "File": "data/raw/BBMP_oldWards.geojson"},
        {"Number": "Test count", "Value": str(test_function_count()),
         "Where it comes from": "test functions defined in the repository (parametrised cases add more)",
         "File": "tests/test_*.py"},
    ]


def page_overview(data: Data, ward: int) -> None:
    """The city landing page: the headline numbers of the frozen file, and how to read the app."""
    st.header("Overview: Bengaluru's 198 wards" if data.path == "shipped"
              else f"Overview: {data.year} wards")
    if data.path != "shipped":
        st.info(f"Showing {data.year}: scores {data.label}. Model numbers and the 2013 cross-validation "
                "results come from the frozen 2013 model, whose official view is unchanged.")
    m = data.metrics
    rc = m["random_cv"]
    counts = {label: int((data.bands_official == label).sum()) for label in BAND_LABELS}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Wards covered", f"{len(data.wards)}", border=True,
              help="The 2009-2022 delimitation, the layer this app draws. The 243-ward 2022 layer is not in "
                   "the app unless you upload it on New year, same city.")
    c2.metric("Mean official total, 2013" if data.path == "shipped" else f"Mean {official_label(data)}",
              f"{data.wards['wqs_2013'].mean():.1f}", border=True,
              help=("Mean of the published Janaagraha Ward Quality Score 2013, 0-10 scale." if data.path == "shipped"
                    else f"Mean of the {data.year} scores, {source_phrase(data)}, 0-10 scale."))
    c3.metric("Cross-validated R²", f"{rc['r2_mean']:.3f}", border=True,
              help=f"2013 model, 95% CI {rc['r2_ci95'][0]:.3f} to {rc['r2_ci95'][1]:.3f}, repeated 5-fold, "
                   f"{rc['n_repeats']} repeats.")
    c4.metric("Wards in the bottom fifth", f"{counts[BAND_LABELS[0]]}", border=True,
              help="A band is 20% of the wards; a tie is never split, so the counts differ by a ward or two.")
    if data.path == "shipped":
        st.markdown(f"This app covers the **198 wards** of the 2009-2022 layering. The 243-ward 2022 layer is "
                    "not in the app.\n\n"
                    f"The city mean is **{data.wards['wqs_2013'].mean():.1f}** on the 0-10 scale. The model "
                    f"explains about **{rc['r2_mean']:.0%}** of the difference between wards (R² "
                    f"{rc['r2_mean']:.6f}, 95% CI {rc['r2_ci95'][0]:.3f} to {rc['r2_ci95'][1]:.3f}); the rest "
                    "is not in the data. This is an association, not a cause.")
    else:
        st.markdown(f"This view covers the **{len(data.wards)} wards** of {data.year}; scores are "
                    f"**{data.label}** on the 0-10 scale, with a mean of **{data.wards['wqs_2013'].mean():.1f}**. "
                    f"The bands below are recomputed from the {data.year} scores with the same rule as 2013 "
                    "(five bands of 20%, a tie never split). The 2013 model explains about "
                    f"**{rc['r2_mean']:.0%}** of the difference between the 2013 wards; the rest is not in the "
                    "data. This is an association, not a cause.")
    st.subheader("Wards in each band")
    band_table = pd.DataFrame({"Band": list(BAND_LABELS), "Wards": [counts[lb] for lb in BAND_LABELS],
                               "Share of the wards (%)": [100.0 * counts[lb] / len(data.wards)
                                                          for lb in BAND_LABELS]})
    st.dataframe(band_table, hide_index=True, key="overview_bands",
                 column_config={"Share of the wards (%)": st.column_config.NumberColumn(format="%.1f%%")})
    st.caption(BAND_HELP)
    try:
        rounds = scoring_check()["rounds"]
    except (ArtefactError, FileNotFoundError, ValueError):
        rounds = None
    if rounds and data.path == "shipped":
        st.subheader("How stable the bands are")
        d1, d2, d3 = st.columns(3)
        d1.metric("Same band in 2010 and 2013", f"{rounds['same_band']:.0%}", border=True,
                  help="Share of wards that stayed in the same band between the two real survey rounds.")
        d2.metric("Within one band", f"{rounds['within_one']:.0%}", border=True,
                  help="Share of wards that moved by at most one band between the two rounds.")
        d3.metric("Median move", f"{rounds['median_shift']:.0f} places", border=True,
                  help="Median change of rank between the two rounds.")
        st.caption("Read from the 2010 and 2013 columns of the published table "
                   f"({C.rel(C.DATABOOK)}). A single rank overclaims; a band is what these data support.")
    st.subheader("How to read this app")
    st.markdown(
        "- **A band is a position, not a rating.** Five bands of 20% of the wards, counted from the lowest "
        "score up: bottom fifth, lower fifth, middle fifth, upper fifth, top fifth. A tie is never split, so "
        "a band holds about 40 wards.\n"
        "- **The model can say:** which inputs are associated with a lower or higher predicted score, how "
        "uncertain that prediction is (80% interval), and how a model-based what-if moves the prediction.\n"
        "- **The model cannot say:** what a project would achieve, which ward to fund, or how two core wards "
        f"differ: among the {m['within_group']['core']['n']} core wards it does not separate better from "
        f"worse wards (R² {m['within_group']['core']['r2_around_group_mean']:.2f}, Spearman "
        f"{m['within_group']['core']['spearman']:.2f}).\n"
        "- **Where the limits are written:** the Scoring rule page (the 2013 total is the average of the five "
        "fronts) and About (sources, timing, what was withdrawn).")
    st.subheader("The city at a glance")
    try:
        geo = geometry_for(data)
        variable = "Official WQS 2013 (Janaagraha Databook)"
        st.plotly_chart(map_figure(data, geo, variable, ward, True), key="overview_map",
                        config={"scrollZoom": True, "displaylogo": False})
        st.caption("The same map as the Map page, coloured by the score. " + MAP_ATTRIBUTION)
    except ArtefactError as err:
        st.error(f"The map cannot be drawn: {err}")


def hide_static_index() -> None:
    """Hide the row-number column that st.table always draws (it is not a number of the data)."""
    if not st.session_state.get("static_index_css"):
        st.session_state["static_index_css"] = True
        st.markdown("<style>.stTable table th:first-child, .stTable table td:first-child "
                    "{display: none;}</style>", unsafe_allow_html=True)


def wrap_table(df: pd.DataFrame, nowrap: tuple[str, ...] = (), wide: dict[str, int] | None = None):
    """A wrapped static table: st.table wraps long text (st.dataframe cannot), the running row number
    is hidden, short columns never break a word, and long columns get a minimum width.

    pandas' Styler refuses a frame with a repeated index value or a repeated column name, so the index
    is reset and every column is given a unique name here, for every table that uses this helper."""
    hide_static_index()
    df = df.reset_index(drop=True).copy()
    seen: set[str] = set()
    names: list[str] = []
    first: dict[str, str] = {}
    for col in df.columns:
        base = str(col)
        name, n = base, 2
        while name in seen:
            name, n = f"{base} ({n})", n + 1
        seen.add(name)
        names.append(name)
        first.setdefault(base, name)
    df.columns = names
    styled = df.style
    if nowrap:
        short = [first.get(name, name) for name in nowrap if first.get(name, name) in seen]
        if short:
            styled = styled.set_properties(subset=short, **{"white-space": "nowrap"})
            for name in short:
                col = list(df.columns).index(name) + 2  # +1 for the index column, +1 for 1-based CSS
                styled = styled.set_table_styles([{"selector": f"th:nth-child({col})",
                                                  "props": [("white-space", "nowrap")]}], overwrite=False)
    for name, px in (wide or {}).items():
        name = first.get(name, name)
        if name not in seen:
            continue
        col = list(df.columns).index(name) + 2          # +1 for the blank index column, +1 for 1-based CSS
        styled = styled.set_table_styles([{"selector": f"td:nth-child({col}), th:nth-child({col})",
                                          "props": [("min-width", f"{px}px")]}], overwrite=False)
    return styled


def page_recommendation(data: Data, ward: int) -> None:
    """The wards to look at first, by one stated rule, with the biggest single lever of each."""
    st.header("Ward recommendation: the wards to look at first")
    final = model_for(data)
    st.markdown("**The rule, in one sentence:** the bottom band first, then the wards with more material "
                "deficit fronts, then the wards whose deficits add up to more.")
    table = recommendation_table(data, final)
    if table.empty:
        st.warning("No ward can be ordered by this rule with the current inputs.")
        return
    shown = table.drop(columns=["feature"])[["Ward", "Zone", "Band", "Deficit fronts", "Biggest lever",
                                              "Change associated with it", "Band change", "Reliability"]].copy()
    shown["Change associated with it"] = shown["Change associated with it"].map(
        lambda v: "-" if pd.isna(v) else f"{v:+.2f}")
    shown = shown.rename(columns={"Change associated with it": "Change"})
    st.table(wrap_table(shown, nowrap=("Ward", "Zone", "Band", "Change"),
                        wide={"Deficit fronts": 250, "Biggest lever": 170, "Band change": 120,
                              "Reliability": 150}))
    st.caption("Deficit fronts come from the Diagnostics page rule (a service domain that lowers this "
               + ("ward's out-of-fold prediction by the material threshold in most cross-validation repeats). "
                  if data.path == "shipped" else
                  "ward's 2013-model prediction by at least the material threshold; the weights are frozen). ")
               + "The biggest lever is the input whose best observed level is associated with the largest rise in "
               "the prediction; its change and range come from the final model's ward bootstrap. The levels "
               "are values a real ward already reached, not a costed project. 'Change' is the change that "
               "comes with the biggest lever at its best observed level.")
    st.markdown(f"**Not a funding order.** The rule orders wards by what the data describe; it says nothing "
                f"about what a project would achieve. Among the {data.metrics['within_group']['core']['n']} "
                f"core wards the model does not separate better from worse wards (R² "
                f"{data.metrics['within_group']['core']['r2_around_group_mean']:.2f}, Spearman "
                f"{data.metrics['within_group']['core']['spearman']:.2f}), so a core ward's place in this "
                "table is not evidence that it is worse served than another core ward. Associations, not "
                "causes.")
    st.caption("Change is the model's association: it moves the prediction when the input takes a level a real "
               "ward reached, with every other input held. A change is called inside the model's error when its "
               "range contains zero or the band does not move.")


def page_technical(data: Data, ward: int) -> None:
    """The model, its metrics, the baselines, the leakage checks and the ledger of the page numbers."""
    st.header("Technical view: model, metrics and where every number comes from")
    if data.path != "shipped":
        st.info(f"Showing {data.year}: scores {data.label}. This page describes the frozen 2013 model and its "
                "cross-validation results.")
    card = load_final_model_card()
    m = data.metrics
    rc, lz, iv, bl = m["random_cv"], m["lozo"], m["intervals"], m["baselines"]
    st.subheader("The model")
    st.markdown(
        f"- **{card['label']}** ({M.FINAL_MODEL}): penalty alpha {card['alpha']:.1f} chosen by efficient "
        f"leave-one-out on the {card['n_wards']} wards; {card['n_features']} inputs; target "
        f"`{card['target']}`; seed {card['seed']}.\n"
        f"- Validation: {m['cv']}.\n"
        f"- Intervals: {iv['method']} at level {iv['level']:.1f}, marginal coverage; the what-if range is "
        f"{card['uncertainty']['what_if_range']}.\n"
        "- **The target is the 2013 score. This app is not a forecast of later years.**")
    st.subheader("Metrics with their intervals")
    metrics_rows = pd.DataFrame([
        {"Measure": "R² (random CV)", "Value": f"{rc['r2_mean']:.6f}",
         "Interval": f"SD {rc['r2_sd']:.3f}; 95% CI {rc['r2_ci95'][0]:.3f} to {rc['r2_ci95'][1]:.3f}"},
        {"Measure": "R² (leave one zone out)", "Value": f"{lz['r2_mean']:.6f}",
         "Interval": f"95% CI {lz['r2_ci95'][0]:.3f} to {lz['r2_ci95'][1]:.3f}"},
        {"Measure": "RMSE (WQS points)", "Value": f"{rc['rmse']:.6f}", "Interval": "out of fold"},
        {"Measure": "MAE (WQS points)", "Value": f"{rc['mae']:.6f}", "Interval": "out of fold"},
        {"Measure": "Spearman rank correlation", "Value": f"{rc['spearman']:.6f}", "Interval": "out of fold"},
        {"Measure": "Bottom-20% precision", "Value": f"{rc['bottom20_precision']:.2f}",
         "Interval": "share of the 40 lowest-scoring wards predicted in the bottom fifth"},
        {"Measure": "80% interval coverage", "Value": f"{iv['coverage']:.3f}",
         "Interval": f"mean width {iv['mean_width']:.2f} WQS points"}])
    st.dataframe(metrics_rows, hide_index=True, key="technical_metrics")
    st.caption("All read from results/metrics.json, written by scripts/02_benchmark.py.")
    st.subheader("Baselines and the other learners")
    base_rows = pd.DataFrame([{"Model": name, "R²": float(value)} for name, value in
                              {"City mean (null)": bl["null"], "Population growth": bl["growth_ols"],
                               "Core or outer zone": bl["core_outer"]}.items()] +
                             [{"Model": M.MODEL_LABELS.get(k, k), "R²": float(v["r2_mean"])}
                              for k, v in m["models_random_cv_r2"].items()
                              if k in ("ridge", "et", "rf", "pls", "stack", "avg")])
    st.dataframe(base_rows, hide_index=True, key="technical_baselines",
                 column_config={"R²": st.column_config.NumberColumn(format="%.3f")})
    st.markdown(f"The trees are not better: random forest R² {m['models_random_cv_r2']['rf']['r2_mean']:.3f} "
                f"({m['models_random_cv_r2']['rf']['r2_ci95'][0]:.3f} to "
                f"{m['models_random_cv_r2']['rf']['r2_ci95'][1]:.3f}) and extra trees "
                f"{m['models_random_cv_r2']['et']['r2_mean']:.3f} "
                f"({m['models_random_cv_r2']['et']['r2_ci95'][0]:.3f} to "
                f"{m['models_random_cv_r2']['et']['r2_ci95'][1]:.3f}), against ridge "
                f"{rc['r2_mean']:.3f}; no learner differs from ridge after the Holm adjustment. Ridge is "
                "kept because its contributions are exact and linear.")
    st.subheader("The leakage checks, and what was withdrawn")
    try:
        lea = load_leakage()
        et = lea["a_holdouts"]["test_r2"]["et_draft"]
        st.markdown(
            f"- 100 hold-outs, extra trees: median test R² {et['earlier_design']['median']:.2f} when synthetic "
            f"rows are made from all wards before the split, {et['none']['median']:.2f} with no augmentation "
            "on the same held-out wards.\n"
            f"- The draft's seed-42 split gives {et['earlier_design']['p95']:.3f} R² under its own design, "
            f"the 95th percentile of the 100 hold-outs; {et['earlier_design']['frac_seeds_r2_ge_reported_0.827']:.0%} "
            "of the hold-outs reach the reported 0.827. That split is favourable, so the figure is "
            "withdrawn.\n"
            "- Repeated 10 × 5 cross-validation with synthetic rows from the training wards only: no gain for "
            "ridge (Holm p = 1), so no augmentation is used anywhere in the project.\n"
            "- The earlier R² of about 0.83 came from near-copies of test wards in the training data. The "
            "withdrawn figure is not shown as a result anywhere in this app.")
    except (FileNotFoundError, KeyError, ValueError) as err:
        st.warning(f"The leakage report cannot be read: {err}")
    st.subheader("The ledger: every number on these pages")
    ledger = pd.DataFrame(ledger_rows(data, card))
    st.table(wrap_table(ledger, nowrap=("Number",), wide={"Value": 220, "Where it comes from": 260,
                                                          "File": 230}))
    st.caption("Every figure on the shipped pages is read from one of the files above at run time. No number "
               "is typed into the dashboard. Associations, not causes.")


def whatif_band_moves(data: Data, ward: int, final: dict) -> pd.DataFrame:
    """Section of the What-if page: each front at two levels, and what the model does with the band."""
    st.subheader("Moves that change the band")
    st.caption(f"For each front, this ward's inputs of that front are set to one of two levels: the best "
               f"value any of the {len(data.X)} wards of this year reaches on each input, or the halfway point "
               f"between this ward and that value. All {len(data.X)} wards are then re-scored with the saved "
               "2013 model and the change is read against its ward-bootstrap range. Answers to one census "
               "question keep that question's total, so one answer per question is set and the others "
               "re-balance.")
    cases = front_cases(data, final, ward)
    shown = pd.DataFrame({
        "Front": cases["Front"],
        "Level": cases["Level"],
        "Inputs set": cases["Inputs set"],
        "New score": cases["New score"].map(lambda v: f"{v:.2f}"),
        "Change (range)": ["-" if pd.isna(c) else f"{c:+.2f} ({r})"
                           for c, r in zip(cases["Change"], cases["Change range"])],
        "Band": [f"{b} (no change)" if a == b else (f"{a} to {b}" if b != "-" else f"{a} (cannot be set)")
                 for a, b in zip(cases["Old band"], cases["New band"])],
        "Bands moved": cases["Bands moved"],
        "Verdict": cases["Verdict"]})
    st.table(wrap_table(shown, nowrap=("Front", "Level", "Inputs set", "New score", "Bands moved"),
                        wide={"Verdict": 250}))
    st.markdown("**The levels are values a real ward already reached, not a costed project.** The model "
                "associates each level with the band in the row; it does not say that a project would reach "
                "that level or move the band. A row is called inside the model's error when the range of the "
                "change contains zero or the band does not move.")
    if int(data.wards.at[ward, "outer_zone"]) == 0:
        st.caption(core_caveat(data))
    return cases


def whatif_best_allowed(data: Data, ward: int, final: dict) -> tuple[dict, pd.DataFrame]:
    """Section of the What-if page: the best setting the model allows for this ward, and its per-input split."""
    st.subheader("The best the model allows")
    base = float(data.wards.at[ward, "pred_oof"])
    wi, summary, split = best_allowed(data, final, ward)
    best_score = base + summary["change"]
    new_band = band_for_score(best_score, data.wards["pred_oof"].drop(ward))
    moved = band_index(new_band) - band_index(str(data.bands_model[ward]))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best predicted score", f"{best_score:.2f}", border=True,
              help="The out-of-fold prediction shown at the top of the page plus the model's change.")
    c2.metric("Change at the best setting", fmt_change(summary["change"]), border=True,
              help=f"predict(best setting) minus predict(this ward's inputs). Range: "
                   f"{fmt_change(summary['lo'])} to {fmt_change(summary['hi'])}.")
    c3.metric("Band at the best setting", new_band, border=True, help=BAND_HELP)
    c4.metric("Bands moved", f"{moved:+d}", border=True,
              help="How many bands the model's band moves at the best setting: a positive number is a higher "
                   "band (a better position).")
    st.markdown(f"**Verdict: {case_verdict(summary['lo'], summary['hi'], moved)}.** A band move is inside "
                "the model's error when the range of the change contains zero or the band does not move.")
    coef = pd.Series(np.ravel(final["pipeline"].named_steps["model"].coef_), index=list(final["features"]))
    rows = []
    for f in split.abs().sort_values(ascending=False).head(8).index:
        rows.append({"Input": display_label(f, data.dictionary),
                     "Unit": display_unit(f, data.dictionary),
                     "This ward": fmt_display(f, to_display(f, wi.x_orig[f]), data.dictionary),
                     "Best setting": fmt_display(f, to_display(f, wi.x_mod[f]), data.dictionary),
                     "Change in predicted WQS": float(split[f]), "feature": f})
    best_table = pd.DataFrame(rows).drop(columns=["feature"])
    best_table["Change in predicted WQS"] = best_table["Change in predicted WQS"].map(lambda v: f"{v:+.4f}")
    st.table(wrap_table(best_table, nowrap=("Unit", "This ward", "Best setting",
                                              "Change in predicted WQS"), wide={"Input": 260}))
    st.warning("**An upper bound of the model, not a plan.** It sets every input at its best at once, which no "
               "real project does, and it holds every other input of the ward fixed. Read it as the most the "
               "model can say about this ward, not as an expected outcome. Core wards keep the core caveat.")
    st.caption(f"Each input is set to the extreme a ward of this year reaches (the maximum when its "
               "association is positive, the minimum when it is negative), and each census question is repaired "
               "inside the observed ranges so that its answers still add up to this ward's total. The per-input "
               "amounts add up exactly to the change above (the final model is linear).")
    if int(data.wards.at[ward, "outer_zone"]) == 0:
        st.caption(core_caveat(data))
    return summary, pd.DataFrame(rows)


def page_whatif(data: Data, ward: int) -> None:
    st.header(f"What-if: {ward_title(data, ward)}")
    st.warning(ASSOCIATION_NOTE)
    try:
        final = model_for(data)
    except M.FinalModelError as err:
        st.error(f"The what-if page needs the final model: {err}")
        return
    row = data.wards.loc[ward]
    st.caption(f"For reference: {official_label(data)} {row['wqs_2013']:.2f}; {oof_label(data)} "
               f"{row['pred_oof']:.2f} ({INTERVAL_LABEL} {interval_text(row)}). Only the change is computed "
               "here; there is no new score or rank.")
    dictionary = data.dictionary
    options = whatif_options(dictionary)
    chosen = st.multiselect(
        "Inputs to change (service and infrastructure measures only)", options, key="wi_features",
        format_func=lambda f: f"{display_label(f, dictionary)} · {dictionary.at[f, 'domain']}",
        help="Census composition, assets and demographics are context variables and cannot be changed here.")
    x = data.X.loc[ward]
    settings: dict[str, float] = {}
    if chosen and st.button("Reset the sliders to this ward's values", key=f"wi_reset_{ward}"):
        for f in chosen:
            st.session_state.pop(f"wi_{ward}_{f}", None)
        st.rerun()
    for f in chosen:
        values = to_display(f, data.X[f].to_numpy())
        lo, hi, current = float(values.min()), float(values.max()), float(to_display(f, x[f]))
        unit = display_unit(f, dictionary)
        if unit.startswith("%"):
            step, fmt = 0.1, "%.1f"
        elif unit == "routes":
            step, fmt = 1.0, "%.0f"
        else:
            step = 10.0 ** math.floor(math.log10((hi - lo) / 200.0))
            fmt = f"%.{max(0, -int(math.floor(math.log10(step))))}f"
        label = display_label(f, dictionary)
        if unit.lower() not in label.lower():
            label = f"{label} ({unit})"
        new = st.slider(label, min_value=lo, max_value=hi, value=current,
                        step=step, format=fmt, key=f"wi_{ward}_{f}",
                        help=f"Range observed across the {len(data.X)} wards of this year: {fmt % lo} to "
                             f"{fmt % hi}. This ward: {fmt % current}.")
        # The slider moves on a grid that need not contain the ward's own value: anything within half a
        # step of it (e.g. a slider moved and put back) counts as unchanged.
        settings[f] = x[f] if abs(new - current) < step / 2 else from_display(f, new)
    st.caption(f"Sliders are limited to the range observed across the {len(data.X)} wards of this year. "
               "Answers to one census question keep this ward's total: when you set one, the answers you did "
               "not set are re-scaled in proportion. Linked inputs follow (latrine subtotal; streetlights per "
               "1,000 residents; vehicles per tonne of waste).")

    wi = apply_whatif(x, settings, data.X, dictionary)
    for p in wi.problems:
        st.error(p)
    if wi.problems:
        return
    summary, split = whatif_change(final, wi)
    c1, c2 = st.columns(2)
    c1.metric("Change in predicted WQS", fmt_change(summary["change"]), border=True,
              help="predict(modified inputs) minus predict(this ward's inputs), final ridge model. Exactly "
                   "0 when nothing is changed.")
    c2.metric(f"{float(final['bootstrap_level']):.0%} range of the change",
              f"{fmt_change(summary['lo'])} to {fmt_change(summary['hi'])}" if summary["change"] != 0
              else "0.000 to 0.000",
              border=True, help=f"From {len(final['bootstrap_coefs'])} ward-bootstrap refits of the final model at "
                                "its fixed penalty.")
    for n in wi.notes:
        st.warning(n)
    if split.empty:
        st.caption("Nothing changed yet: choose inputs above and move their sliders.")
    else:
        coef = pd.Series(np.ravel(final["pipeline"].named_steps["model"].coef_),
                         index=list(final["features"]))
        expected = expected_sign(wi, dictionary)
        rows = []
        for f in sorted(split.index, key=lambda f: (wi.reasons[f] != "set on this page", f not in options, f)):
            rows.append({
                "Input": display_label(f, dictionary),
                "Unit": display_unit(f, dictionary),
                "This ward": fmt_display(f, to_display(f, wi.x_orig[f]), dictionary),
                "What-if": fmt_display(f, to_display(f, wi.x_mod[f]), dictionary),
                "How it changed": wi.reasons[f],
                "Associated change in predicted WQS": float(split[f]),
                "Note": whatif_note(f, wi.reasons[f], float(split[f]), expected,
                                    int(dictionary.at[f, "direction"]), float(coef[f])),
                "feature": f,
            })
        driver = split.abs().idxmax()
        if wi.reasons[driver].startswith("follows") and np.sign(split[driver]) == np.sign(summary["change"]):
            st.warning(f"Most of this change comes from the linked input \"{display_label(driver, dictionary)}\", "
                       "not from the input you set: it reflects how correlated inputs move together in the data, "
                       "not an expected effect of the change.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, key="whatif_table",
                     column_order=["Input", "Unit", "This ward", "What-if",
                                   "Associated change in predicted WQS", "How it changed", "Note"],
                     column_config={"Associated change in predicted WQS":
                                    st.column_config.NumberColumn(format="%+.4f")})
        st.caption("The per-input amounts add up exactly to the change above (the final model is linear).")
    whatif_band_moves(data, ward, final)
    whatif_best_allowed(data, ward, final)


def page_simulate(data: Data, ward: int) -> None:
    """The ward's band on the official and on the model's scores, and how a change moves the model band."""
    st.header(f"Simulate rank: {ward_title(data, ward)}")
    if data.path == "shipped":
        try:
            st.caption(band_evidence(scoring_check()))
        except (ArtefactError, FileNotFoundError, ValueError):
            st.caption("A band is a group of 20% of the wards; it is not a rank.")
    else:
        st.caption(f"A band is a group of 20% of the {len(data.wards)} wards of {data.year}; it is not a rank. "
                   f"Scores are {data.label}.")
    row = data.wards.loc[ward]
    band_off, band_mod = str(data.bands_official[ward]), str(data.bands_model[ward])
    others_model = data.wards["pred_oof"].drop(ward)
    n_wards = len(data.wards)
    st.subheader("Where the ward sits")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Band on the official 2013 score" if data.path == "shipped"
              else f"Band on the {data.year} score", band_off, border=True, help=BAND_HELP)
    c2.metric(rank_label(data), rank_text(data, ward), border=True, help=RANK_HELP)
    c3.metric(oof_label(data), f"{row['pred_oof']:.2f}", border=True,
              help=("Mean prediction of models that never saw this ward. " if data.path == "shipped"
                    else "The saved 2013 model applied to this year's features. ")
                   + f"80% interval {interval_text(row)}.")
    c4.metric("Band on the model's prediction", band_mod, border=True, help=BAND_HELP)
    best, worst = model_rank_range(row["pi80_lo"], row["pi80_hi"], others_model)
    if data.path == "shipped":
        st.caption(
            f"The first two cards come from the **published 2013 score**: rank {rank_text(data, ward)} is "
            f"tie-aware (equal scores share the best rank, Databook rank {databook_rank_text(data, ward)}) and "
            f"sits in the {band_off}. The last two come from the **model**: the out-of-fold prediction "
            f"{row['pred_oof']:.2f} (80% interval {interval_text(row)}) sits in the {band_mod}, and the model "
            f"rank that fits that interval is {best} to {worst} of {n_wards}.")
    else:
        st.caption(
            f"The first two cards come from the **{data.year} score** ({source_phrase(data)}): rank "
            f"{rank_text(data, ward)} is tie-aware and sits in the {band_off}. The last two come from the "
            f"**2013 model**: its prediction {row['pred_oof']:.2f} (80% interval {interval_text(row)}) sits "
            f"in the {band_mod}, and the model rank that fits that interval is {best} to {worst} of "
            f"{n_wards}.")
    if int(row["outer_zone"]) == 0:
        st.caption(core_caveat(data))
    origin = st.session_state.get("sim_from")
    if origin:
        st.info(f"Opened from the Diagnostics page: the material deficit of this ward is **{origin}**. The "
                "inputs of that domain are selected below; move them to see what the model does with the band.")
    st.subheader("What a change does to the band")
    st.warning(ASSOCIATION_NOTE)
    try:
        final = model_for(data)
    except M.FinalModelError as err:
        st.error(f"The simulator needs the final model: {err}")
        return
    dictionary = data.dictionary
    options = whatif_options(dictionary)
    settings = sim_input_controls(data, ward)
    wi = apply_whatif(data.X.loc[ward], settings, data.X, dictionary)
    for p in wi.problems:
        st.error(p)
    if wi.problems:
        return
    for note in wi.notes:
        st.warning(note)
    summary, split = whatif_change(final, wi)
    new_score = float(row["pred_oof"]) + summary["change"]
    score_lo = float(row["pred_oof"]) + summary["lo"]
    score_hi = float(row["pred_oof"]) + summary["hi"]
    new_band = band_for_score(new_score, others_model)
    moved = band_index(new_band) - band_index(band_mod)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("New predicted score", f"{new_score:.2f}", border=True,
              help="The out-of-fold prediction shown above plus the model's change.")
    d2.metric("Change in predicted WQS", fmt_change(summary["change"]), border=True,
              help="predict(modified inputs) minus predict(this ward's inputs), final ridge model. Exactly "
                   "0 when nothing is changed.")
    d3.metric(f"{float(final['bootstrap_level']):.0%} range of the change",
              f"{fmt_change(summary['lo'])} to {fmt_change(summary['hi'])}" if summary["change"] != 0
              else "0.000 to 0.000", border=True,
              help=f"From {len(final['bootstrap_coefs'])} ward-bootstrap refits of the final model at its "
                   "fixed penalty.")
    d4.metric("Band after the change", new_band, border=True, help=BAND_HELP)
    if moved == 0:
        move_text = f"The model band does not change: it stays the {new_band}."
    else:
        move_text = (f"The model band moves {'up' if moved > 0 else 'down'} {abs(moved)} "
                     f"band{'s' if abs(moved) > 1 else ''}: from the {band_mod} to the {new_band}.")
    if summary["change"] == 0:   # nothing changed: show the ward's own prediction interval, as above
        score_lo, score_hi = float(row["pi80_lo"]), float(row["pi80_hi"])
        source = "the ward's 80% prediction interval"
    else:
        source = f"the {float(final['bootstrap_level']):.0%} interval on the change"
    best_new, worst_new = model_rank_range(score_lo, score_hi, others_model)
    st.markdown(f"**{move_text}** The ranks that fit this score range are {best_new} to {worst_new} of "
                f"{n_wards} (a higher score is a better rank). That range comes from {source}, not from "
                "re-ranking the wards one at a time.")
    reliable, why = move_reliability(summary["lo"], summary["hi"], moved)
    if reliable:
        st.info("**Can you trust this move?** Only as a lead to check. The range of the change does not "
                "contain zero and the band changes, so the direction is consistent under the model; the "
                "model explains about a third of the variation between wards, so check the ward in the field "
                "before you act on it.")
    else:
        st.warning(f"**Can you trust this move?** No. {why[0].upper() + why[1:]}, so the move is inside the "
                   "model's error and is not reliable. Change more, or another input, and look again.")
    st.caption(SIM_METHOD if data.path == "shipped" else
               f"Method: the model re-scores the {len(data.wards)} wards of {data.year} with this ward's "
               "inputs changed; the other wards are unchanged, so this is a model-based what-if, not a "
               "forecast.")
    if split.empty:
        st.caption("Nothing changed yet: choose inputs above and move their sliders.")
        return
    coef = pd.Series(np.ravel(final["pipeline"].named_steps["model"].coef_), index=list(final["features"]))
    expected = expected_sign(wi, dictionary)
    rows = []
    for f in sorted(split.index, key=lambda g: (wi.reasons[g] != "set on this page", g not in options, g)):
        rows.append({
            "Input": display_label(f, dictionary),
            "Unit": display_unit(f, dictionary),
            "This ward": fmt_display(f, to_display(f, wi.x_orig[f]), dictionary),
            "What-if": fmt_display(f, to_display(f, wi.x_mod[f]), dictionary),
            "How it changed": wi.reasons[f],
            "Associated change in predicted WQS": float(split[f]),
            "Note": whatif_note(f, wi.reasons[f], float(split[f]), expected, int(dictionary.at[f, "direction"]),
                                float(coef[f])),
            "feature": f,
        })
    driver = split.abs().idxmax()
    if wi.reasons[driver].startswith("follows") and np.sign(split[driver]) == np.sign(summary["change"]):
        st.warning(f"Most of this change comes from the linked input \"{display_label(driver, dictionary)}\", "
                   "not from the input you set: it reflects how correlated inputs move together in the data, "
                   "not an expected effect of the change.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, key="sim_table",
                 column_order=["Input", "Unit", "This ward", "What-if", "Associated change in predicted WQS",
                               "How it changed", "Note"],
                 column_config={"Associated change in predicted WQS":
                                st.column_config.NumberColumn(format="%+.4f")})
    st.caption("The per-input amounts add up exactly to the change above (the final model is linear). These "
               "are associations in the data, not effects of an intervention.")


def sim_input_controls(data: Data, ward: int) -> dict[str, float]:
    """The what-if inputs of the Simulate rank page: the same rules as What-if, with its own widget keys."""
    dictionary = data.dictionary
    options = whatif_options(dictionary)
    chosen = st.multiselect(
        "Inputs to change (service and infrastructure measures only)", options, key="sim_features",
        format_func=lambda f: f"{display_label(f, dictionary)} · {dictionary.at[f, 'domain']}",
        help="Census composition, assets and demographics are context variables and cannot be changed here.")
    x = data.X.loc[ward]
    settings: dict[str, float] = {}
    if chosen and st.button("Reset the sliders to this ward's values", key=f"sim_reset_{ward}"):
        for f in chosen:
            st.session_state.pop(f"sim_{ward}_{f}", None)
        st.rerun()
    for f in chosen:
        values = to_display(f, data.X[f].to_numpy())
        lo, hi, current = float(values.min()), float(values.max()), float(to_display(f, x[f]))
        unit = display_unit(f, dictionary)
        if unit.startswith("%"):
            step, fmt = 0.1, "%.1f"
        elif unit == "routes":
            step, fmt = 1.0, "%.0f"
        else:
            step = 10.0 ** math.floor(math.log10((hi - lo) / 200.0))
            fmt = f"%.{max(0, -int(math.floor(math.log10(step))))}f"
        label = display_label(f, dictionary)
        if unit.lower() not in label.lower():
            label = f"{label} ({unit})"
        new = st.slider(label, min_value=lo, max_value=hi, value=current, step=step, format=fmt,
                        key=f"sim_{ward}_{f}",
                        help=f"Range observed across the {len(data.X)} wards of this year: {fmt % lo} to "
                             f"{fmt % hi}. This ward: {fmt % current}.")
        settings[f] = x[f] if abs(new - current) < step / 2 else from_display(f, new)
    st.caption(f"Sliders are limited to the range observed across the {len(data.X)} wards of this year. "
               "Answers to one census question keep this ward's total: when you set one, the answers you did "
               "not set are re-scaled in proportion. Linked inputs follow (latrine subtotal; streetlights per "
               "1,000 residents; vehicles per tonne of waste).")
    return settings


def page_compare(data: Data, ward: int) -> None:
    st.header("Compare wards")
    zone = data.wards.at[ward, "zone"]
    peers = data.wards[(data.wards["zone"] == zone) & (data.wards.index != ward)].sort_values("rank_2013")
    default = [ward] + ([int(peers.index[0])] if len(peers) else [])
    chosen = st.multiselect("Wards (up to four)", list(data.wards.index), default=default, max_selections=4,
                            key=f"compare_{ward}", format_func=lambda w: f"{w} · {data.wards.at[w, 'ward_name']}")
    if not chosen:
        st.caption("Choose at least one ward.")
        return
    if not all(c in data.wards.columns for c in COMPONENT_LABELS):
        st.caption("This file has no front scores, so there is no component chart.")
    else:
        st.plotly_chart(components_figure(data, chosen), key="compare_chart", config={"displaylogo": False})
    t = data.wards
    head = {
        official_label(data): [f"{t.at[w, 'wqs_2013']:.2f}" for w in chosen],
        ("Band on the official 2013 score" if data.path == "shipped"
         else f"Band on the {data.year} score"): [str(data.bands_official[w]) for w in chosen],
        f"{rank_label(data)} (tie-aware)": [f"{rank_text(data, w)} ({data.bands_official[w]})" for w in chosen],
        "Zone": [t.at[w, "zone"] for w in chosen],
    }
    if data.path == "shipped":
        head["Databook rank 2013"] = [f"{databook_rank_text(data, w)} ({data.bands_official[w]})"
                                      for w in chosen]
    if has_model(data):
        others_model = t["pred_oof"]
        model_rank_cell = {}
        for w in chosen:
            rest = others_model.drop(w)
            rank_lo, rank_hi = model_rank_range(t.at[w, "pi80_lo"], t.at[w, "pi80_hi"], rest)
            model_rank_cell[w] = (f"{model_rank(t.at[w, 'pred_oof'], rest)} of {len(t)}, "
                                  f"{data.bands_model[w]} (fits {rank_lo} to {rank_hi})")
        head[oof_label(data)] = [f"{t.at[w, 'pred_oof']:.2f}" for w in chosen]
        head[f"{INTERVAL_LABEL} of the prediction"] = [interval_text(t.loc[w]) for w in chosen]
        head["Band on the model's prediction"] = [str(data.bands_model[w]) for w in chosen]
        head["Model rank of the prediction (range from its 80% interval)"] = [model_rank_cell[w]
                                                                            for w in chosen]
        head["Main material deficit (diagnostics)"] = [
            "none identified" if data.deficits.at[w, "main_deficit_domain"] == NO_DEFICIT
            else str(data.deficits.at[w, "main_deficit_domain"]) for w in chosen]
    names = [f"{w} · {t.at[w, 'ward_name']}" for w in chosen]
    rows = [{"Measure": k, "Unit": "", **dict(zip(names, v)), "City median": ""} for k, v in head.items()]
    if data.X.shape[1]:
        domains = ["Key indicators"] + list(dict.fromkeys(data.dictionary["domain"]))
        domain = st.selectbox("Inputs to compare", domains, key="compare_domain")
        feats = list(KEY_INDICATORS) if domain == "Key indicators" else \
            list(data.dictionary.index[data.dictionary["domain"] == domain])
        for f in feats:
            rows.append({"Measure": display_label(f, data.dictionary), "Unit": display_unit(f, data.dictionary),
                         **{n: fmt_display(f, to_display(f, data.X.at[w, f]), data.dictionary)
                            for n, w in zip(names, chosen)},
                         "City median": fmt_display(f, data.display_medians[f], data.dictionary)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, key="compare_table")
    if has_model(data) and any(int(t.at[w, "outer_zone"]) == 0 for w in chosen):
        st.caption(core_caveat(data))
    st.caption(f"Inputs in raw units (Census 2011 shares in % of households; BBMP inventories per resident of "
               "2011). Differences between wards are descriptive. A band is one of five groups of 20% of the "
               f"{len(data.wards)} wards, counted from the lowest score up; a model rank is shown only with its "
               "band and with the range of ranks that fits its 80% interval.")
    if data.path != "shipped":
        st.caption(f"This comparison shows {data.year}: scores are {data.label}. Model numbers come from the "
                   "saved 2013 weights.")


def page_rankings(data: Data, ward: int) -> None:
    st.header("Rankings: official WQS 2013" if data.path == "shipped"
              else f"Rankings: {data.year} score ({source_phrase(data)})")
    zones = ["All zones", *sorted(data.wards["zone"].unique())]
    zone = st.selectbox("Zone", zones, key="rank_zone")
    t = data.wards.reset_index()
    if zone != "All zones":
        t = t[t["zone"] == zone]
    t = t.sort_values(["rank_2013", "ward_no"])
    ties = data.wards.groupby("wqs_2013")["ward_name"].transform("size") - 1
    t["tied"] = t["ward_no"].map(ties)
    if data.path == "shipped":
        st.caption("Ranked by the official Janaagraha WQS 2013 only. 'Rank 2013' is tie-aware: wards with the "
                   "same published two-decimal score share the best rank; the Databook's own rank breaks those "
                   "ties. The out-of-fold predictions are shown with their 80% intervals for context and are "
                   "not ranked: the intervals are wider than the gaps between most neighbouring ranks.")
    else:
        st.caption(f"Ranked by the {data.year} score only ({data.label}). The rank is tie-aware: wards with "
                   "the same score share the best rank, so a band edge is never split. A rank is shown with "
                   "its band wherever a band is stated. The 2013 model predictions are shown for context and "
                   "are not ranked.")
    if (t["outer_zone"] == 0).any():
        wg = data.metrics["within_group"]["core"]
        st.caption(f"Among the {wg['n']} core wards the predictions do not separate better from worse wards "
                   f"(R² {wg['r2_around_group_mean']:.2f} around the core mean, Spearman {wg['spearman']:.2f}); "
                   "do not compare core wards by their predictions.")
    components = [c for c in COMPONENT_LABELS if c in t.columns]
    columns = ["rank_2013", "ward_no", "ward_name", "zone", "wqs_2013", *components]
    if data.path == "shipped":
        columns.insert(1, "rank_2013_databook")
    if has_model(data):
        columns += ["pred_oof", "pi80_lo", "pi80_hi"]
    elif "tied" in t.columns:
        columns.append("tied")
    table = t[columns].rename(columns={
        "rank_2013": "Rank 2013" if data.path == "shipped" else f"Rank, {data.year}",
        "rank_2013_databook": "Databook rank 2013", "tied": "Tied with",
        "ward_no": "Ward", "ward_name": "Name",
        "zone": "Zone", "wqs_2013": official_label(data), **COMPONENT_LABELS,
        "pred_oof": oof_label(data), "pi80_lo": "80% interval, low", "pi80_hi": "80% interval, high"})
    fmt2 = st.column_config.NumberColumn(format="%.2f")
    numeric = [official_label(data)] + [COMPONENT_LABELS[c] for c in components]
    numeric += [oof_label(data), "80% interval, low", "80% interval, high"]
    st.dataframe(table, hide_index=True, key="ranking_table",
                 column_config={c: fmt2 for c in numeric})
    if has_model(data):
        st.plotly_chart(ranking_figure(t), key="ranking_chart", config={"displaylogo": False})


def _ols(X: np.ndarray, y: np.ndarray) -> dict:
    """Least squares fit of y on X with a free intercept; returns the weights and the fit measures."""
    A = np.column_stack([np.ones(len(X)), X])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"intercept": float(coef[0]), "weights": [float(c) for c in coef[1:]],
            "r2": 1.0 - ss_res / ss_tot, "resid_sd": float(np.sqrt(ss_res / (len(y) - len(coef)))),
            "mad": float(np.abs(y - pred).mean())}


def band_evidence(check: dict) -> str:
    """Why a band and not a rank: how far wards moved between the 2010 and 2013 rounds (from the files)."""
    r = check["rounds"]
    return (f"Between the official 2010 and 2013 rounds the order is not stable: the median ward moved "
            f"{r['median_shift']:.0f} places, {r['share_gt20']:.0%} of wards moved more than 20 places, the "
            f"rank correlation was {r['spearman']:.2f}, and {r['worst_kept']} of the {r['worst_n']} wards in "
            f"the bottom-fifth band of 2013 were also in that band in 2010. With five bands a ward "
            f"stayed in the same band {r['same_band']:.0%} of the time and within one band "
            f"{r['within_one']:.0%} of the time, so a band is what these data support and a single rank is "
            "not.")


@st.cache_data(show_spinner=False)
def _load_scoring_check(stamps: tuple[int, ...]) -> dict:  # stamps only key the cache
    """Fit the overall score on the five front scores in the shipped files, for 2013 and for 2010."""
    fronts = [FRONT_COLUMNS[label] for label in FRONT_LABELS]
    wards = pd.read_csv(WARDS_CSV)
    missing = [c for c in ("wqs_2013", *fronts) if c not in wards.columns]
    if missing:
        raise ArtefactError(f"{C.rel(WARDS_CSV)} lacks {missing}")
    fit13 = _ols(wards[fronts].to_numpy(float), wards["wqs_2013"].to_numpy(float))
    databook = pd.read_csv(C.DATABOOK)
    fronts10 = [c.replace("2013", "2010") for c in fronts]
    missing = [c for c in ("wqs_2013", "wqs_2010", *fronts, *fronts10) if c not in databook.columns]
    if missing:
        raise ArtefactError(f"{C.rel(C.DATABOOK)} lacks {missing}")
    gap = (databook[fronts].mean(axis=1) - databook["wqs_2013"]).abs()
    fit10 = _ols(databook[fronts10].to_numpy(float), databook["wqs_2010"].to_numpy(float))
    # How stable the ORDER is between the two rounds: the evidence for a band instead of a rank.
    shift = (databook["wqs_2010_rank"] - databook["wqs_2013_rank"]).abs()
    b13 = band_positions(databook["wqs_2013"])
    b10 = band_positions(databook["wqs_2010"])
    gap_bands = (b13.map(band_index) - b10.map(band_index)).abs()
    worst13 = set(databook["ward no"][b13 == BAND_LABELS[0]])
    worst10 = set(databook["ward no"][b10 == BAND_LABELS[0]])
    rounds = {"median_shift": float(shift.median()), "share_gt20": float((shift > 20).mean()),
              "spearman": float(databook["wqs_2013"].corr(databook["wqs_2010"], method="spearman")),
              "worst_n": len(worst13), "worst_kept": len(worst13 & worst10),
              "same_band": float((gap_bands == 0).mean()), "within_one": float((gap_bands <= 1).mean())}
    return {"n_wards": len(wards), "fit13": fit13, "n_databook": len(databook),
            "max_gap": float(gap.max()), "mean_gap": float(gap.mean()),
            "beyond": int((gap > 0.006 + 1e-9).sum()), "fit10": fit10, "rounds": rounds}


def scoring_check() -> dict:
    """The check of the scoring rule and the between-rounds evidence, cached on the two files' stamps."""
    return _load_scoring_check((_stamp(WARDS_CSV), _stamp(C.DATABOOK)))


def page_scoring_rule(data: Data, ward: int) -> None:
    """The official scoring rule, the check that it holds, and what it means for the model."""
    st.header("Scoring rule: the 2013 score is the average of the five fronts")
    if data.path != "shipped":
        st.info(f"Showing {data.year}: scores {data.label}. This page explains the fixed 2013 scoring rule.")
    st.markdown(
        "**The rule.** The overall Ward Quality Score of 2013 is the plain average of the five front "
        "scores: Water, Environment, Sanitation, Mobility and Amenities. Each front is scored 0-10, so "
        "the overall score is too.")
    st.markdown("> *The WQS 2013 was calculated by taking an average of its performance across all 5 "
                "categories.* -- Janaagraha, Ward Quality Score Databook 2013")
    try:
        check = scoring_check()
    except (ArtefactError, FileNotFoundError, ValueError) as err:
        st.error(f"The check cannot run: {err}")
        return

    st.subheader("Check 1: fit the score on the five fronts (this project's data)")
    fit = check["fit13"]
    st.caption(f"`data/processed/wards.csv`, all {check['n_wards']} wards: least squares fit of the overall "
               "score on the five front scores and a free constant. Under the rule the five weights are "
               "0.200 each and the fit is exact.")
    table = pd.DataFrame({"Front": list(FRONT_LABELS),
                          "Fitted weight": fit["weights"],
                          "Share of the official score": [1.0 / len(FRONT_LABELS)] * len(FRONT_LABELS)})
    st.dataframe(table, hide_index=True, key="rule_weights",
                 column_config={"Fitted weight": st.column_config.NumberColumn(format="%.4f"),
                                "Share of the official score": st.column_config.NumberColumn(format="%.3f")})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Largest distance from 0.200", f"{max(abs(w - 0.2) for w in fit['weights']):.4f}", border=True)
    m2.metric("R² of the fit", f"{fit['r2']:.4f}", border=True,
              help="1.000 means the five fronts explain the overall score exactly.")
    m3.metric("Residual SD", f"{fit['resid_sd']:.4f}", border=True)
    m4.metric("Mean absolute gap", f"{fit['mad']:.4f}", border=True)
    st.caption(f"The constant is {fit['intercept']:+.4f}. The small differences from 0.200 are the rounding "
               "of the published front scores, not a weighting of the fronts.")

    st.subheader("Check 2: the Databook's own table")
    st.markdown(
        f"From the Databook table 'Ward score by categories' ({check['n_databook']} wards in "
        f"`data/reference/wqs2013_databook_categories.csv`), the mean of the five published front scores "
        f"stays within {check['max_gap']:.3f} of the published overall score for every ward; the mean gap "
        f"is {check['mean_gap']:.3f}, which is the rounding of two-decimal scores. Wards that differ by more "
        f"than 0.006: {check['beyond']}.")

    w10 = check["fit10"]["weights"]
    st.subheader("The 2010 round used different weights")
    st.markdown(
        "The same fit on the five 2010 front scores gives weights "
        + ", ".join(f"{label} {w:.3f}" for label, w in zip(FRONT_LABELS, w10))
        + f" (R² {check['fit10']['r2']:.3f}), not five equal shares. **So the rule is not the same across "
        "years**: the 2013 score is an equal-weight average, the 2010 score is not.")

    st.subheader("Why a band, not a rank")
    st.markdown(band_evidence(check) + " There are five bands of 20% of the 198 wards, counted from the "
                "lowest score up, and a tie is never split across a band edge. So the dashboard reports a "
                "ward's band, and an exact model rank only next to its band and with the range of ranks "
                "that fits its 80% interval.")

    st.subheader("What this means for the model")
    st.markdown(
        "The dashboard does not let the model invent weights. The model estimates the score from the 105 "
        "indicator inputs, never from the five fronts, so every prediction, diagnostic and what-if on this "
        "dashboard is the model's own estimate of the score. Where the five front scores exist, the total "
        "is the official average, as checked above. The model and its results are unchanged by this page.")
    st.caption("Every number on this page is computed from the files named above when the page opens; none "
               "is typed in. Sources: `data/processed/wards.csv`, "
               "`data/reference/wqs2013_databook_categories.csv`, and the Databook itself.")


def page_about(data: Data, ward: int) -> None:
    if data.path != "shipped":
        st.header("About this dashboard")
        st.info(f"Showing {data.year}: scores {data.label}. This page describes the frozen 2013 file and the "
                "model shipped with the repository.")
        return
    m = data.metrics
    rc, lz, iv, bl = m["random_cv"], m["lozo"], m["intervals"], m["baselines"]
    st.header("About this dashboard")
    st.markdown(
        "This dashboard shows the **official Janaagraha Ward Quality Score (WQS) 2013** of Bengaluru's 198 "
        "BBMP wards (2009-2022 delimitation) next to what census and municipal data predict, how the "
        "prediction breaks down by domain, and how it moves with the inputs. Every number is read from "
        "the project's result files; nothing is re-estimated here.")
    st.subheader("How well census data predict the score")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cross-validated R²", f"{rc['r2_mean']:.2f}", border=True,
              help=f"Pooled out-of-fold R², repeated 5-fold cross-validation, {rc['n_repeats']} repeats.")
    c2.metric("RMSE (WQS points)", f"{rc['rmse']:.2f}", border=True)
    c3.metric("Spearman rank correlation", f"{rc['spearman']:.2f}", border=True)
    c4.metric("Leave-one-zone-out R²", f"{lz['r2_mean']:.2f}", border=True,
              help="Each of the eight zones predicted by a model fitted on the other seven.")
    st.markdown(
        f"- Final model: **{m['final_model_label']}** on {m['n_features']} inputs, {m['n_wards']} wards; "
        f"{m['final_model_declared']}.\n"
        f"- R² {rc['r2_mean']:.2f} (95% CI {rc['r2_ci95'][0]:.2f} to {rc['r2_ci95'][1]:.2f}): the data account "
        f"for about {rc['r2_mean']:.0%} of the variation of the official score between wards. Of the bottom "
        f"20% of wards, "
        f"{rc['bottom20_precision']:.0%} are predicted in the bottom 20%.\n"
        f"- Simple baselines: population growth alone R² {bl['growth_ols']:.2f}; core or outer zone alone "
        f"{bl['core_outer']:.2f}; the city mean {bl['null']:.2f}.\n"
        f"- {iv['level']:.0%} prediction intervals ({iv['method']}) contained the official score in "
        f"{iv['coverage']:.1%} of cases on average over the {rc['n_repeats']} repeats; the intervals shown in "
        f"this dashboard, whose bounds are averaged over the repeats, contain it for "
        f"{iv['coverage_shown_intervals']:.1%} of wards. Mean width {iv['mean_width']:.2f} WQS points. "
        f"Coverage is uneven: {iv['conditional_coverage']['by_observed_quintile']['Q1_lowest']:.0%} for the 40 "
        f"lowest-scoring and {iv['conditional_coverage']['by_observed_quintile']['Q5_highest']:.0%} for the 40 "
        "highest-scoring wards.\n"
        f"- The 95% CI above resamples wards and treats them as independent, so it is somewhat too narrow; "
        f"resampling whole {plural(rc['r2_ci95_cluster']['unit'])} gives {rc['r2_ci95_cluster']['ci95'][0]:.2f} to "
        f"{rc['r2_ci95_cluster']['ci95'][1]:.2f}. For leave-one-zone-out, resampling the "
        f"{lz['r2_ci95_cluster']['n_clusters']} zones gives {lz['r2_ci95_cluster']['ci95'][0]:.2f} to "
        f"{lz['r2_ci95_cluster']['ci95'][1]:.2f}.\n"
        f"- Validation: {m['cv']}")
    st.markdown("**All learners compared on the same folds** (R², random cross-validation)")
    tests = m.get("tests_vs_final_model", {})
    comp = pd.DataFrame([{
        "Model": M.MODEL_LABELS.get(name, name) + (" (final)" if name == m["final_model"] else ""),
        "R²": v["r2_mean"], "95% CI": f"{v['r2_ci95'][0]:.2f} to {v['r2_ci95'][1]:.2f}",
        "Holm-adjusted p vs final": fmt_p(tests[name]["p_holm"]) if name in tests else "",
    } for name, v in m["models_random_cv_r2"].items()])
    st.dataframe(comp, hide_index=True, key="model_table",
                 column_config={"R²": st.column_config.NumberColumn(format="%.3f")})
    differ = [M.MODEL_LABELS.get(k, k) for k, v in tests.items() if v["p_holm"] < 0.05]
    st.caption(f"The final model was chosen before this comparison. Paired corrected t-tests (Holm-adjusted): "
               f"only {', '.join(differ) if differ else 'no model'} differ{'s' if len(differ) == 1 else ''} "
               "from it at the 5% level. An earlier draft of this project reported a much higher accuracy; "
               "that figure came from data leakage (synthetic copies of test wards in the training data) and is "
               "withdrawn (see docs/LEAKAGE.md).")

    st.subheader("Data sources and licences")
    st.markdown(
        "- **Target:** Janaagraha Centre for Citizenship and Democracy, *Ward Quality Score Databook 2013* "
        "(survey 2012-13): overall score and five components, 0-10.\n"
        "- **Household access, housing, assets:** Census of India 2011, Houselisting and Housing Census ward "
        "tables (% of households); population: Census 2011 (via OpenCity, listed there as 'Other (Public Domain)'; see data/LICENCES.md).\n"
        "- **Household count and workers:** MoHUA Smart Cities Mission, City Profile: Bengaluru "
        "(data.gov.in, Government Open Data License - India).\n"
        "- **Infrastructure:** BBMP and BMTC inventories via OpenCity (data.opencity.in; roads, streetlights, "
        "parks, playgrounds, lakes, bus stops, schools, public goods; undated, after 2013; site terms apply "
        "where no licence is stated).\n"
        "- **Solid waste:** MoHUA Smart Cities Mission, Solid Waste Management: Bengaluru, 1 January 2019 "
        "(data.gov.in, GODL-India).\n"
        f"- **Map:** {MAP_ATTRIBUTION.split('. ')[0]}.\n"
        "- **Zones and constituencies:** Wikipedia contributors, *List of wards in Bangalore (2009-2023)*, "
        "revision 1355889024 (CC BY-SA 4.0), checked against the Databook.\n\n"
        "Details, checksums and the columns that are excluded (and why) are in docs/DATA.md.")

    wg = m["within_group"]
    st.subheader("Limitations")
    st.markdown(
        "- **Associations, not causes.** The model links the score to census and municipal data across "
        "wards; it cannot say what an intervention would change.\n"
        f"- **About {rc['r2_mean']:.0%} of the variation is predicted.** Individual predictions are uncertain "
        f"(80% intervals about {iv['mean_width']:.1f} points wide), so they are never ranked.\n"
        f"- **No skill within the core.** Among the {wg['core']['n']} core wards the predictions do not separate "
        f"better from worse wards (R² {wg['core']['r2_around_group_mean']:.2f} around the core mean, Spearman "
        f"{wg['core']['spearman']:.2f}); among the {wg['outer']['n']} outer wards they do better (R² "
        f"{wg['outer']['r2_around_group_mean']:.2f}). Most of the predictive signal is the step between the core "
        "and the outer zones, and the core/outer split itself is uncertain for a few wards (see docs/DATA.md).\n"
        "- **Timing.** The census inputs describe 2010-11 and the score 2012-13; the municipal inventories are "
        "undated and post-date the survey, and the solid-waste tables date from 2019.\n"
        "- **Boundaries.** Results apply to the 198 wards of 2009-2022, not to the later delimitations.\n"
        "- **Ward averages.** Ward-level shares say nothing about individual households.\n"
        "- **Not used:** caste and tribe population shares (not service measures), the 2025 water data "
        "(post-date the target; corrupted join), an identifier-like hospital column, and mislabelled labour "
        "columns. A sequence-modelling analysis was dropped because wards have no time order.")

    st.subheader("Citation")
    st.markdown(f"Accompanying paper: *{PAPER_TITLE}* (manuscript). Code, data and documentation: this "
                "repository (README.md, docs/).")
    sw = m.get("software", {})
    st.caption("Generated by: " + m.get("generated_by", "") + ". Software: "
               + ", ".join(f"{k} {v}" for k, v in sw.items()) + ".")


PAGE_FUNCTIONS: dict[str, Callable[[Data, int], None]] = {
    "Overview": page_overview, "Maps": page_maps, "Simulate rank": page_simulate,
    "New year, same city": page_new_year, "Map": page_map, "Ward profile": page_profile,
    "Diagnostics": page_diagnostics, "What-if": page_whatif,
    "Compare wards": page_compare, "Rankings": page_rankings,
    "Ward recommendation": page_recommendation, "Scoring rule": page_scoring_rule,
    "About": page_about, "Technical view": page_technical,
}


# --------------------------------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=":material/location_city:", layout="wide")
    try:
        shipped = load_data()
    except (ArtefactError, FileNotFoundError, ValueError) as err:
        st.title(APP_TITLE)
        st.error(f"The dashboard cannot start: {err}")
        st.stop()
    # An uploaded year lives in this session only (st.session_state); nothing is written to disk.
    store = uploaded_years()
    options = ["2013 official", *list(store)]
    pending = st.session_state.pop("pending_year_view", None)
    if pending in options:
        st.session_state["year_view"] = pending
    if st.session_state.get("year_view") not in options:
        st.session_state["year_view"] = "2013 official"
    with st.sidebar:
        st.title(APP_TITLE)
        view = st.selectbox("Year", options, key="year_view",
                            help="2013 official is always the shipped view. Uploaded years live in this "
                                 "session only; switching back restores the 2013 view exactly.")
        data = shipped if view == "2013 official" else store[view]
        if data.path != "shipped":
            st.caption(f"Showing {data.year}: scores {data.label}. The 2013 official view is unchanged.")
        ward = st.selectbox(
            "Ward", list(data.wards.index), key="ward" if data.path == "shipped" else "ward_uploaded",
            format_func=lambda w: f"{w} · {data.wards.at[w, 'ward_name']} ({data.wards.at[w, 'zone']})")
        page = st.radio("Page", PAGES, key="page")
        if data.path == "shipped":
            rc = data.metrics["random_cv"]
            st.caption(f"Official score: Janaagraha WQS 2013. Model: {data.metrics['final_model_label'].lower()}, "
                       f"cross-validated R² {rc['r2_mean']:.2f} (95% CI {rc['r2_ci95'][0]:.2f} to "
                       f"{rc['r2_ci95'][1]:.2f}). Associations, not causes.")
        else:
            st.caption(f"Every number on these pages is for {data.year} (scores {data.label}); the 2013 model "
                       "weights are used unchanged. A reload returns to 2013 official.")
    if data.path != "shipped":
        st.info(f"Showing {data.year}: scores {data.label}. The 2013 official view is unchanged; switch back "
                "with the Year box in the sidebar.")
    PAGE_FUNCTIONS[page](data, int(ward))


if __name__ == "__main__":
    main()
