"""
Predict the 2013 Ward Quality Score (WQS) of wards from their inputs with the saved final model.

The tool reads a CSV with one row per ward (or per scenario), works out whether the columns are
raw census/municipal inputs or engineered model features, checks every value and writes, for every
row, the predicted WQS, a CV+ prediction interval (80% by default) and flags for extrapolation.

Input formats (detected from the column names and stated in the output; force with --format)
  raw       the raw columns used by the model, named as in data/raw/cleaned_dataset.csv (Census 2011
            shares in % of households, counts, areas), plus ``pop2001`` (Census 2001 population of the
            same ward area, needed for the 2001-2011 growth feature). For the 198 BBMP wards,
            --pop2001-from-ward-layer takes pop2001 from data/raw/BBMP_oldWards.geojson by ward
            number. Template: templates/input_template_raw.csv
  features  the 105 engineered features of data/reference/feature_dictionary.csv, in their units.
            Template: templates/input_template_features.csv

Optional identifier columns (passed through to the output): id, ward_no, ward no, ward_name, name.
Every other column that is not a model input is ignored and listed on screen. Column names are
matched ignoring case and repeated white space.

Validation (the tool never fills, clips, imputes or guesses a value; any problem stops it with a
message that lists every offending column and row)
  * a data row has a different number of fields than the header (a stray value would shift columns);
  * a required column is missing;
  * a value is empty, missing or not a number, or is infinite;
  * a share is outside 0-100 %, a count is negative, population/households/ward area/road length/
    waste quantity are not positive, workers exceed the population, males + females differ from
    the population by more than 0.5 %;
  * the shares of one census question add up to more than 100 % (+0.5 rounding tolerance), or the
    shares of a question whose answers cover every household add up to less than 90 % (shares given
    as fractions instead of %, or a missing answer);
  * an engineered feature is outside its valid range (see wardq.features.validate_features), or,
    in feature format, derived features contradict each other (log_density = log_pop - log_area,
    streetlights per 1,000 residents, vehicles per tonne, latrine subtotal).

Flags (the row is still predicted)
  * extrapolation: features outside the range observed in the 198 training wards (count and list);
  * shares of a census question whose total lies outside the totals observed in training;
  * a prediction or interval outside the 0-10 WQS scale;
  * a row identical to a training ward (its prediction is an in-sample fit; the honest out-of-fold
    prediction of that ward is in results/ward_table.csv).
  Repeated ward identifiers are allowed (scenarios) and are reported on screen.

Usage (from the repository root)
  python tools/predict_from_inputs.py --input templates/input_template_features.csv --output predictions.csv
  python tools/predict_from_inputs.py --input my_wards_raw.csv --output out.csv --level 0.8
  python tools/predict_from_inputs.py --write-templates

Predictions are associations learned from 198 wards (cross-validated R2 about 0.34); they are not
causal effects. See docs/PREDICT.md.
"""
import sys, pathlib  # noqa: E401
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wardq import features as F  # noqa: E402
from wardq.config import MODEL_CARD_PATH, PI_LEVEL, TARGET, rel  # noqa: E402
from wardq.models import FinalModelError, load_final_model  # noqa: E402

FORMAT_RAW = "raw"
FORMAT_FEATURES = "features"
FORMAT_LABELS = {FORMAT_RAW: "raw census/municipal columns", FORMAT_FEATURES: "engineered model features"}

TEMPLATES_DIR = ROOT / "templates"
TEMPLATE_PATHS = {FORMAT_RAW: TEMPLATES_DIR / "input_template_raw.csv",
                  FORMAT_FEATURES: TEMPLATES_DIR / "input_template_features.csv"}
TEMPLATE_EXAMPLE_WARD = 1           # the example row of both templates (a real training ward)
TEMPLATE_ID_COLUMNS = ("ward_no", "ward_name")

ID_COLUMNS = ("id", "ward_no", "ward no", "ward_name", "name")
WARD_NUMBER_COLUMNS = ("ward_no", "ward no")
TARGET_COLUMNS = ("score", TARGET, "wqs")
MISSING_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none", "-"})
LEVEL_MIN, LEVEL_MAX = 0.50, 0.99
SHARE_SUM_TOLERANCE = 0.5           # percentage points (published shares are rounded to 0.1)
SEX_SUM_TOLERANCE = 0.005           # |males + females - population| / population
MATCH_RTOL = 1e-6                   # "identical to a training ward": every feature within 1e-6 (relative)
MAX_EXAMPLES = 3                    # example rows shown per column in error messages
OUTPUT_DECIMALS = 4

RAW_POSITIVE = ("pop", "male", "female", "hh", "area", "road", "waste")
# Census questions whose answers cover every household (their shares add up to 100% in every training
# ward): a total far below 100% means shares given as fractions, or a missing answer.
COMPLETE_QUESTIONS = ("water_source", "water_location", "latrine", "bathing", "drainage", "housing_condition",
                      "tenure", "household_size", "cooking_fuel", "lighting", "kitchen", "structure")
COMPLETE_MIN_TOTAL = 90.0           # % of households
IDENTITY_RTOL = 1e-6                # derived features must agree with the features they are derived from
LATRINE_SUBTOTAL_TOL = 0.5          # percentage points (published shares are rounded to 0.1)
LATRINE_TYPES = ("lat_flush_sewer", "lat_flush_septic", "lat_flush_other", "lat_pit_slab", "lat_pit_open",
                 "nightsoil_open_drain", "nightsoil_human", "nightsoil_animal")
WQS_SCALE = (0.0, 10.0)
OUTPUT_COLUMNS = ["row", "input_format", "pred_wqs", "pi_lo", "pi_hi", "pi_level", "extrapolation",
                  "n_features_outside_range", "features_outside_range", "share_groups_outside_range",
                  "training_ward_match", "flag"]


class InputError(ValueError):
    """The input file cannot be used as given (the message says what to change)."""


def norm(name: str) -> str:
    """Column-name key: case-folded, white space collapsed to single spaces."""
    return " ".join(str(name).split()).casefold()


# --------------------------------------------------------------------------------------------------
# Expected columns
# --------------------------------------------------------------------------------------------------
def expected_columns(fmt: str) -> list[str]:
    """Required input columns of a format, in template order (raw names are the original names)."""
    if fmt == FORMAT_RAW:
        return F.required_raw_columns()
    if fmt == FORMAT_FEATURES:
        return F.feature_names()
    raise ValueError(f"unknown format '{fmt}'")


def _key_map(columns: list[str]) -> dict[str, str]:
    """{normalised key: name}; raises if two names collide after normalisation."""
    out: dict[str, str] = {}
    for c in columns:
        k = norm(c)
        if k in out:
            raise RuntimeError(f"column names '{out[k]}' and '{c}' collide after normalisation")
        out[k] = c
    return out


def raw_display_name(raw: str) -> str:
    """Single-line form of a raw column name (as written in the raw template)."""
    return " ".join(raw.split())


# --------------------------------------------------------------------------------------------------
# Reading and format detection
# --------------------------------------------------------------------------------------------------
def read_input(path: Path) -> pd.DataFrame:
    """The input CSV as strings (no type guessing, no NA conversion). Raises InputError."""
    path = Path(path)
    if not path.is_file():
        raise InputError(f"input file not found: {path}")
    try:
        # Every row must have as many fields as the header: with one extra field pandas would silently
        # take the first one as the index and shift every value one column to the left.
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
        if rows:
            bad = [i for i, r in enumerate(rows[1:], 1) if len(r) != len(rows[0]) and any(x.strip() for x in r)]
            if bad:
                raise InputError(f"data rows {bad[:10]}{' ...' if len(bad) > 10 else ''} have a different number "
                                 f"of fields than the header ({len(rows[0])}); remove stray values or add a header "
                                 "for them")
        # The header is read on its own first, because pandas would silently rename duplicated names.
        header = pd.read_csv(path, header=None, nrows=1, dtype=str, keep_default_na=False,
                             encoding="utf-8-sig").iloc[0].tolist()
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", index_col=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, csv.Error) as exc:
        raise InputError(f"cannot read {path} as a comma-separated UTF-8 file with one header row: {exc}") from exc
    keys = [norm(c) for c in header]
    empty = [i + 1 for i, k in enumerate(keys) if k == ""]
    if empty:
        raise InputError(f"column(s) {empty} (counting from 1) have an empty header; name or delete them")
    dup = sorted({c for c, k in zip(header, keys) if keys.count(k) > 1})
    if dup:
        raise InputError(f"duplicated column names (ignoring case and spaces): {dup}")
    if df.empty:
        raise InputError(f"{path} has a header but no data rows")
    if list(df.columns) != header:
        raise InputError(f"cannot read the header of {path} unambiguously; check the column names")
    return df


def detect_format(columns: list[str], forced: str | None = None) -> tuple[str, str]:
    """(format, explanation). ``forced`` = 'raw' / 'features' skips detection."""
    keys = {norm(c) for c in columns}
    found = {fmt: len(keys & set(_key_map(expected_columns(fmt)))) for fmt in (FORMAT_RAW, FORMAT_FEATURES)}
    n_exp = {fmt: len(expected_columns(fmt)) for fmt in found}
    if forced is not None:
        if forced not in FORMAT_LABELS:
            raise InputError(f"--format must be 'raw', 'features' or 'auto', not '{forced}'")
        return forced, f"set by --format ({found[forced]} of {n_exp[forced]} columns found)"
    if found[FORMAT_RAW] and found[FORMAT_FEATURES]:
        raise InputError(f"the input mixes raw columns ({found[FORMAT_RAW]} found) and engineered feature "
                         f"columns ({found[FORMAT_FEATURES]} found); remove one kind or choose with "
                         "--format raw / --format features")
    for fmt in (FORMAT_FEATURES, FORMAT_RAW):
        if found[fmt]:
            return fmt, f"auto-detected: {found[fmt]} of {n_exp[fmt]} {FORMAT_LABELS[fmt]} found"
    shown = ", ".join(repr(c) for c in columns[:5])
    raise InputError(f"could not recognise the input format: none of the {n_exp[FORMAT_FEATURES]} feature "
                     f"columns and none of the {n_exp[FORMAT_RAW]} raw columns were found (first columns: "
                     f"{shown}). The file must be comma-separated with one header row; start from "
                     f"{rel(TEMPLATE_PATHS[FORMAT_FEATURES])} or {rel(TEMPLATE_PATHS[FORMAT_RAW])}.")


# --------------------------------------------------------------------------------------------------
# Strict numeric parsing
# --------------------------------------------------------------------------------------------------
def _to_float(text: str) -> float | None:
    """Exact float of a numeric string, or None if it is not a plain number."""
    if "_" in text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _examples(items: list[tuple[int, str]]) -> str:
    shown = ", ".join(f"row {r}: {v!r}" for r, v in items[:MAX_EXAMPLES])
    more = f", ... ({len(items)} rows)" if len(items) > MAX_EXAMPLES else ""
    return shown + more


def parse_numeric(df: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """
    Float matrix of ``columns`` ({output name: input column}); index = data row number (1-based).
    Raises InputError listing every empty/missing, non-numeric or infinite value.
    """
    missing: dict[str, list] = {}
    non_numeric: dict[str, list] = {}
    non_finite: dict[str, list] = {}
    out = {}
    for name, src in columns.items():
        vals = np.empty(len(df), dtype=float)
        for i, raw in enumerate(df[src].tolist()):
            text = str(raw).strip()
            row = i + 1
            if text.casefold() in MISSING_TOKENS:
                missing.setdefault(src, []).append((row, raw))
                vals[i] = np.nan
                continue
            v = _to_float(text)
            if v is None:
                non_numeric.setdefault(src, []).append((row, raw))
                vals[i] = np.nan
            elif not math.isfinite(v):
                non_finite.setdefault(src, []).append((row, raw))
                vals[i] = np.nan
            else:
                vals[i] = v
        out[name] = vals
    problems = []
    if missing:
        problems.append(f"empty or missing values in {len(missing)} column(s) -- the tool never fills missing "
                        "values, supply every value: "
                        + "; ".join(f"'{c}' ({_examples(v)})" for c, v in missing.items()))
    if non_numeric:
        problems.append(f"non-numeric values in {len(non_numeric)} column(s) -- use plain numbers such as 12.5 "
                        "(no %, units or thousands separators): "
                        + "; ".join(f"'{c}' ({_examples(v)})" for c, v in non_numeric.items()))
    if non_finite:
        problems.append(f"infinite values in {len(non_finite)} column(s): "
                        + "; ".join(f"'{c}' ({_examples(v)})" for c, v in non_finite.items()))
    if problems:
        raise InputError("invalid input values (rows count data rows from 1; the header is not counted): "
                         + " | ".join(problems))
    return pd.DataFrame(out, index=pd.RangeIndex(1, len(df) + 1, name="row"))


# --------------------------------------------------------------------------------------------------
# Raw-format checks and conversion
# --------------------------------------------------------------------------------------------------
def _rows(mask) -> str:
    rows = [str(r) for r in np.flatnonzero(np.asarray(mask)) + 1]
    return ", ".join(rows[:10]) + (f", ... ({len(rows)} rows)" if len(rows) > 10 else "")


def check_raw_values(R: pd.DataFrame) -> None:
    """Range and consistency checks of raw inputs (original column names). Raises InputError."""
    problems = []
    shares = [F.SV + raw for _, raw, _ in F.HL]
    for c in shares:
        bad = (R[c] < 0) | (R[c] > 100)
        if bad.any():
            problems.append(f"'{raw_display_name(c)}' must be a share in 0-100 (% of households): "
                            f"rows {_rows(bad)}")
    positive = {F.RAW[k] for k in RAW_POSITIVE} | {F.POP2001}
    for c in list(F.RAW.values()) + [F.POP2001]:
        if c in positive:
            bad = R[c] <= 0
            if bad.any():
                problems.append(f"'{raw_display_name(c)}' must be positive: rows {_rows(bad)}")
        else:
            bad = R[c] < 0
            if bad.any():
                problems.append(f"'{raw_display_name(c)}' must not be negative: rows {_rows(bad)}")
    pop, male, female = R[F.RAW["pop"]], R[F.RAW["male"]], R[F.RAW["female"]]
    bad = (male + female - pop).abs() > SEX_SUM_TOLERANCE * pop
    if bad.any():
        problems.append(f"males + females must equal the population (within {SEX_SUM_TOLERANCE:.1%}): "
                        f"rows {_rows(bad)}")
    bad = R[F.RAW["workers"]] > pop
    if bad.any():
        problems.append(f"workers ('{raw_display_name(F.RAW['workers'])}') exceed the population: "
                        f"rows {_rows(bad)}")
    bad = R[F.RAW["hh"]] > pop
    if bad.any():
        problems.append(f"more households than residents: rows {_rows(bad)}")
    bad = R[F.RAW["lake_area"]] / 1e6 > R[F.RAW["area"]]
    if bad.any():
        problems.append(f"lake area (sq m) exceeds the ward area (sq km x 1e6): rows {_rows(bad)}")
    if problems:
        raise InputError("invalid raw input values: " + " | ".join(problems))


def raw_to_features(R: pd.DataFrame) -> pd.DataFrame:
    """Engineered features from validated raw inputs with the project's own rules (wardq.features)."""
    table = R.copy()
    table.insert(0, "ward_no", R.index.to_numpy())          # synthetic key = row number
    try:
        X = F.build_features(table)
    except ValueError as exc:
        raise InputError(f"the raw values give invalid features: {exc}") from exc
    X.index = R.index
    return X


def pop2001_from_ward_layer(ids: pd.DataFrame) -> np.ndarray:
    """Census 2001 population of BBMP wards 1-198 (2009-2022 delimitation) from the ward layer."""
    from wardq.data import load_geo
    cols = [c for c in ids.columns if norm(c) in WARD_NUMBER_COLUMNS]
    if not cols:
        raise InputError("--pop2001-from-ward-layer needs a ward number column ('ward_no' or 'ward no')")
    numbers = parse_numeric(ids, {c: c for c in cols})
    if len(cols) == 2 and not numbers[cols[0]].equals(numbers[cols[1]]):
        raise InputError("the columns 'ward_no' and 'ward no' disagree")
    w = numbers[cols[0]]
    geo = load_geo().set_index("ward_no")["pop2001"]
    bad = ~w.isin(geo.index.astype(float))
    if bad.any():
        raise InputError(f"--pop2001-from-ward-layer: '{cols[0]}' must be a BBMP ward number 1-{len(geo)} "
                         f"(2009-2022 delimitation): rows {_rows(bad.to_numpy())}")
    return geo.loc[w.astype(int)].to_numpy(dtype=float)


# --------------------------------------------------------------------------------------------------
# Preparing the feature matrix
# --------------------------------------------------------------------------------------------------
@dataclass
class PreparedInput:
    X: pd.DataFrame                  # engineered features, index = data row number (1-based)
    ids: pd.DataFrame                # identifier columns passed through to the output
    fmt: str
    detection: str
    ignored: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _missing_message(fmt: str, missing: list[str], n_expected: int) -> str:
    names = [raw_display_name(c) for c in missing] if fmt == FORMAT_RAW else missing
    msg = (f"the input ({FORMAT_LABELS[fmt]}) is missing {len(missing)} of the {n_expected} required "
           f"columns: {names}. Every column is required: the tool never fills missing inputs. "
           f"See {rel(TEMPLATE_PATHS[fmt])}.")
    if fmt == FORMAT_RAW and F.POP2001 in missing:
        msg += (" 'pop2001' is the Census 2001 population of the same ward area (for the growth feature); for "
                "the 198 BBMP wards add --pop2001-from-ward-layer to take it from data/raw/BBMP_oldWards.geojson.")
    return msg


def prepare_input(df: pd.DataFrame, fmt: str | None = None, pop2001_from_layer: bool = False) -> PreparedInput:
    """Detect the format, validate every value and return the engineered feature matrix."""
    fmt, detection = detect_format(list(df.columns), fmt)
    expected = expected_columns(fmt)
    by_key = {norm(c): c for c in df.columns}
    exp_keys = _key_map(expected)
    id_cols = [c for c in df.columns if norm(c) in ID_COLUMNS]
    ids = df[id_cols].copy()
    ids.index = pd.RangeIndex(1, len(df) + 1, name="row")
    notes = []

    need = dict(exp_keys)
    if fmt == FORMAT_RAW and pop2001_from_layer:
        if norm(F.POP2001) in by_key:
            raise InputError("the input already has a 'pop2001' column: drop it or drop --pop2001-from-ward-layer")
        need.pop(norm(F.POP2001))
        notes.append("pop2001 (Census 2001 population) taken from data/raw/BBMP_oldWards.geojson (POP_TOTAL) by "
                     "ward number, as requested with --pop2001-from-ward-layer")
    elif pop2001_from_layer:
        raise InputError("--pop2001-from-ward-layer applies to raw-format input only")
    missing = [name for k, name in need.items() if k not in by_key]
    if missing:
        raise InputError(_missing_message(fmt, missing, len(expected)))
    used = {by_key[k] for k in need}
    ignored = [c for c in df.columns if c not in used and c not in id_cols]
    observed = [c for c in ignored if norm(c) in TARGET_COLUMNS]
    if observed:
        notes.append(f"observed-score column(s) {observed} ignored: the tool neither uses nor evaluates observed "
                     "scores (honest out-of-fold accuracy is in results/metrics.json)")

    values = parse_numeric(df, {name: by_key[k] for k, name in need.items()})
    if fmt == FORMAT_RAW:
        if pop2001_from_layer:
            values[F.POP2001] = pop2001_from_ward_layer(ids)
        values = values[expected]
        check_raw_values(values)
        X = raw_to_features(values)
    else:
        X = values[expected]
        try:
            F.validate_features(X)
        except ValueError as exc:
            raise InputError(f"{exc} (the index is the data row number)") from exc
        check_feature_identities(X)
    check_share_totals(X, fmt)
    return PreparedInput(X=X, ids=ids, fmt=fmt, detection=detection, ignored=ignored, notes=notes)


# --------------------------------------------------------------------------------------------------
# Census questions whose shares must add up to at most 100 %
# --------------------------------------------------------------------------------------------------
def share_groups() -> dict[str, list[str]]:
    """{census question id: features} for questions with at least two features in the model."""
    d = F.load_feature_dictionary()
    d = d[d["compositional_group"] != ""]
    groups = {g: list(sub["feature"]) for g, sub in d.groupby("compositional_group", sort=True)}
    return {g: f for g, f in groups.items() if len(f) >= 2}


def _user_names(features: list[str], fmt: str) -> list[str]:
    if fmt == FORMAT_FEATURES:
        return features
    raw_of = {name: raw_display_name(F.SV + raw) for name, raw, _ in F.HL}
    return [raw_of[f] for f in features]


def check_share_totals(X: pd.DataFrame, fmt: str) -> None:
    """Shares of one census question (mutually exclusive categories) cannot exceed 100 %; the shares of
    a question whose answers cover every household must add up to (nearly) 100 %."""
    problems = []
    groups = share_groups()
    for g, feats in groups.items():
        total = X[feats].sum(axis=1)
        bad = total > 100 + SHARE_SUM_TOLERANCE
        if bad.any():
            problems.append(f"question '{g}' (columns {_user_names(feats, fmt)}) adds up to more than 100% "
                            f"(max {total.max():.1f}): rows {_rows(bad.to_numpy())}")
        if g in COMPLETE_QUESTIONS:
            low = total < COMPLETE_MIN_TOTAL
            if low.any():
                problems.append(f"question '{g}' (columns {_user_names(feats, fmt)}) adds up to less than "
                                f"{COMPLETE_MIN_TOTAL:.0f}% (min {total.min():.1f}): rows {_rows(low.to_numpy())}; "
                                "shares must be given in % of households (0-100), not as fractions, and every "
                                "answer of the question must be filled")
    missing = sorted(set(COMPLETE_QUESTIONS) - set(groups))
    if missing:
        raise RuntimeError(f"feature dictionary: census questions {missing} are expected to be complete")
    if problems:
        raise InputError("census shares of one question must add up to at most 100% of households "
                         f"(tolerance {SHARE_SUM_TOLERANCE} points), and to about 100% for questions that cover "
                         "every household: " + " | ".join(problems))


def check_feature_identities(X: pd.DataFrame) -> None:
    """Feature-format input: derived features must agree with the features they are derived from
    (they do exactly in every training ward, see wardq.features.build_features). A row that breaks
    an identity describes no possible ward, so it is refused rather than predicted."""
    problems = []
    if (X["road_density"] <= 0).any():
        problems.append(f"road_density must be positive (streetlights are counted per road-km): "
                        f"rows {_rows((X['road_density'] <= 0).to_numpy())}")
    if (X["waste_kg_cap"] <= 0).any():
        problems.append(f"waste_kg_cap must be positive (vehicles are counted per tonne of waste): "
                        f"rows {_rows((X['waste_kg_cap'] <= 0).to_numpy())}")
    if problems:
        raise InputError("invalid engineered features: " + " | ".join(problems))
    pop, area = np.exp(X["log_pop"]), np.exp(X["log_area"])
    checks = {
        "log_density = log_pop - log_area": (X["log_density"], X["log_pop"] - X["log_area"]),
        "lights_per_1k = lights_per_km x road_density x area / (population / 1000)":
            (X["lights_per_1k"], X["lights_per_km"] * X["road_density"] * area / (pop / 1000.0)),
        "vehicles_per_tonne = vehicles_per_10k / (10 x waste_kg_cap)":
            (X["vehicles_per_tonne"], X["vehicles_per_10k"] / (10.0 * X["waste_kg_cap"])),
    }
    for name, (got, implied) in checks.items():
        bad = (got - implied).abs() > IDENTITY_RTOL * np.maximum(1.0, implied.abs())
        if bad.any():
            problems.append(f"{name} does not hold: rows {_rows(bad.to_numpy())}")
    gap = (X["lat_within_premises"] - X[list(LATRINE_TYPES)].sum(axis=1)).abs()
    if (gap > LATRINE_SUBTOTAL_TOL).any():
        problems.append(f"lat_within_premises must equal the sum of the latrine types within the premises "
                        f"({', '.join(LATRINE_TYPES)}) within {LATRINE_SUBTOTAL_TOL} points: "
                        f"rows {_rows((gap > LATRINE_SUBTOTAL_TOL).to_numpy())}")
    if problems:
        raise InputError("the engineered features contradict each other (change the linked features together, "
                         "or give raw-format input): " + " | ".join(problems))


# --------------------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------------------
def check_level(level: float) -> float:
    if not LEVEL_MIN <= level <= LEVEL_MAX:
        raise InputError(f"--level must be between {LEVEL_MIN} and {LEVEL_MAX} (got {level}); the intervals "
                         f"were evaluated at {PI_LEVEL}")
    return float(level)


def load_training_features() -> pd.DataFrame:
    """The 198 training wards' features (to recognise inputs identical to a training ward)."""
    try:
        return F.load_ward_features()
    except FileNotFoundError as exc:
        raise FinalModelError(f"{exc}. The training features are needed to flag inputs identical to a "
                              "training ward.") from exc


def _fmt(v: float) -> str:
    return f"{v:.4g}"


def training_matches(X: pd.DataFrame, train: pd.DataFrame) -> list[str]:
    """Ward number(s) of training wards identical to each row (every feature within MATCH_RTOL)."""
    T = train[X.columns].to_numpy(dtype=float)
    tol = MATCH_RTOL * np.maximum(1.0, np.abs(T))
    out = []
    for x in X.to_numpy(dtype=float):
        hit = np.all(np.abs(T - x) <= tol, axis=1)
        out.append(";".join(str(int(w)) for w in train.index[hit]))
    return out


def predict_features(X: pd.DataFrame, final: dict, level: float = PI_LEVEL,
                     train: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Predicted WQS (final pipeline), CV+ interval at ``level`` (the CV+ stored with the final model)
    and flags for every row of the validated feature matrix X. Values are not rounded.
    """
    level = check_level(level)
    feats = list(final["features"])
    Xf = X[feats]
    pred = np.asarray(final["pipeline"].predict(Xf), dtype=float)
    pred_cv, lo, hi = final["cvplus"].predict_interval(Xf, level)
    if not np.allclose(pred_cv, pred, rtol=0, atol=1e-9):
        raise FinalModelError("the CV+ object and the pipeline in models/final_model.joblib disagree; re-create "
                              "them with: python scripts/05_train_final_model.py")
    if train is None:
        train = load_training_features()

    V = Xf.to_numpy(dtype=float)
    rmin = np.array([final["train_ranges"][f][0] for f in feats])
    rmax = np.array([final["train_ranges"][f][1] for f in feats])
    outside = (V < rmin) | (V > rmax)
    outside_txt = ["; ".join(f"{feats[j]}={_fmt(V[i, j])} (training {_fmt(rmin[j])} to {_fmt(rmax[j])})"
                             for j in np.flatnonzero(outside[i])) for i in range(len(V))]

    group_flags = [[] for _ in range(len(V))]
    for g, gf in share_groups().items():
        t_tot = train[gf].sum(axis=1)
        lo_t, hi_t = t_tot.min() - SHARE_SUM_TOLERANCE, t_tot.max() + SHARE_SUM_TOLERANCE
        tot = Xf[gf].sum(axis=1).to_numpy()
        for i in np.flatnonzero((tot < lo_t) | (tot > hi_t)):
            group_flags[i].append(f"{g}={tot[i]:.1f}% (training {t_tot.min():.1f}-{t_tot.max():.1f}%)")

    matches = training_matches(Xf, train)
    n_out = outside.sum(axis=1)
    off_scale = (np.minimum(pred, lo) < WQS_SCALE[0]) | (np.maximum(pred, hi) > WQS_SCALE[1])
    flags = []
    for i in range(len(V)):
        parts = []
        if n_out[i]:
            parts.append(f"extrapolation: {n_out[i]} of {len(feats)} features outside the training range "
                         "(prediction and interval less reliable)")
        if off_scale[i]:
            parts.append("prediction or interval outside the 0-10 WQS scale")
        if group_flags[i]:
            parts.append("share totals outside the training range: "
                         + ", ".join(g.split("=")[0] for g in group_flags[i]))
        if matches[i]:
            parts.append(f"identical to training ward {matches[i]}: in-sample fit (its out-of-fold prediction is "
                         "in results/ward_table.csv)")
        flags.append(" | ".join(parts) if parts else "ok")

    return pd.DataFrame({
        "pred_wqs": pred, "pi_lo": lo, "pi_hi": hi, "pi_level": level,
        "extrapolation": n_out > 0,
        "n_features_outside_range": n_out.astype(int),
        "features_outside_range": outside_txt,
        "share_groups_outside_range": ["; ".join(g) for g in group_flags],
        "training_ward_match": matches,
        "flag": flags,
    }, index=X.index)


def assemble_output(prep: PreparedInput, pred: pd.DataFrame) -> pd.DataFrame:
    """Identifier columns + row + input format + predictions and flags (OUTPUT_COLUMNS)."""
    out = prep.ids.copy()
    out["row"] = prep.X.index.to_numpy()
    out["input_format"] = prep.fmt
    for c in pred.columns:
        out[c] = pred[c].to_numpy()
    return out[list(prep.ids.columns) + OUTPUT_COLUMNS].reset_index(drop=True)


def predict_file(input_path: Path, level: float = PI_LEVEL, fmt: str | None = None,
                 pop2001_from_layer: bool = False,
                 final: dict | None = None) -> tuple[pd.DataFrame, PreparedInput]:
    """Read, validate and predict an input CSV. Returns (output table with unrounded values, prepared input)."""
    level = check_level(level)
    prep = prepare_input(read_input(input_path), fmt, pop2001_from_layer)
    if final is None:
        final = load_final_model()
    return assemble_output(prep, predict_features(prep.X, final, level)), prep


def duplicate_identifier_notes(ids: pd.DataFrame) -> list[str]:
    """Notes for identifier columns whose values repeat (allowed: scenarios of one ward)."""
    notes = []
    for c in ids.columns:
        if norm(c) in WARD_NUMBER_COLUMNS + ("id",):
            rep = ids[c][ids[c].duplicated(keep=False)].unique().tolist()
            if rep:
                notes.append(f"identifier '{c}' repeats for {rep[:10]} ({len(rep)} value(s)); each row is predicted "
                             "separately (scenarios)")
    return notes


def write_output(out: pd.DataFrame, path: Path) -> None:
    rounded = out.copy()
    for c in ("pred_wqs", "pi_lo", "pi_hi"):
        rounded[c] = rounded[c].round(OUTPUT_DECIMALS)
    rounded.to_csv(path, index=False, lineterminator="\n")


# --------------------------------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------------------------------
def write_templates(out_dir: Path = TEMPLATES_DIR) -> list[Path]:
    """
    Write both input templates: the identifier columns, the required columns of the format (raw names
    on one line each) and one example row with the inputs of training ward TEMPLATE_EXAMPLE_WARD.
    """
    from wardq.data import load_wards
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wards = load_wards().set_index("ward_no")
    w = TEMPLATE_EXAMPLE_WARD
    example = {"ward_no": w, "ward_name": wards.loc[w, "ward_name"]}
    ids = {c: [example[c]] for c in TEMPLATE_ID_COLUMNS}

    raw_cols = expected_columns(FORMAT_RAW)
    raw = pd.DataFrame(ids | {raw_display_name(c): [wards.loc[w, c]] for c in raw_cols})
    X = F.build_features(wards.reset_index())
    feats = pd.DataFrame(ids | {c: [X.loc[w, c]] for c in X.columns})
    paths = []
    for fmt, table in ((FORMAT_RAW, raw), (FORMAT_FEATURES, feats)):
        p = out_dir / TEMPLATE_PATHS[fmt].name
        table.to_csv(p, index=False, lineterminator="\n")
        paths.append(p)
    return paths


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------
def _model_summary() -> str:
    try:
        with open(MODEL_CARD_PATH, encoding="utf-8") as fh:
            card = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise FinalModelError(f"models/model_card.json cannot be read ({exc}). Re-run "
                              "scripts/05_train_final_model.py to rebuild the model and its card.") from exc
    cv, iv = card["cv_metrics"]["random_cv"], card["cv_metrics"]["intervals"]
    return (f"model: {card['label']} ({card['n_features']} features, {card['n_wards']} wards, target {TARGET}); "
            f"cross-validated R2 {cv['r2_mean']:.2f}, RMSE {cv['rmse']:.2f} WQS points; "
            f"{iv['level']:.0%} CV+ intervals covered {iv['coverage']:.1%} of wards in nested CV "
            "(source: models/model_card.json <- results/metrics.json)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python tools/predict_from_inputs.py",
        description="Predict the 2013 Ward Quality Score with the saved final model (see docs/PREDICT.md).")
    p.add_argument("--input", type=Path, help="input CSV (raw columns or engineered features)")
    p.add_argument("--output", type=Path, help="output CSV (predictions, intervals and flags)")
    p.add_argument("--level", type=float, default=PI_LEVEL,
                   help=f"nominal coverage of the CV+ interval (default {PI_LEVEL}; evaluated at {PI_LEVEL})")
    p.add_argument("--format", choices=("auto", FORMAT_RAW, FORMAT_FEATURES), default="auto",
                   help="input format (default: detect from the column names)")
    p.add_argument("--pop2001-from-ward-layer", action="store_true",
                   help="raw format only: take pop2001 from data/raw/BBMP_oldWards.geojson by ward number")
    p.add_argument("--features-out", type=Path, default=None,
                   help="also write the engineered features computed from the input (CSV)")
    p.add_argument("--write-templates", action="store_true",
                   help="(re)write templates/input_template_raw.csv and templates/input_template_features.csv")
    return p


def run(args: argparse.Namespace) -> None:
    if args.write_templates:
        for path in write_templates():
            print(f"wrote {rel(path)}")
        return
    if args.input is None or args.output is None:
        raise InputError("--input and --output are both required (or use --write-templates)")
    outputs = [args.output] + ([args.features_out] if args.features_out is not None else [])
    resolved = [p.resolve() for p in outputs]
    if args.input.resolve() in resolved or len(set(resolved)) < len(resolved):
        raise InputError("--input, --output and --features-out must be different files")
    for p in resolved:
        if p.is_dir():
            raise InputError(f"output path is a folder, not a file: {p}")
        if not p.parent.is_dir():
            raise InputError(f"output folder does not exist: {p.parent}")
    fmt = None if args.format == "auto" else args.format
    out, prep = predict_file(args.input, args.level, fmt, args.pop2001_from_ward_layer)

    print(f"input: {args.input} ({len(out)} rows)")
    print(f"format: {FORMAT_LABELS[prep.fmt]} ({prep.detection})")
    if prep.ignored:
        shown = ", ".join(repr(raw_display_name(c)) for c in prep.ignored[:8])
        more = f", ... ({len(prep.ignored)} in total)" if len(prep.ignored) > 8 else ""
        print(f"ignored columns (not model inputs): {shown}{more}")
    for note in prep.notes + duplicate_identifier_notes(prep.ids):
        print(f"note: {note}")
    print(_model_summary())
    n_ext = int(out["extrapolation"].sum())
    n_grp = int((out["share_groups_outside_range"] != "").sum())
    n_match = int((out["training_ward_match"] != "").sum())
    print(f"rows outside the training range (extrapolation): {n_ext} of {len(out)}; share totals outside the "
          f"training range: {n_grp}; identical to a training ward (in-sample): {n_match}")
    preview = out[list(prep.ids.columns) + ["row", "pred_wqs", "pi_lo", "pi_hi", "n_features_outside_range"]]
    print(preview.head(10).round(2).to_string(index=False))
    if len(out) > 10:
        print(f"... {len(out) - 10} more rows in the output file")
    write_output(out, args.output)
    print(f"wrote {args.output} -- predictions are associations learned from 198 wards, not causal effects; "
          f"the {args.level:.0%} interval is marginal (on average over wards), see docs/PREDICT.md")
    if args.features_out is not None:
        feats = prep.ids.copy()
        feats["row"] = prep.X.index.to_numpy()
        feats = pd.concat([feats, prep.X], axis=1)
        feats.to_csv(args.features_out, index=False, lineterminator="\n")
        print(f"wrote {args.features_out} (engineered features)")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (FinalModelError, FileNotFoundError) as exc:
        # A missing or unusable model file, model card, feature dictionary or processed data: a problem
        # of the repository, not of the input (the input file itself is checked by read_input).
        print(f"error: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
