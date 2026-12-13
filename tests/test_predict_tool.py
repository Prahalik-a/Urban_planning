"""Prediction tool (tools/predict_from_inputs.py): strict validation, format detection, output schema,
agreement with the saved final model in both input formats, extrapolation flags and templates."""
from __future__ import annotations

import importlib.util
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from wardq import features as F
from wardq.config import PI_LEVEL, RAW_DATASET, ROOT, WARD_FEATURES

TOOL_PATH = ROOT / "tools" / "predict_from_inputs.py"
RAW_EXAMPLE_WARDS = [1, 14, 150]          # ward 14 is one of the duplicated rows of the raw file


@pytest.fixture(scope="session")
def tool():
    spec = importlib.util.spec_from_file_location("predict_from_inputs", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def train_X():
    if not WARD_FEATURES.exists():
        pytest.fail("data/processed/ward_features.csv not found: run python scripts/01_build_dataset.py")
    return F.load_ward_features()


def write_features_csv(path, X: pd.DataFrame, ward_no=None):
    table = X.reset_index(drop=True).copy()
    table.insert(0, "ward_no", list(X.index) if ward_no is None else ward_no)
    table.to_csv(path, index=False, lineterminator="\n")
    return path


def raw_rows(wards: list[int]) -> pd.DataFrame:
    """Rows of data/raw/cleaned_dataset.csv for the given wards (first occurrence), all columns."""
    raw = pd.read_csv(RAW_DATASET)
    return raw.drop_duplicates("ward no").set_index("ward no").loc[wards].reset_index()


def run_cli(tool, args, capsys):
    code = tool.main([str(a) for a in args])
    out = capsys.readouterr()
    return code, out.out, out.err


# --------------------------------------------------------------------------------------------------
# Validation errors
# --------------------------------------------------------------------------------------------------
def test_missing_feature_columns_are_listed(tool, train_X, tmp_path, capsys):
    dropped = ["water_tap_treated", "log_pop_growth", "vehicles_per_tonne"]
    p = write_features_csv(tmp_path / "in.csv", train_X.iloc[:2].drop(columns=dropped))
    with pytest.raises(tool.InputError) as exc:
        tool.prepare_input(tool.read_input(p))
    msg = str(exc.value)
    assert "missing 3 of the 105" in msg and "never fills" in msg
    assert all(c in msg for c in dropped)
    code, _, err = run_cli(tool, ["--input", p, "--output", tmp_path / "out.csv"], capsys)
    assert code == 2 and all(c in err for c in dropped)
    assert not (tmp_path / "out.csv").exists()


def test_missing_raw_columns_are_listed(tool, tmp_path):
    raw = raw_rows([1, 2])
    gone = [F.RAW["pop"], F.SV + "drinking water - handpump"]
    p = tmp_path / "raw.csv"
    raw.drop(columns=gone).to_csv(p, index=False)
    with pytest.raises(tool.InputError) as exc:
        tool.prepare_input(tool.read_input(p))
    msg = str(exc.value)
    assert "population census .csv_population" in msg and "drinking water - handpump" in msg
    assert "pop2001" in msg and "--pop2001-from-ward-layer" in msg      # explained, not filled


def test_non_numeric_values_raise(tool, train_X, tmp_path):
    p = write_features_csv(tmp_path / "in.csv", train_X.iloc[:3])
    table = pd.read_csv(p, dtype=str)
    table.loc[1, "banking"] = "abc"
    table.loc[2, "sex_ratio"] = "950%"
    table.to_csv(p, index=False)
    with pytest.raises(tool.InputError) as exc:
        tool.prepare_input(tool.read_input(p))
    msg = str(exc.value)
    assert "non-numeric" in msg and "'banking' (row 2: 'abc')" in msg and "'sex_ratio' (row 3: '950%')" in msg


@pytest.mark.parametrize("blank", ["", "NA", "nan", " "])
def test_missing_values_are_never_filled(tool, train_X, tmp_path, blank):
    p = write_features_csv(tmp_path / "in.csv", train_X.iloc[:2])
    table = pd.read_csv(p, dtype=str)
    table.loc[0, "road_density"] = blank
    table.to_csv(p, index=False)
    with pytest.raises(tool.InputError, match=r"empty or missing values .*'road_density' \(row 1"):
        tool.prepare_input(tool.read_input(p))


def test_infinite_values_raise(tool, train_X, tmp_path):
    p = write_features_csv(tmp_path / "in.csv", train_X.iloc[:1])
    table = pd.read_csv(p, dtype=str)
    table.loc[0, "log_pop"] = "inf"
    table.to_csv(p, index=False)
    with pytest.raises(tool.InputError, match="infinite values"):
        tool.prepare_input(tool.read_input(p))


def test_share_outside_0_100_raises_features(tool, train_X, tmp_path):
    X = train_X.iloc[:2].copy()
    X.iloc[1, X.columns.get_loc("drain_closed")] = 120.0
    p = write_features_csv(tmp_path / "in.csv", X)
    with pytest.raises(tool.InputError, match=r"drain_closed \(expected 0-100"):
        tool.prepare_input(tool.read_input(p))


def test_share_outside_0_100_raises_raw(tool, tmp_path):
    raw = raw_rows([1, 2])
    col = F.SV + "waste water outlet connected to closed drainage"
    raw.loc[1, col] = -3.0
    p = tmp_path / "raw.csv"
    raw.to_csv(p, index=False)
    with pytest.raises(tool.InputError, match=r"closed drainage' must be a share in 0-100 .*rows 2"):
        tool.prepare_input(tool.read_input(p), pop2001_from_layer=True)


def test_shares_of_one_question_cannot_exceed_100(tool, train_X, tmp_path):
    X = train_X.iloc[:2].copy()
    X.iloc[0, X.columns.get_loc("water_tap_untreated")] = 40.0     # each share valid, total > 100
    p = write_features_csv(tmp_path / "in.csv", X)
    with pytest.raises(tool.InputError, match=r"question 'water_source'.*rows 1"):
        tool.prepare_input(tool.read_input(p))


def test_raw_consistency_checks(tool, tmp_path):
    raw = raw_rows([1, 2, 3])
    raw.loc[0, F.RAW["workers"]] = raw.loc[0, F.RAW["pop"]] + 1
    raw.loc[2, F.RAW["area"]] = 0
    p = tmp_path / "raw.csv"
    raw.to_csv(p, index=False)
    with pytest.raises(tool.InputError) as exc:
        tool.prepare_input(tool.read_input(p), pop2001_from_layer=True)
    assert "exceed the population: rows 1" in str(exc.value)
    assert "area (sq km)' must be positive: rows 3" in str(exc.value)


@pytest.mark.parametrize("key, value", [("area", 0.001), ("road", 0.0), ("waste", 0.0), ("road", -1.0)])
def test_raw_values_are_never_clipped(tool, tmp_path, key, value):
    """Review VD-F1 / VE-F7: a ward area, road length or waste quantity that would make a rate undefined
    or that the earlier rules silently replaced (area < 0.05 km2, road < 1 km, waste < 0.1 t/day) is
    refused, never rewritten."""
    raw = raw_rows([1, 2])
    raw.loc[1, F.RAW[key]] = value
    raw.loc[1, F.RAW["lake_area"]] = 0.0
    p = tmp_path / "raw.csv"
    raw.to_csv(p, index=False)
    if value > 0:
        out, prep = tool.predict_file(p, pop2001_from_layer=True)        # a tiny but positive area is used as given
        assert prep.X.loc[2, "log_area"] == pytest.approx(np.log(value))
        assert out.loc[1, "extrapolation"]
    else:
        with pytest.raises(tool.InputError, match=r"must be positive: rows 2"):
            tool.prepare_input(tool.read_input(p), pop2001_from_layer=True)
    with pytest.raises(ValueError, match="must be positive"):
        F.build_features(raw.rename(columns={"ward no": "ward_no"}).assign(pop2001=1.0e4).iloc[[1]]
                         .assign(**{F.RAW[key]: 0.0}))


def test_shares_given_as_fractions_are_refused(tool, train_X, tmp_path):
    """Review VD-F4: shares typed as fractions (0-1) pass the 0-100 range check one by one, but a census
    question that covers every household then adds up to about 1%."""
    X = train_X.iloc[:2].copy()
    hl = [name for name, _, _ in F.HL]
    X.loc[X.index[1], hl] = X.loc[X.index[1], hl] / 100.0
    p = write_features_csv(tmp_path / "in.csv", X)
    with pytest.raises(tool.InputError, match=r"less than 90%.*not as fractions"):
        tool.prepare_input(tool.read_input(p))


@pytest.mark.parametrize("group", ["lighting", "cooking_fuel", "kitchen", "structure"])
def test_fractions_refused_for_every_complete_question(tool, train_X, tmp_path, group):
    """Recheck R2: lighting, cooking fuel, kitchen and structure also cover every household (training
    totals 96-100%), so shares of these questions typed as fractions are refused too."""
    d = F.load_feature_dictionary()
    cols = [f for f in d["feature"] if d.set_index("feature").at[f, "compositional_group"] == group]
    assert cols, group
    X = train_X.iloc[:2].copy()
    X.loc[X.index[1], cols] = X.loc[X.index[1], cols] / 100.0
    p = write_features_csv(tmp_path / "in.csv", X)
    with pytest.raises(tool.InputError, match=r"less than 90%.*not as fractions"):
        tool.prepare_input(tool.read_input(p))


@pytest.mark.parametrize("feature, value", [("log_density", 2.0), ("lights_per_1k", None),
                                            ("vehicles_per_tonne", None), ("lat_within_premises", None)])
def test_contradictory_engineered_features_are_refused(tool, train_X, tmp_path, feature, value):
    """Review VD-F4 / VE-F8: derived features must agree with the features they are derived from."""
    X = train_X.loc[[50, 60]].copy()
    if value is None:
        lo, hi = train_X[feature].min(), train_X[feature].max()
        value = hi if X.loc[60, feature] < (lo + hi) / 2 else lo         # still inside the training range
    X.loc[60, feature] = value
    p = write_features_csv(tmp_path / "in.csv", X)
    with pytest.raises(tool.InputError, match=r"contradict each other.*rows 2"):
        tool.prepare_input(tool.read_input(p))


@pytest.mark.parametrize("extra", ["leading", "trailing"])
def test_rows_with_a_stray_field_are_refused(tool, tmp_path, extra):
    """Review VD-F5: a data row with one field more than the header would otherwise shift every value
    one column to the left (pandas takes the first field as the index)."""
    lines = tool.TEMPLATE_PATHS["features"].read_text(encoding="utf-8").splitlines()
    lines[1] = ("99," + lines[1]) if extra == "leading" else (lines[1] + ",0")
    p = tmp_path / "in.csv"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(tool.InputError, match=r"data rows \[1\] have a different number of fields"):
        tool.read_input(p)


def test_output_path_that_is_a_folder_is_refused(tool, tmp_path, capsys):
    """Review VE-F13: exit code 2 with a message, not an IsADirectoryError traceback."""
    folder = tmp_path / "out"
    folder.mkdir()
    code, _, err = run_cli(tool, ["--input", tool.TEMPLATE_PATHS["features"], "--output", folder], capsys)
    assert code == 2 and "is a folder" in err


def test_missing_feature_dictionary_is_a_repository_error(tool, tmp_path, capsys, monkeypatch):
    """Review VD-F3: no silent fallback to the rule order; the tool exits with code 3 and the message."""
    monkeypatch.setattr(F, "FEATURE_DICTIONARY_PATH", tmp_path / "missing.csv")
    with pytest.raises(FileNotFoundError, match="Feature dictionary not found"):
        F.feature_names()
    code, _, err = run_cli(tool, ["--input", tool.TEMPLATE_PATHS["features"], "--output", tmp_path / "o.csv"],
                           capsys)
    assert code == 3 and "Feature dictionary not found" in err


def test_repeated_ward_identifiers_are_reported(tool, train_X, tmp_path, capsys):
    """Review VD-F9: rows with the same ward number are predicted separately and the user is told."""
    p = write_features_csv(tmp_path / "in.csv", train_X.loc[[7, 7, 8]], ward_no=[7, 7, 8])
    code, out, _ = run_cli(tool, ["--input", p, "--output", tmp_path / "o.csv"], capsys)
    assert code == 0 and "identifier 'ward_no' repeats for ['7']" in out
    assert pd.read_csv(tmp_path / "o.csv").shape[0] == 3


def test_predictions_outside_the_wqs_scale_are_flagged(tool, train_X, final_model):
    X = train_X.loc[[10, 20]].copy()
    out = tool.predict_features(X, final_model, train=train_X)
    assert not out["flag"].str.contains("0-10 WQS scale").any()
    shifted = final_model | {"pipeline": _Shifted(final_model["pipeline"], 20.0),
                             "cvplus": _ShiftedCVPlus(final_model["cvplus"], 20.0)}
    out = tool.predict_features(X, shifted, train=train_X)
    assert out["flag"].str.contains("outside the 0-10 WQS scale").all()


class _Shifted:
    def __init__(self, pipe, shift):
        self.pipe, self.shift = pipe, shift

    def predict(self, X):
        return self.pipe.predict(X) + self.shift


class _ShiftedCVPlus:
    def __init__(self, cp, shift):
        self.cp, self.shift = cp, shift

    def predict_interval(self, X, level):
        p, lo, hi = self.cp.predict_interval(X, level)
        return p + self.shift, lo + self.shift, hi + self.shift


def test_unreadable_or_ambiguous_inputs(tool, train_X, tmp_path, capsys):
    code, _, err = run_cli(tool, ["--input", tmp_path / "nope.csv", "--output", tmp_path / "o.csv"], capsys)
    assert code == 2 and "input file not found" in err                    # no silent fallback
    p = tmp_path / "other.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(p, index=False)
    with pytest.raises(tool.InputError, match="could not recognise the input format"):
        tool.prepare_input(tool.read_input(p))
    mixed = tmp_path / "mixed.csv"
    t = train_X.iloc[:1].reset_index()
    t[F.RAW["pop"]] = 30000
    t.to_csv(mixed, index=False)
    with pytest.raises(tool.InputError, match="mixes raw columns"):
        tool.prepare_input(tool.read_input(mixed))
    dup = tmp_path / "dup.csv"
    dup.write_text("ward_no,banking,Banking\n1,2,3\n", encoding="utf-8")
    with pytest.raises(tool.InputError, match="duplicated column names"):
        tool.read_input(dup)
    empty = tmp_path / "empty.csv"
    write_features_csv(empty, train_X.iloc[:0])
    with pytest.raises(tool.InputError, match="no data rows"):
        tool.read_input(empty)


def test_level_is_validated(tool, train_X, final_model):
    with pytest.raises(tool.InputError, match="--level"):
        tool.predict_features(train_X.iloc[:2], final_model, level=1.5, train=train_X)
    with pytest.raises(tool.InputError, match="--level"):
        tool.predict_features(train_X.iloc[:2], final_model, level=0.3, train=train_X)


# --------------------------------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------------------------------
def test_output_schema(tool, train_X, tmp_path, capsys):
    p = write_features_csv(tmp_path / "in.csv", train_X.iloc[:5])
    out_path = tmp_path / "out.csv"
    code, stdout, _ = run_cli(tool, ["--input", p, "--output", out_path], capsys)
    assert code == 0 and "engineered model features (auto-detected: 105 of 105" in stdout
    out = pd.read_csv(out_path, keep_default_na=False)
    assert list(out.columns) == ["ward_no"] + tool.OUTPUT_COLUMNS
    assert len(out) == 5 and list(out["row"]) == [1, 2, 3, 4, 5]
    assert set(out["input_format"]) == {"features"}
    assert (out["pi_level"] == PI_LEVEL).all()
    assert (out["pi_lo"] < out["pred_wqs"]).all() and (out["pred_wqs"] < out["pi_hi"]).all()
    assert out["n_features_outside_range"].dtype.kind == "i"
    assert set(out["extrapolation"].astype(str)) <= {"True", "False"}


def test_training_ward_prediction_equals_final_model(tool, train_X, final_model, tmp_path, capsys):
    wards = [1, 57, 168, 198]
    p = write_features_csv(tmp_path / "in.csv", train_X.loc[wards])
    out, prep = tool.predict_file(p)
    expected = final_model["pipeline"].predict(train_X.loc[wards])
    assert prep.fmt == "features"
    assert np.array_equal(out["pred_wqs"].to_numpy(), expected)                    # exact (API)
    _, lo, hi = final_model["cvplus"].predict_interval(train_X.loc[wards], PI_LEVEL)
    assert np.array_equal(out["pi_lo"].to_numpy(), lo) and np.array_equal(out["pi_hi"].to_numpy(), hi)
    assert list(out["training_ward_match"]) == [str(w) for w in wards]
    assert all(f.startswith("identical to training ward") for f in out["flag"])
    code, _, _ = run_cli(tool, ["--input", p, "--output", tmp_path / "out.csv"], capsys)
    written = pd.read_csv(tmp_path / "out.csv")
    assert code == 0
    assert np.allclose(written["pred_wqs"], expected, rtol=0, atol=0.5 * 10 ** -tool.OUTPUT_DECIMALS)


def test_raw_input_reproduces_engineered_predictions(tool, train_X, final_model, tmp_path):
    raw = raw_rows(RAW_EXAMPLE_WARDS)                      # as in data/raw, all 143 columns
    p_raw = tmp_path / "raw.csv"
    raw.to_csv(p_raw, index=False)
    out_raw, prep_raw = tool.predict_file(p_raw, pop2001_from_layer=True)
    p_feat = write_features_csv(tmp_path / "feat.csv", train_X.loc[RAW_EXAMPLE_WARDS])
    out_feat, prep_feat = tool.predict_file(p_feat)
    assert prep_raw.fmt == "raw" and prep_feat.fmt == "features"
    assert "score" in prep_raw.ignored and any("observed-score" in n for n in prep_raw.notes)
    assert not any(c in F.required_raw_columns() for c in prep_raw.ignored)
    assert np.array_equal(prep_raw.X.to_numpy(), train_X.loc[RAW_EXAMPLE_WARDS].to_numpy())
    for c in ("pred_wqs", "pi_lo", "pi_hi"):
        assert np.array_equal(out_raw[c].to_numpy(), out_feat[c].to_numpy()), c
    assert np.array_equal(out_raw["pred_wqs"].to_numpy(),
                          final_model["pipeline"].predict(train_X.loc[RAW_EXAMPLE_WARDS]))
    assert list(out_raw["ward no"]) == [str(w) for w in RAW_EXAMPLE_WARDS]      # identifiers pass through as text


def test_raw_input_with_explicit_pop2001(tool, train_X, tmp_path):
    """pop2001 supplied as a column (the general case) gives the same result as the ward-layer lookup."""
    from wardq.data import load_geo
    raw = raw_rows(RAW_EXAMPLE_WARDS)
    raw["pop2001"] = load_geo().set_index("ward_no").loc[RAW_EXAMPLE_WARDS, "pop2001"].to_numpy()
    raw = raw.drop(columns=["ward no"])                    # no identifier at all is fine
    p = tmp_path / "raw.csv"
    raw.to_csv(p, index=False)
    out, prep = tool.predict_file(p)
    assert prep.fmt == "raw" and list(out.columns) == tool.OUTPUT_COLUMNS
    assert np.array_equal(prep.X.to_numpy(), train_X.loc[RAW_EXAMPLE_WARDS].to_numpy())
    with pytest.raises(tool.InputError, match="already has a 'pop2001' column"):
        tool.predict_file(p, pop2001_from_layer=True)


def test_pop2001_lookup_needs_valid_ward_numbers(tool, tmp_path):
    raw = raw_rows([1, 2])
    raw.loc[1, "ward no"] = 250
    p = tmp_path / "raw.csv"
    raw.to_csv(p, index=False)
    with pytest.raises(tool.InputError, match=r"BBMP ward number 1-198 .*rows 2"):
        tool.prepare_input(tool.read_input(p), pop2001_from_layer=True)


def test_extrapolation_and_share_total_flags(tool, train_X, final_model, tmp_path):
    X = train_X.loc[[10, 20, 30]].copy()
    hi = final_model["train_ranges"]["parks_per_1k"][1]
    X.loc[20, "parks_per_1k"] = 2 * hi                               # outside the training range (no linked feature)
    # lower one household-size share by 3 points, staying inside its own range: the total is < 100 %
    f = next(c for c in ("hhsize_4", "hhsize_3", "hhsize_5") if X.loc[30, c] - 3 >= train_X[c].min())
    X.loc[30, f] -= 3.0
    p = write_features_csv(tmp_path / "in.csv", X)
    out, _ = tool.predict_file(p)
    assert list(out["n_features_outside_range"]) == [0, 1, 0]
    assert list(out["extrapolation"]) == [False, True, False]
    assert out.loc[1, "features_outside_range"].startswith("parks_per_1k=")
    assert out.loc[1, "flag"].startswith("extrapolation: 1 of 105 features")
    assert out.loc[2, "share_groups_outside_range"].startswith("household_size=")
    assert list(out["training_ward_match"]) == ["10", "", ""]
    assert out.loc[0, "flag"].startswith("identical to training ward 10")


def test_wider_level_gives_wider_intervals(tool, train_X, final_model):
    a = tool.predict_features(train_X.iloc[:20], final_model, 0.8, train=train_X)
    b = tool.predict_features(train_X.iloc[:20], final_model, 0.9, train=train_X)
    assert np.array_equal(a["pred_wqs"], b["pred_wqs"])
    assert ((b["pi_hi"] - b["pi_lo"]) >= (a["pi_hi"] - a["pi_lo"])).all()
    assert (b["pi_level"] == 0.9).all()


def test_column_names_match_ignoring_case_and_spaces(tool, tmp_path):
    raw = raw_rows([5])
    raw.columns = [" ".join(c.split()).upper() for c in raw.columns]   # e.g. Excel-edited header
    p = tmp_path / "raw.csv"
    raw.to_csv(p, index=False)
    prep = tool.prepare_input(tool.read_input(p), pop2001_from_layer=True)
    assert prep.fmt == "raw" and prep.X.shape == (1, 105)


# --------------------------------------------------------------------------------------------------
# Templates and the command line
# --------------------------------------------------------------------------------------------------
def test_templates_are_current(tool, tmp_path):
    fresh = tool.write_templates(tmp_path)
    for p in fresh:
        shipped = ROOT / "templates" / p.name
        assert shipped.exists(), f"{p.name} missing: run python tools/predict_from_inputs.py --write-templates"
        assert shipped.read_bytes() == p.read_bytes(), \
            f"templates/{p.name} is stale: run python tools/predict_from_inputs.py --write-templates"


@pytest.mark.parametrize("fmt", ["raw", "features"])
def test_templates_predict(tool, final_model, train_X, fmt):
    out, prep = tool.predict_file(tool.TEMPLATE_PATHS[fmt])
    assert prep.fmt == fmt and len(out) == 1
    w = tool.TEMPLATE_EXAMPLE_WARD
    assert out.loc[0, "pred_wqs"] == final_model["pipeline"].predict(train_X.loc[[w]])[0]
    assert out.loc[0, "training_ward_match"] == str(w)


def test_cli_runs_from_another_directory(tmp_path):
    """The script resolves every path from its own location (no absolute or cwd-relative paths)."""
    out = tmp_path / "pred.csv"
    cmd = [sys.executable, str(TOOL_PATH), "--input", str(ROOT / "templates" / "input_template_raw.csv"),
           "--output", str(out)]
    res = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    assert "format: raw census/municipal columns" in res.stdout
    assert "not causal effects" in res.stdout
    assert pd.read_csv(out).shape[0] == 1


def test_rerun_is_byte_identical(tool, tmp_path, capsys):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    for out in (a, b):
        code, _, _ = run_cli(tool, ["--input", tool.TEMPLATE_PATHS["raw"], "--output", out], capsys)
        assert code == 0
    assert a.read_bytes() == b.read_bytes()


def test_cli_refuses_to_overwrite_its_input(tool, tmp_path, capsys):
    p = tmp_path / "in.csv"
    p.write_bytes(tool.TEMPLATE_PATHS["features"].read_bytes())
    code, _, err = run_cli(tool, ["--input", p, "--output", p], capsys)
    assert code == 2 and "must be different files" in err
    assert p.read_bytes() == tool.TEMPLATE_PATHS["features"].read_bytes()


def test_predict_doc_numbers_match_metrics(metrics_json):
    """Every headline number quoted in docs/PREDICT.md equals results/metrics.json (rounded)."""
    doc = (ROOT / "docs" / "PREDICT.md").read_text(encoding="utf-8")
    cv, iv = metrics_json["random_cv"], metrics_json["intervals"]
    lo, hi = cv["r2_ci95"]
    q = iv["conditional_coverage"]["by_observed_quintile"]
    for quoted in (f"**{iv['coverage']:.1%}**", f"**{iv['mean_width']:.2f}**", f"**{cv['r2_mean']:.2f}**",
                   f"95% CI {lo:.2f}-{hi:.2f}", f"**{cv['rmse']:.2f}**", f"**{q['Q1_lowest']:.0%}** of the 40 lowest",
                   f"**{q['Q5_highest']:.0%}** of the 40", f"**{q['Q3']:.0%}** of the middle quintile",
                   f"at least about {1 - 2 * (1 - iv['level']):.0%}"):
        assert quoted in doc, f"docs/PREDICT.md does not quote {quoted} from results/metrics.json"
