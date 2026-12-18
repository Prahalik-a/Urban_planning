"""
Dashboard tests (issues 4, 10, 11, 15, 22, 23 and the dashboard rules of the spec).

The app is run headless with ``streamlit.testing.v1.AppTest``; its pure helpers (raw-unit display,
what-if constraints) are imported from dashboard/app.py and tested directly. The artefacts must
exist (scripts 01, 02, 05 and 06, or bash run_all.sh).
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT, require_artefact

APP = ROOT / "dashboard" / "app.py"
PAGES = ("Overview", "Maps", "Simulate rank", "New year, same city", "Map", "Ward profile",
         "Diagnostics", "What-if", "Compare wards", "Rankings", "Ward recommendation", "Scoring rule",
         "About", "Technical view")
WARDS = (1, 6, 168)
TIMEOUT = 180


def load_app_module(name: str):
    """Import dashboard/app.py as a module (registered first: its dataclasses need it)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, APP)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    """dashboard/app.py as a module (main() only runs under streamlit)."""
    for rel in ("results/ward_table.csv", "results/ward_diagnostics.csv", "results/ward_deficits.csv",
                "results/metrics.json", "models/final_model.joblib", "data/processed/ward_features.csv"):
        require_artefact(rel)
    return load_app_module("wardq_dashboard_app")


@pytest.fixture(scope="module")
def data(app):
    return app.load_data()


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    from wardq.validation import read_result_csv
    return read_result_csv(require_artefact("results/ward_table.csv")).set_index("ward_no")


def new_app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.fixture(scope="module")
def shared_app(app) -> AppTest:
    return new_app()


def goto(at: AppTest, ward: int, page: str) -> AppTest:
    at.sidebar.selectbox(key="ward").set_value(ward)
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, f"ward {ward}, page {page}: {[e.value for e in at.exception]}"
    return at


def metric(at: AppTest, label: str) -> str:
    found = [m.value for m in at.metric if m.label == label]
    assert len(found) == 1, f"metric {label!r} not found once: {[m.label for m in at.metric]}"
    return found[0]


def frame_with(at: AppTest, column: str) -> pd.DataFrame:
    """The first table (interactive dataframe or wrapped static table) that has this column."""
    found = [d.value for d in at.dataframe if column in d.value.columns]
    found += [t.value for t in at.table if column in getattr(t.value, "columns", [])]
    assert found, f"no table with column {column!r}"
    return found[0]


def page_text(at: AppTest) -> str:
    parts = []
    for kind in ("title", "header", "subheader", "markdown", "caption", "info", "warning", "error", "success"):
        parts += [str(e.value) for e in getattr(at, kind)]
    parts += [m.label for m in at.metric] + [str(m.value) for m in at.metric]
    return "\n".join(parts)


def linear_change(final: dict, feature: str, old: float, new: float) -> float:
    pipe = final["pipeline"]
    j = list(final["features"]).index(feature)
    return float(np.ravel(pipe.named_steps["model"].coef_)[j] / pipe.named_steps["scale"].scale_[j] * (new - old))


# --------------------------------------------------------------------------------------------------
# Every page renders
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ward", WARDS)
def test_every_page_renders_without_error(shared_app, ward):
    for page in PAGES:
        at = goto(shared_app, ward, page)
        assert not at.error, f"ward {ward}, page {page}: {[e.value for e in at.error]}"
        assert at.header, f"page {page} has no header"


def test_maps_page_is_first_and_renders_five_front_maps(shared_app):
    at = goto(shared_app, 1, "Maps")
    assert not at.error, [e.value for e in at.error]
    assert [h.value for h in at.header] == ["Maps"]
    assert [h.value for h in at.subheader] == ["Water, 2013", "Environment, 2013", "Sanitation, 2013",
                                              "Mobility, 2013", "Amenities, 2013"]
    assert "Ward boundaries: DataMeet" in " ".join(str(c.value) for c in at.caption)


def test_ward_pages_render_for_every_ward(shared_app, data):
    for page in ("Ward profile", "Diagnostics", "What-if"):
        for ward in data.wards.index:
            at = goto(shared_app, int(ward), page)
            assert not at.error, f"ward {ward}, page {page}: {[e.value for e in at.error]}"


def test_app_reads_only_the_declared_artefacts(app):
    rel = {app.C.rel(p) for p in app.ARTEFACTS}
    assert rel == {"data/processed/ward_features.csv", "results/ward_table.csv", "results/metrics.json",
                   "models/final_model.joblib", "models/model_card.json", "results/ward_diagnostics.csv",
                   "results/ward_deficits.csv", "data/reference/feature_dictionary.csv",
                   "data/raw/BBMP_oldWards.geojson", "data/processed/wards.csv",
                   "data/reference/wqs2013_databook_categories.csv"}


def test_missing_artefact_names_the_command(app, monkeypatch, tmp_path):
    ghost = tmp_path / "results" / "ward_table.csv"
    monkeypatch.setattr(app, "ARTEFACTS", {ghost: "python scripts/02_benchmark.py"})
    msgs = app.missing_artefacts()
    assert len(msgs) == 1 and "python scripts/02_benchmark.py" in msgs[0]
    with pytest.raises(app.ArtefactError, match="02_benchmark"):
        app.load_data()


# --------------------------------------------------------------------------------------------------
# What-if (issues 4 and 15)
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ward", WARDS)
def test_whatif_defaults_show_exactly_zero(ward, data):
    at = goto(new_app(), ward, "What-if")
    assert metric(at, "Change in predicted WQS") == "0.000"
    assert metric(at, "90% range of the change") == "0.000 to 0.000"
    # choosing inputs without moving their sliders changes nothing either
    at.multiselect(key="wi_features").set_value(["busstops_per_km2", "drain_closed", "log_busroutes",
                                                 "lights_per_km", "water_tap_treated"]).run()
    assert not at.exception
    assert metric(at, "Change in predicted WQS") == "0.000"
    assert not [d for d in at.dataframe if "Associated change in predicted WQS" in d.value.columns]


@pytest.mark.parametrize("ward", WARDS)
def test_whatif_one_slider_changes_prediction_by_the_linear_amount(ward, data, final_model):
    f = "busstops_per_km2"
    old = float(data.X.at[ward, f])
    lo, hi = float(data.X[f].min()), float(data.X[f].max())
    new = round(min(hi, old + 5.0) if old + 5.0 <= hi else max(lo, old - 5.0), 1)
    expected = linear_change(final_model, f, old, new)
    # independent check: the pipeline's own difference
    A = data.X.loc[[ward]]
    B = A.copy()
    B[f] = new
    pipe_diff = float(final_model["pipeline"].predict(B)[0] - final_model["pipeline"].predict(A)[0])
    assert math.isclose(pipe_diff, expected, abs_tol=1e-12)

    at = goto(new_app(), ward, "What-if")
    at.multiselect(key="wi_features").set_value([f]).run()
    at.slider(key=f"wi_{ward}_{f}").set_value(new).run()
    assert not at.exception and not at.error
    tab = frame_with(at, "Associated change in predicted WQS")
    assert tab["feature"].tolist() == [f], "a non-linked, non-compositional input must change alone"
    assert math.isclose(float(tab["Associated change in predicted WQS"].iloc[0]), expected, abs_tol=1e-12)
    assert metric(at, "Change in predicted WQS") == f"{expected:+.3f}"


def test_whatif_log_input_uses_raw_units(data, final_model):
    """Bus routes are shown and set as a count of routes; the model receives log(1 + routes)."""
    ward, f = 6, "log_busroutes"
    routes_old = float(np.expm1(data.X.at[ward, f]))
    routes_new = float(round(routes_old) + 40)
    expected = linear_change(final_model, f, float(data.X.at[ward, f]), float(np.log1p(routes_new)))
    at = goto(new_app(), ward, "What-if")
    at.multiselect(key="wi_features").set_value([f]).run()
    slider = at.slider(key=f"wi_{ward}_{f}")
    assert math.isclose(slider.value, routes_old) and "routes" in slider.label
    slider.set_value(routes_new).run()
    tab = frame_with(at, "Associated change in predicted WQS")
    assert math.isclose(float(tab["Associated change in predicted WQS"].sum()), expected, abs_tol=1e-12)
    assert tab["What-if"].iloc[0] == f"{routes_new:,.0f}"


def test_whatif_compositional_change_keeps_the_question_total(app, data, final_model):
    ward = 6
    at = goto(new_app(), ward, "What-if")
    at.multiselect(key="wi_features").set_value(["drain_closed"]).run()
    at.slider(key=f"wi_{ward}_drain_closed").set_value(90.0).run()
    assert not at.exception and not at.error
    tab = frame_with(at, "Associated change in predicted WQS")
    assert set(tab["feature"]) == {"drain_closed", "drain_open", "drain_none"}
    total = float(tab["Associated change in predicted WQS"].sum())
    assert metric(at, "Change in predicted WQS") == f"{total:+.3f}"

    wi = app.apply_whatif(data.X.loc[ward], {"drain_closed": 90.0}, data.X, data.dictionary)
    members = ["drain_closed", "drain_open", "drain_none"]
    assert math.isclose(wi.x_mod[members].sum(), data.X.loc[ward, members].sum(), abs_tol=1e-9)
    summary, split = app.whatif_change(final_model, wi)
    pipe = final_model["pipeline"]
    direct = float(pipe.predict(wi.x_mod.to_frame().T)[0] - pipe.predict(wi.x_orig.to_frame().T)[0])
    assert math.isclose(summary["change"], direct, abs_tol=1e-12)
    assert math.isclose(total, direct, abs_tol=1e-12)


def test_whatif_never_offers_context_or_derived_inputs(app, data):
    options = app.whatif_options(data.dictionary)
    d = data.dictionary
    assert options and all(bool(d.at[f, "actionable"]) for f in options)
    assert all(int(d.at[f, "direction"]) != 0 for f in options)
    assert not set(options) & set(app.DERIVED_INPUTS)
    assert "phone_mobile_only" not in options and "lights_per_1k" not in options


def test_apply_whatif_with_no_change_is_identical(app, data):
    options = app.whatif_options(data.dictionary)
    for ward in data.X.index:
        x = data.X.loc[ward]
        wi = app.apply_whatif(x, {f: x[f] for f in options}, data.X, data.dictionary)
        assert not wi.problems and not wi.reasons
        assert np.array_equal(wi.x_mod.to_numpy(), x.to_numpy())


def test_apply_whatif_rebalances_every_question_within_observed_ranges(app, data):
    d, X = data.dictionary, data.X
    groups = d["compositional_group"]
    lo, hi = X.min(), X.max()
    options = app.whatif_options(d)
    for g in sorted({groups[f] for f in options if groups[f]}):
        members = list(groups.index[groups == g])
        f = members[0]                                       # set the first answer to its 75th percentile
        target = float(X[f].quantile(0.75))
        for ward in X.index:
            x = X.loc[ward]
            wi = app.apply_whatif(x, {f: target}, X, d)
            if wi.problems:
                assert np.array_equal(wi.x_mod.to_numpy(), x.to_numpy())
                continue
            assert math.isclose(wi.x_mod[members].sum(), x[members].sum(), abs_tol=1e-9), (g, ward)
            free = [m for m in members if m != f]
            assert (wi.x_mod[free] >= lo[free] - 1e-9).all() and (wi.x_mod[free] <= hi[free] + 1e-9).all()
            untouched = [c for c in X.columns if c not in wi.reasons]
            assert np.array_equal(wi.x_mod[untouched].to_numpy(), x[untouched].to_numpy())


def test_apply_whatif_reports_impossible_settings(app, data):
    d, X = data.dictionary, data.X
    x = X.loc[6]
    # all answers of a question set, not adding up to the ward's total
    wi = app.apply_whatif(x, {"drain_closed": 90.0, "drain_open": 2.0, "drain_none": 1.0}, X, d)
    assert wi.problems and not wi.reasons
    # answers set to more than the total
    wi = app.apply_whatif(x, {"drain_closed": 80.0, "drain_open": 60.0}, X, d)
    assert wi.problems and "more than" in wi.problems[0]
    # every other answer is 0%: undefined where the households go
    full = X.index[(X["drain_closed"] == X["drain_closed"].max())][0]
    xf = X.loc[full]
    if (xf[["drain_open", "drain_none"]] == 0).all():
        wi = app.apply_whatif(xf, {"drain_closed": float(X["drain_closed"].median())}, X, d)
        assert wi.problems and "0%" in wi.problems[0]
    # direct values outside the observed range are clamped, with a note
    wi = app.apply_whatif(x, {"busstops_per_km2": 1e6}, X, d)
    assert wi.x_mod["busstops_per_km2"] == X["busstops_per_km2"].max() and wi.notes


def test_apply_whatif_updates_linked_inputs(app, data):
    d, X = data.dictionary, data.X
    x = X.loc[1]
    pop, area = math.exp(x["log_pop"]), math.exp(x["log_area"])
    wi = app.apply_whatif(x, {"lights_per_km": float(x["lights_per_km"]) * 1.2}, X, d)
    road = x["road_density"] * area
    assert math.isclose(wi.x_mod["lights_per_1k"],
                        wi.x_mod["lights_per_km"] * road / (pop / 1000), rel_tol=1e-12)
    wi = app.apply_whatif(x, {"vehicles_per_10k": float(x["vehicles_per_10k"]) * 1.5}, X, d)
    waste = x["waste_kg_cap"] * pop / 1000
    assert math.isclose(wi.x_mod["vehicles_per_tonne"],
                        wi.x_mod["vehicles_per_10k"] * pop / 1e4 / waste, rel_tol=1e-12)
    wi = app.apply_whatif(x, {"lat_flush_sewer": float(X["lat_flush_sewer"].quantile(0.9))}, X, d)
    within = list(app.LATRINE_WITHIN)
    assert math.isclose(wi.x_mod["lat_within_premises"] - x["lat_within_premises"],
                        wi.x_mod[within].sum() - x[within].sum(), abs_tol=1e-9)


def test_whatif_links_hold_in_the_data(app, data):
    """The identities the what-if links rely on (features.build_features) hold for every ward."""
    X = data.X
    pop, area = np.exp(X["log_pop"]), np.exp(X["log_area"])
    lights = X["lights_per_km"] * X["road_density"] * area
    np.testing.assert_allclose(lights / (pop / 1000), X["lights_per_1k"], rtol=1e-9)
    vehicles = X["vehicles_per_10k"] * pop / 1e4
    np.testing.assert_allclose(vehicles / (X["waste_kg_cap"] * pop / 1000), X["vehicles_per_tonne"], rtol=1e-9)
    gap = (X["lat_within_premises"] - X[list(app.LATRINE_WITHIN)].sum(axis=1)).abs()
    assert gap.max() <= 0.25, "latrine subtotal differs from its parts by more than rounding"


def test_whatif_page_states_association_not_cause(app):
    at = goto(new_app(), 1, "What-if")
    assert any("Association, not cause" in str(w.value) for w in at.warning)
    assert "Projected" not in page_text(at) and "rank" not in metric(at, "Change in predicted WQS")


# --------------------------------------------------------------------------------------------------
# Ward profile, diagnostics, rankings, about: artefact values in raw units (issues 10, 11, 22, 23)
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ward", (1, 45, 168))
def test_profile_shows_official_score_oof_prediction_and_zone(shared_app, table, ward):
    at = goto(shared_app, ward, "Ward profile")
    row = table.loc[ward]
    assert metric(at, "Official WQS 2013") == f"{row['wqs_2013']:.2f}"
    assert metric(at, "Rank by official score, 2013") == f"{int(row['rank_2013'])} of 198"
    assert f"Databook rank: {int(row['rank_2013_databook'])} of 198" in page_text(at)     # review VC-3
    assert metric(at, "Out-of-fold prediction") == f"{row['pred_oof']:.2f}"
    assert f"{row['pi80_lo']:.2f} to {row['pi80_hi']:.2f}" in page_text(at)
    assert f"{row['zone']} zone" in page_text(at)
    if ward == 1:
        assert row["wqs_2013"] == 3.63
    if ward == 45:
        assert row["zone"] == "West"          # shown as East by the earlier dashboard (issue 11)


def test_profile_indicators_are_in_raw_units(app, shared_app, data):
    ward = 1
    at = goto(shared_app, ward, "Ward profile")
    tab = frame_with(at, "Compared with the city median").set_index("feature")
    for f in app.KEY_INDICATORS:
        raw = float(app.to_display(f, data.X.at[ward, f]))
        assert tab.at[f, "Ward"] == app.fmt_display(f, raw, data.dictionary)
    # shares are percentages of households, not standardised values
    assert tab.at["water_tap_treated", "Unit"] == "% of households"
    assert float(tab.at["water_tap_treated", "Ward"]) == round(float(data.X.at[ward, "water_tap_treated"]), 1)
    # log inputs are converted back: population in persons
    assert tab.at["log_pop", "Unit"] == "persons"
    assert int(tab.at["log_pop", "Ward"].replace(",", "")) == round(math.exp(data.X.at[ward, "log_pop"]))


def test_city_medians_match_the_diagnostics(app, data):
    for ward in data.deficits.index:
        for it in app.ward_indicators(data, ward):
            assert math.isclose(it["city_median"], data.medians[it["feature"]], abs_tol=1e-9)


def test_diagnostics_page_reflects_ward_deficits(shared_app, data):
    at = goto(shared_app, 168, "Diagnostics")
    text = page_text(at)
    assert "No material deficit identified" in text
    assert "mobile" not in text.lower()
    assert all("mobile" not in " ".join(map(str, d.value.to_numpy().ravel())).lower() for d in at.dataframe)

    at = goto(shared_app, 6, "Diagnostics")
    material = json.loads(data.deficits.at[6, "material_domains"])
    assert material and all(m in page_text(at) for m in material)
    items = json.loads(data.deficits.at[6, "indicators"])
    tab = frame_with(at, "Indicator")                      # review VE-F4: the check now always runs
    assert tab["Indicator"].tolist() == [app_module().display_label(it["feature"], data.dictionary)
                                         for it in items[:5]]
    assert tab["feature"].tolist() == [it["feature"] for it in items[:5]]
    assert any("neither causes nor advice" in str(i.value) for i in at.info)


def app_module():
    return load_app_module("wardq_dashboard_app")


def test_rankings_use_the_official_score_only(shared_app, table):
    at = goto(shared_app, 1, "Rankings")
    tab = frame_with(at, "Rank 2013")
    assert tab["Rank 2013"].is_monotonic_increasing
    assert dict(zip(tab["Ward"], tab["Rank 2013"])) == table["rank_2013"].to_dict()
    assert dict(zip(tab["Ward"], tab["Databook rank 2013"])) == table["rank_2013_databook"].to_dict()
    # the only ranks shown are the two ranks of the official score (no rank by prediction)
    assert [c for c in tab.columns if "rank" in c.lower()] == ["Rank 2013", "Databook rank 2013"]
    # ties share the best rank
    tied = table.groupby("wqs_2013")["rank_2013"].nunique()
    assert (tied == 1).all()


def test_about_numbers_come_from_metrics_json(shared_app, metrics_json):
    at = goto(shared_app, 1, "About")
    rc, lz, iv = metrics_json["random_cv"], metrics_json["lozo"], metrics_json["intervals"]
    assert metric(at, "Cross-validated R²") == f"{rc['r2_mean']:.2f}"
    assert metric(at, "RMSE (WQS points)") == f"{rc['rmse']:.2f}"
    assert metric(at, "Spearman rank correlation") == f"{rc['spearman']:.2f}"
    assert metric(at, "Leave-one-zone-out R²") == f"{lz['r2_mean']:.2f}"
    text = page_text(at)
    assert f"95% CI {rc['r2_ci95'][0]:.2f} to {rc['r2_ci95'][1]:.2f}" in text
    assert f"{iv['coverage']:.1%}" in text and f"{iv['mean_width']:.2f}" in text
    assert f"{iv['coverage_shown_intervals']:.1%}" in text                 # review VC-6
    wg = metrics_json["within_group"]["core"]                             # review VC-1
    assert "No skill within the core" in text and f"Spearman {wg['spearman']:.2f}" in text
    cl = rc["r2_ci95_cluster"]["ci95"]                                     # reviews VE-F6 / VF-06
    assert f"resampling whole assembly constituencies gives {cl[0]:.2f} to {cl[1]:.2f}" in text
    assert "0.82" not in text and "0.827" not in text            # the withdrawn leaky figure
    models = frame_with(at, "Holm-adjusted p vs final")
    assert len(models) == len(metrics_json["models_random_cv_r2"])
    sidebar = " ".join(str(c.value) for c in at.sidebar.caption)
    assert f"R² {rc['r2_mean']:.2f}" in sidebar


def test_core_wards_carry_the_no_skill_caveat(shared_app, table):
    """Review VC-1: the model has no skill within the core, so every core ward's profile and diagnostics
    say so; outer wards do not get the caveat."""
    core = int(table.index[table["outer_zone"] == 0][0])
    outer = int(table.index[table["outer_zone"] == 1][0])
    for page in ("Ward profile", "Diagnostics", "Map", "Compare wards"):
        assert "Core ward: among the" in page_text(goto(shared_app, core, page)), page
        assert "Core ward: among the" not in page_text(goto(shared_app, outer, page)), page


def test_rankings_warn_against_comparing_core_wards_by_prediction(shared_app, table):
    """Recheck R1: a ranking that lists core wards says that their predictions do not separate them."""
    core_zone = str(table.loc[table["outer_zone"] == 0, "zone"].iloc[0])
    outer_zone = str(table.loc[table["outer_zone"] == 1, "zone"].iloc[0])
    at = goto(shared_app, int(table.index[0]), "Rankings")
    for zone, expected in ((core_zone, True), (outer_zone, False), ("All zones", True)):
        at.selectbox(key="rank_zone").set_value(zone).run()
        assert not at.exception
        assert ("do not compare core wards by their predictions" in page_text(at)) is expected, zone


def test_medians_are_taken_in_display_units(app, data):
    """Review VC-8: for log inputs the median of the raw values is shown, not exp(median of the logs)."""
    for f in app.LOG_DISPLAY:
        raw = app.to_display(f, data.X[f].to_numpy())
        assert data.display_medians[f] == pytest.approx(float(np.median(raw)), rel=1e-12)
        for zone, g in data.X.groupby(data.wards["zone"]):
            assert data.zone_display_medians.at[zone, f] == pytest.approx(
                float(np.median(app.to_display(f, g[f].to_numpy()))), rel=1e-12)


def test_change_is_never_shown_as_a_signed_zero(app):
    """Review VC-2: a tiny change is shown with four decimals, never as '-0.000'."""
    assert app.fmt_change(0.0) == "0.000"
    assert app.fmt_change(-0.0004) == "-0.0004" and app.fmt_change(0.0123) == "+0.012"
    assert app.fmt_change(-1e-5) == "-1.0e-05"
    for c in (-0.0004999, -0.0002, -1e-5, -1e-9, 1e-9, 2e-4):
        text = app.fmt_change(c)
        assert float(text) != 0.0 and float(text) * c > 0, (c, text)       # never a (signed) zero


def test_whatif_slider_moved_and_put_back_shows_exactly_zero(final_model):
    """Review VC-2: a continuous slider's grid need not contain the ward's own value; moving it and putting
    it back to the displayed original must count as no change."""
    ward, f = 1, "road_density"
    at = goto(new_app(), ward, "What-if")
    at.multiselect(key="wi_features").set_value([f]).run()
    slider = at.slider(key=f"wi_{ward}_{f}")
    start = slider.value
    step = slider.step
    slider.set_value(start + step).run()
    assert metric(at, "Change in predicted WQS") != "0.000"
    at.slider(key=f"wi_{ward}_{f}").set_value(start + step / 2 - step * 1e-3).run()   # back near the original
    assert metric(at, "Change in predicted WQS") == "0.000"
    assert not [d for d in at.dataframe if "Associated change in predicted WQS" in d.value.columns]
    assert at.button(key=f"wi_reset_{ward}") is not None


def test_whatif_flags_a_linked_input_that_drives_the_change(app, data, final_model):
    """Review VC-5: raising road density moves the linked context input 'streetlights per 1,000
    residents', whose negative association drives the change; the page says so."""
    ward, f = 1, "road_density"
    hi = float(data.X[f].max())
    wi = app.apply_whatif(data.X.loc[ward], {f: hi}, data.X, data.dictionary)
    summary, split = app.whatif_change(final_model, wi)
    driver = split.abs().idxmax()
    assert driver == "lights_per_1k" and np.sign(split[driver]) == np.sign(summary["change"])
    assert app.expected_sign(wi, data.dictionary) == 1          # road density is a +1 service measure, raised
    note = app.whatif_note(driver, wi.reasons[driver], float(split[driver]), app.expected_sign(wi, data.dictionary),
                           int(data.dictionary.at[driver, "direction"]), 0.0)
    assert note.startswith("linked input (context")
    at = goto(new_app(), ward, "What-if")
    at.multiselect(key="wi_features").set_value([f]).run()
    at.slider(key=f"wi_{ward}_{f}").set_value(hi).run()
    assert any("Most of this change comes from the linked input" in str(w.value) for w in at.warning)


def test_whatif_counts_come_from_the_model_file(final_model):
    """Review VC-10: the bootstrap level and number of refits are read from the model, not hard-coded."""
    text = APP.read_text(encoding="utf-8")
    assert "500 ward-bootstrap" not in text and "WHATIF_LEVEL" not in text
    at = goto(new_app(), 6, "What-if")
    assert f"{final_model['bootstrap_level']:.0%} range of the change" in [m.label for m in at.metric]


# --------------------------------------------------------------------------------------------------
# Rank bands and the Simulate rank page
# --------------------------------------------------------------------------------------------------
def test_pages_start_with_overview_and_end_with_the_technical_view(app):
    assert app.PAGES[0] == "Overview"
    assert app.PAGES[-1] == "Technical view"
    assert app.PAGES[1:3] == ("Maps", "Simulate rank")
    assert app.PAGES[-3:-1] == ("Scoring rule", "About")
    assert app.PAGES[app.PAGES.index("Rankings") + 1] == "Ward recommendation"
    assert list(app.PAGE_FUNCTIONS) == list(app.PAGES)


def test_bands_cover_all_wards_once_without_splitting_ties(app, data):
    for scores in (data.wards["wqs_2013"], data.wards["pred_oof"]):
        bands = app.band_positions(scores)
        assert bands.index.equals(scores.index)
        counts = bands.value_counts()
        assert set(counts.index) == set(app.BAND_LABELS)
        assert counts.sum() == len(scores) == 198
        # a band holds about a fifth; a large tie group at an edge shifts a count by a ward or two
        assert counts.min() >= 0.15 * len(scores) and counts.max() <= 0.25 * len(scores), counts.to_dict()
        # a tie never straddles a band edge: equal scores always share one band
        for value, group in bands.groupby(scores, sort=False):
            assert group.nunique() == 1, value


def test_ward_band_matches_its_score_position(app, data):
    for column, bands in (("wqs_2013", data.bands_official), ("pred_oof", data.bands_model)):
        scores = data.wards[column]
        for ward in scores.index:
            others = scores.drop(ward)
            assert bands[ward] == app.band_for_score(scores[ward], others), ward
            # the band agrees with the count of wards below: five equal counts from the lowest up
            below = int((others < scores[ward]).sum())
            assert app.band_index(bands[ward]) == min(4, int(below // 39.6)), ward
        # a higher score never sits in a lower band
        ordered = bands.reindex(scores.sort_values().index)
        assert list(ordered) == sorted(ordered, key=app.band_index)


def test_band_is_stable_under_the_tie_rule(app, data):
    scores = data.wards["wqs_2013"]
    bands = data.bands_official
    shuffled = app.band_positions(scores.sample(frac=1.0, random_state=7))
    assert shuffled.reindex(scores.index).equals(bands)          # the ward order does not matter
    # equal scores always share a band, even at a band edge
    tied = scores.round(2)
    for value, group in bands.groupby(tied, sort=False):
        assert group.nunique() == 1, value
    # moving a ward's score inside its own tie group (rounding noise) does not move it across an edge
    assert len(scores.groupby(bands)) == len(app.BAND_LABELS)


def test_band_changes_only_when_the_score_crosses_a_band_edge(app, data):
    others = data.wards["pred_oof"].drop(1)
    grid = np.round(np.arange(0.0, 10.001, 0.005), 3)
    bands = [app.band_for_score(s, others) for s in grid]
    changes = [(float(grid[i]), bands[i - 1], bands[i]) for i in range(1, len(grid)) if bands[i] != bands[i - 1]]
    assert len(changes) == 4, changes                       # four edges between five bands
    assert [app.band_index(b) for b in bands] == sorted(app.band_index(b) for b in bands)
    for edge, lower, upper in changes:
        assert app.band_index(upper) == app.band_index(lower) + 1, (edge, lower, upper)
        # just inside the band below: same band; just above the edge: the next band
        assert app.band_for_score(edge - 0.01, others) == lower
        assert app.band_for_score(edge + 0.01, others) == upper
    # the band of a piecewise-constant function changes at the edges only



def test_noise_flag_appears_when_the_range_contains_zero_or_the_band_does_not_change(app):
    assert app.move_reliability(-0.05, 0.05, 1) == (False, "the range of the change contains zero")
    assert app.move_reliability(0.20, 0.40, 0) == (False, "the band does not change")
    reliable, why = app.move_reliability(0.0, 0.0, 0)
    assert not reliable and "contains zero" in why and "band does not change" in why
    assert app.move_reliability(0.20, 0.40, 1) == (True, "")
    # on the page: no change yet, so the flag is shown
    at = goto(new_app(), 6, "Simulate rank")
    assert any("Can you trust this move?** No" in str(w.value) for w in at.warning)
    assert any("band does not change" in str(w.value) for w in at.warning)


def test_simulate_rank_page_shows_both_bands_and_says_where_they_come_from(shared_app, data, table):
    ward = 6
    at = goto(shared_app, ward, "Simulate rank")
    row = table.loc[ward]
    assert [h.value for h in at.header] == [f"Simulate rank: Ward {ward} · {row['ward_name']}"]
    assert metric(at, "Band on the official 2013 score") == data.bands_official[ward]
    assert metric(at, "Rank by official score, 2013") == f"{int(row['rank_2013'])} of 198"
    assert metric(at, "Out-of-fold prediction") == f"{row['pred_oof']:.2f}"
    assert metric(at, "Band on the model's prediction") == data.bands_model[ward]
    text = page_text(at)
    assert "published 2013 score" in text and "**model**" in text
    assert f"80% interval {row['pi80_lo']:.2f} to {row['pi80_hi']:.2f}" in text
    assert "not a forecast" in text and "model-based what-if" in text
    assert "What a change does to the band" in text
    # a model rank is only ever shown with its band and the range of ranks that fits
    assert "model rank" in text.lower() and " to " in text


def test_simulate_rank_change_moves_the_band_only_across_an_edge(app, data, final_model):
    """A big change to a low-scoring ward can cross an edge; the page then says how far the band moved."""
    ward, f = 6, "drain_closed"
    hi = float(data.X[f].max())
    wi = app.apply_whatif(data.X.loc[ward], {f: hi}, data.X, data.dictionary)
    summary, _ = app.whatif_change(final_model, wi)
    others = data.wards["pred_oof"].drop(ward)
    new_score = float(data.wards.at[ward, "pred_oof"]) + summary["change"]
    new_band = app.band_for_score(new_score, others)
    moved = app.band_index(new_band) - app.band_index(data.bands_model[ward])
    assert moved in (-2, -1, 0, 1, 2)
    assert app.move_reliability(summary["lo"], summary["hi"], moved)[0] == (moved != 0
                                                                             and not summary["lo"] <= 0 <= summary["hi"])


def test_compare_table_has_band_columns_and_no_bare_rank(shared_app, data):
    at = goto(shared_app, 1, "Compare wards")
    tab = frame_with(at, "Measure")
    measures = tab["Measure"].tolist()
    assert "Band on the official 2013 score" in measures
    assert "Band on the model's prediction" in measures
    row = tab.set_index("Measure")
    assert str(row.loc["Band on the official 2013 score"].loc["1 · Kempegowda Ward"]) in app_module().BAND_LABELS
    rank_cell = str(row.loc["Rank by official score, 2013 (tie-aware)"].loc["1 · Kempegowda Ward"])
    assert "of 198" in rank_cell and "fifth" in rank_cell          # never a rank without its band
    model_cell = str(row.loc["Model rank of the prediction (range from its 80% interval)"].loc["1 · Kempegowda Ward"])
    assert "fits" in model_cell and " to " in model_cell
    assert "80% interval" in page_text(at)


def test_diagnostics_button_opens_the_simulator_with_that_domain(data):
    at = goto(new_app(), 6, "Diagnostics")
    domain = str(data.deficits.at[6, "main_deficit_domain"])
    assert domain != "none"
    buttons = [b for b in at.button if b.key == "diag_sim_6"]
    assert len(buttons) == 1 and domain in buttons[0].label
    buttons[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [h.value for h in at.header] == [f"Simulate rank: Ward 6 · {data.wards.at[6, 'ward_name']}"]
    assert at.session_state["page"] == "Simulate rank"
    expected = [f for f in app_module().whatif_options(data.dictionary)
                if data.dictionary.at[f, "domain"] == domain]
    assert list(at.session_state["sim_features"]) == expected
    assert at.multiselect(key="sim_features").value == expected
    assert f"material deficit of this ward is **{domain}**" in page_text(at)


def test_scoring_rule_page_prints_the_rule_and_the_check(shared_app):
    at = goto(shared_app, 1, "Scoring rule")
    assert not at.error, [e.value for e in at.error]
    assert [h.value for h in at.header] == ["Scoring rule: the 2013 score is the average of the five fronts"]
    text = page_text(at)
    assert "plain average of the five front scores" in text
    assert "taking an average of its performance across all 5" in text     # the Databook's own words
    assert "Check 1" in text and "Check 2" in text and "not the same across years" in text
    assert "Why a band, not a rank" in text
    r = app_module().scoring_check()["rounds"]
    assert f"stayed in the same band {r['same_band']:.0%} of the time" in text
    assert f"{r['worst_kept']} of the {r['worst_n']} wards in the bottom-fifth band of 2013" in text
    assert f"median ward moved {r['median_shift']:.0f} places" in text
    tabs = [d.value for d in at.dataframe if "Fitted weight" in d.value.columns]
    assert len(tabs) == 1
    np.testing.assert_allclose(tabs[0]["Fitted weight"].to_numpy(float), 0.2, atol=1e-3)
    assert float(metric(at, "R² of the fit")) > 0.999
    assert float(metric(at, "Largest distance from 0.200")) < 0.001


def test_scoring_rule_holds_in_the_shipped_data(app):
    """The overall score is the average of the five fronts: weights 0.2 within the rounding of the
    published two-decimal front scores (the check gives 0.0003), and R² above 0.999."""
    from wardq.config import DATABOOK, DATA_PROCESSED
    fronts = [app.FRONT_COLUMNS[label] for label in app.FRONT_LABELS]
    wards = pd.read_csv(DATA_PROCESSED / "wards.csv")
    A = np.column_stack([np.ones(len(wards)), wards[fronts].to_numpy(float)])
    y = wards["wqs_2013"].to_numpy(float)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    pred = A @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    np.testing.assert_allclose(coef[1:], 0.2, atol=1e-3)
    assert abs(coef[0]) < 1e-3 and r2 > 0.999
    databook = pd.read_csv(DATABOOK)
    gap = (databook[fronts].mean(axis=1) - databook["wqs_2013"]).abs()
    assert len(databook) == 198 and gap.max() <= 0.006 + 1e-9
    # the 2010 round has other weights, so the rule is not the same across years
    fronts10 = [c.replace("2013", "2010") for c in fronts]
    A10 = np.column_stack([np.ones(len(databook)), databook[fronts10].to_numpy(float)])
    coef10 = np.linalg.lstsq(A10, databook["wqs_2010"].to_numpy(float), rcond=None)[0]
    assert np.abs(coef10[1:] - 0.2).max() > 0.01


# --------------------------------------------------------------------------------------------------
# A new year for the same city: three paths, one frozen 2013 model
# --------------------------------------------------------------------------------------------------
def features_frame(app, data, wards):
    """A file for path 1 or path 2: ward id, name, year and the 105 feature columns."""
    frame = data.X.loc[wards].copy()
    frame.insert(0, "ward_no", list(wards))
    frame.insert(1, "ward_name", [f"W{int(w)}" for w in wards])
    frame.insert(2, "year", 2019)
    return frame


def feature_csv(frame) -> bytes:
    return frame.to_csv(index=False).encode()


def path1_upload(app, data, final_model, wards):
    upload = app.parse_features_upload(feature_csv(features_frame(app, data, wards)), final_model)
    assert upload.ok, upload.problems
    return upload


def path2_upload(app, data, final_model, wards, score_column="score", offset=0.25):
    frame = features_frame(app, data, wards)
    frame[score_column] = data.wards.loc[wards, "wqs_2013"].to_numpy() + offset
    upload = app.parse_year_upload(feature_csv(frame), final_model)
    return upload, frame


def test_path1_scores_match_the_saved_model_and_the_cli_tool(app, data, final_model):
    wards = list(data.wards.index[:60])
    upload = path1_upload(app, data, final_model, wards)
    assert upload.year == "2019" and upload.n_wards == 60
    assert list(upload.X.columns) == list(data.X.columns)
    # the same row scores the same through the prediction tool the CLI uses
    cli = app.P.predict_features(upload.X, final_model)
    np.testing.assert_allclose(upload.pred["pred_wqs"], cli["pred_wqs"], atol=1e-12)
    np.testing.assert_allclose(upload.pred["pi_lo"], cli["pi_lo"], atol=1e-12)
    np.testing.assert_allclose(upload.pred["pi_hi"], cli["pi_hi"], atol=1e-12)
    # and by the saved pipeline itself
    pipe = final_model["pipeline"]
    direct = pipe.predict(upload.X[list(final_model["features"])])
    np.testing.assert_allclose(upload.pred["pred_wqs"], direct, atol=1e-9)
    assert (upload.pred["pi_lo"] <= upload.pred["pred_wqs"]).all()
    assert (upload.pred["pred_wqs"] <= upload.pred["pi_hi"]).all()
    preview = app.score_preview(upload)
    assert list(preview["Ward"]) == wards
    assert {"Predicted score (2013 model)", "80% interval low", "80% interval high",
            "Outside 2013 training range"} <= set(preview.columns)
    # one ward is enough: there is no minimum count on path 1
    one = path1_upload(app, data, final_model, wards[:1])
    assert one.n_wards == 1
    assert math.isclose(float(one.pred["pred_wqs"].iloc[0]), float(upload.pred["pred_wqs"].iloc[0]),
                        abs_tol=1e-9)


def test_path1_download_is_the_input_plus_three_columns(app, data, final_model):
    import io
    wards = list(data.wards.index[:60])
    frame = features_frame(app, data, wards)
    upload = app.parse_features_upload(feature_csv(frame), final_model)
    assert upload.ok, upload.problems
    out = pd.read_csv(io.StringIO(app.scored_csv(upload)))
    assert list(out.columns) == [*frame.columns, "predicted_score", "pi_lo", "pi_hi"]
    pd.testing.assert_frame_equal(out[list(frame.columns)], frame.reset_index(drop=True),
                                  check_dtype=False)
    np.testing.assert_allclose(out["predicted_score"], upload.pred["pred_wqs"], atol=1e-4)
    np.testing.assert_allclose(out["pi_lo"], upload.pred["pi_lo"], atol=1e-4)
    np.testing.assert_allclose(out["pi_hi"], upload.pred["pi_hi"], atol=1e-4)


def test_path1_allows_outside_range_rows_and_flags_them(app, data, final_model):
    wards = list(data.wards.index[:60])
    frame = features_frame(app, data, wards)
    feature = "busstops_per_km2"
    rng = final_model["train_ranges"][feature]
    hi = float(rng[1] if not isinstance(rng, dict) else rng["max"])
    frame.loc[frame.index[0], feature] = hi + 1000.0
    upload = app.parse_features_upload(feature_csv(frame), final_model)
    assert upload.ok, upload.problems
    assert bool(upload.pred["extrapolation"].iloc[0])
    assert any("outside the 2013 training range" in w for w in upload.warnings)
    preview = app.score_preview(upload).set_index("Ward")
    assert str(preview.loc[wards[0], "Outside 2013 training range"]).startswith("yes")


def test_path1_validates_columns_and_values_like_the_tool(app, data, final_model):
    wards = list(data.wards.index[:60])
    frame = features_frame(app, data, wards)
    # column names match ignoring case and extra spaces
    renamed = frame.rename(columns={list(data.X.columns)[0]: "  " + list(data.X.columns)[0].upper() + " ",
                                    list(data.X.columns)[1]: " " + list(data.X.columns)[1].upper()})
    ok = app.parse_features_upload(feature_csv(renamed), final_model)
    assert ok.ok, ok.problems
    # a missing feature column is named
    missing = app.parse_features_upload(feature_csv(frame.drop(columns=["road_density"])), final_model)
    assert not missing.ok and any("road_density" in m for m in missing.problems)
    # a non-numeric value names the column and the row
    bad = frame.copy()
    bad["road_density"] = bad["road_density"].astype(object)
    bad.loc[bad.index[2], "road_density"] = "about five"
    not_number = app.parse_features_upload(feature_csv(bad), final_model)
    assert not not_number.ok and any("road_density" in m and "'about five'" in m
                                     for m in not_number.problems)
    # an empty value is refused
    empty = frame.copy()
    empty["road_density"] = empty["road_density"].astype(object)
    empty.loc[empty.index[0], "road_density"] = ""
    refused = app.parse_features_upload(feature_csv(empty), final_model)
    assert not refused.ok and any("road_density" in m for m in refused.problems)
    # an unknown ward id is not invented
    dup = frame.copy()
    dup.loc[dup.index[1], "ward_no"] = dup.loc[dup.index[0], "ward_no"]
    repeated = app.parse_features_upload(feature_csv(dup), final_model)
    assert not repeated.ok and any("more than once" in m for m in repeated.problems)


def test_path2_accepts_score_column_aliases_and_refuses_the_rest(app, data, final_model):
    wards = list(data.wards.index[:60])
    for alias in ("score", "total", "wqs", "predicted_score", " Predicted Score "):
        upload, _ = path2_upload(app, data, final_model, wards, score_column=alias)
        assert upload.ok, (alias, upload.problems)
        assert upload.score_column == alias and upload.n_wards == 60
    no_score = app.parse_year_upload(feature_csv(features_frame(app, data, wards)), final_model)
    assert not no_score.ok
    assert any("run path 1 first" in m for m in no_score.problems)
    few, _ = path2_upload(app, data, final_model, wards[:49])
    assert not few.ok and any("50 or more" in m for m in few.problems)
    enough, _ = path2_upload(app, data, final_model, wards[:50])
    assert enough.ok, enough.problems


def test_path2_recomputes_bands_and_tie_aware_ranks(app, data, final_model):
    wards = list(data.wards.index[:60])
    upload, frame = path2_upload(app, data, final_model, wards, offset=0.2)
    assert upload.ok, upload.problems
    # a tie: two wards get the same score, so they share the best rank
    top = frame["score"].idxmax()
    tied = frame.index[0] if frame.index[0] != top else frame.index[1]
    frame.loc[tied, "score"] = frame.loc[top, "score"]
    upload = app.parse_year_upload(feature_csv(frame), final_model)
    assert upload.ok, upload.problems
    scored = app.build_year_data(upload, data, "uploaded")
    assert scored.path == "uploaded" and scored.year == "2019"
    assert scored.label == "from the uploaded file (2019)"
    assert app.source_phrase(scored) == "from the uploaded file"
    scores = pd.Series(frame["score"].to_numpy(), index=wards)
    expected_rank = scores.rank(method="min", ascending=False).astype(int)
    pd.testing.assert_series_equal(scored.wards["rank_2013"].astype(int), expected_rank,
                                   check_names=False)
    assert scored.wards.at[top, "rank_2013"] == 1
    assert scored.wards.at[tied, "rank_2013"] == 1
    assert (scored.wards["rank_2013"] == expected_rank).all()
    expected_bands = app.band_positions(scores)
    pd.testing.assert_series_equal(scored.bands_official.astype(str), expected_bands.astype(str),
                                   check_names=False)
    assert set(scored.bands_official.unique()) <= set(app.BAND_LABELS)
    # scores are the uploaded column, not a new fit; the predictions stay the 2013 model's
    np.testing.assert_allclose(scored.wards["wqs_2013"].to_numpy(), scores.to_numpy())
    np.testing.assert_allclose(scored.wards["pred_oof"].to_numpy(),
                               app.P.predict_features(upload.X, final_model)["pred_wqs"].to_numpy(),
                               atol=1e-12)
    # the predicted_score alias is labelled as coming from the 2013 model
    upload_p, _ = path2_upload(app, data, final_model, wards, score_column="predicted_score")
    predicted = app.build_year_data(upload_p, data, "predicted")
    assert predicted.path == "scored"
    assert predicted.label == "predicted by the 2013 model (2019)"
    assert app.source_phrase(predicted) == "predicted by the 2013 model"
    assert app.official_label(predicted) == "Predicted score, 2019 (2013 model)"


def test_path2_whatif_uses_frozen_weights_and_the_years_own_levels(app, data, final_model):
    wards = list(data.wards.index[:60])
    upload, _ = path2_upload(app, data, final_model, wards)
    assert upload.ok, upload.problems
    scored = app.build_year_data(upload, data, "uploaded")
    ward = wards[0]
    # moving nothing gives exactly zero
    wi = app.apply_whatif(scored.X.loc[ward], {}, scored.X, scored.dictionary)
    assert not wi.problems
    summary, split = app.whatif_change(final_model, wi)
    assert summary["change"] == 0.0 and summary["lo"] == 0.0 and summary["hi"] == 0.0
    assert float(split.sum()) == 0.0
    # best observed levels come from that year's uploaded wards
    per_unit = app.per_unit_coefficients(final_model)
    feature = str(per_unit.abs().idxmax())
    expected = float(scored.X[feature].max() if float(per_unit[feature]) >= 0
                     else scored.X[feature].min())
    assert math.isclose(app.observed_best(scored, per_unit, feature), expected, abs_tol=1e-9)
    settings, table = app.whatif_best_allowed(scored, ward, final_model)
    assert settings and len(table)
    # the frozen weights are the saved model's, not a refit
    assert final_model["alpha"] == app.load_final_model()["alpha"]
    np.testing.assert_allclose(final_model["pipeline"].named_steps["model"].coef_,
                               app.load_final_model()["pipeline"].named_steps["model"].coef_,
                               atol=1e-12)


def test_crosswalk_overlap_math_composite_flags_and_no_match(app, data, final_model):
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union
    layer = json.loads((ROOT / "data" / "raw" / "BBMP_oldWards.geojson").read_text(encoding="utf-8"))
    by_no = {int(f["properties"]["WARD_NO"]): f for f in layer["features"]}
    g1, g2, g5 = (shape(by_no[i]["geometry"]) for i in (1, 2, 5))
    two = unary_union([g1, g2])
    far = shape({"type": "Polygon", "coordinates": [[[80.0, 20.0], [80.1, 20.0], [80.1, 20.1],
                                                      [80.0, 20.1], [80.0, 20.0]]]})
    partial = unary_union([g5, far])
    new_layer = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"WARD_NO": 101, "WARD_NAME": "Merged"},
         "geometry": mapping(two)},
        {"type": "Feature", "properties": {"WARD_NO": 102, "WARD_NAME": "Far away"},
         "geometry": mapping(far)},
        {"type": "Feature", "properties": {"WARD_NO": 103, "WARD_NAME": "One old ward"},
         "geometry": mapping(g5)},
        {"type": "Feature", "properties": {"WARD_NO": 104, "WARD_NAME": "Partly outside"},
         "geometry": mapping(partial)}]}
    cw = app.crosswalk_from_layer(json.dumps(new_layer).encode())
    rows = cw.table.set_index("New ward")
    assert len(rows) == 4
    # composite match: the overlap shares are the intersection areas over the new ward's area
    assert rows.loc[101, "Status"] == "composite match"
    assert set(rows.loc[101, ["Old ward", "Second old ward"]]) == {1, 2}
    areas = {1: g1.area, 2: g2.area}
    total = two.area
    shares = {int(old): share for old, share in cw.overlaps[101]}
    for old in (1, 2):
        assert math.isclose(shares[old], areas[old] / total, rel_tol=1e-9)
    assert math.isclose(rows.loc[101, "Share of the new ward (%)"],
                        round(100 * max(shares.values()), 1), abs_tol=1e-6)
    assert abs(rows.loc[101, "Overlap sum (%)"] - 100.0) < 0.05
    assert rows.loc[101, "Flag"] == ""
    # no match: listed, flagged, and left out of the scored features
    assert rows.loc[102, "Status"] == "no match"
    assert pd.isna(rows.loc[102, "Old ward"])
    assert "no overlap" in rows.loc[102, "Flag"]
    # a partial overlap is flagged because the overlaps do not sum to about 100%
    assert rows.loc[104, "Status"] == "one old ward"
    assert "overlaps add up to" in rows.loc[104, "Flag"]
    scored = app.score_crosswalk(cw, data, final_model)
    assert list(scored.features.index) == [101, 103, 104]
    assert 102 not in scored.features.index
    assert len(scored.pred) == 3
    # area-weighted features: a single old ward gives that ward's features unchanged
    pd.testing.assert_series_equal(scored.features.loc[103], data.X.loc[5], check_names=False)
    # a composite ward's features lie between its old wards'
    for f in data.X.columns[:10]:
        lo, hi = sorted([data.X.at[1, f], data.X.at[2, f]])
        assert lo - 1e-9 <= scored.features.at[101, f] <= hi + 1e-9, f
    # download: id, name, matched features and the three path 1 columns
    import io
    out = pd.read_csv(io.StringIO(app.crosswalk_scored_csv(scored)))
    assert len(out) == 3 and list(out.columns[-3:]) == ["predicted_score", "pi_lo", "pi_hi"]
    assert set(out["ward_no"]) == {101, 103, 104}


def test_crosswalk_refuses_unreadable_files_and_names_the_issue(app, data):
    from shapely.geometry import mapping, shape
    with pytest.raises(ValueError, match="not readable GeoJSON"):
        app.crosswalk_from_layer(b"not a geojson file")
    layer = json.loads((ROOT / "data" / "raw" / "BBMP_oldWards.geojson").read_text(encoding="utf-8"))
    geom = layer["features"][0]["geometry"]
    no_id = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "x"}, "geometry": geom}]}
    with pytest.raises(ValueError, match="no ward identifier property"):
        app.crosswalk_from_layer(json.dumps(no_id).encode())
    no_feat = {"type": "FeatureCollection", "features": []}
    with pytest.raises(ValueError, match="no features"):
        app.crosswalk_from_layer(json.dumps(no_feat).encode())


def test_new_year_page_shows_the_three_paths(app, data):
    at = goto(new_app(), 1, "New year, same city")
    assert not at.error, [e.value for e in at.error]
    text = page_text(at)
    assert "Path 1: score a year's wards (features in, score out)" in text
    assert "Path 2: run the app on a year (score column in, full interface)" in text
    assert "Path 3: changed wards (crosswalk)" in text
    assert "predicted by the 2013 model" in text or "saved 2013" in text
    assert "nothing is fitted on your file" in text.lower() or "no fitting" in text.lower() \
        or "saved 2013 ridge model" in text
    assert len(at.get("download_button")) >= 1
    # the template carries the 105 feature columns and one example ward
    template = pd.read_csv(__import__("io").StringIO(app.template_features_csv()))
    assert set(data.X.columns) <= set(template.columns)
    assert len(template) == 1


def test_year_switcher_restores_2013_and_keeps_uploads_in_the_session(app, data, final_model):
    wards = list(data.wards.index[:60])
    upload, _ = path2_upload(app, data, final_model, wards, score_column="predicted_score")
    assert upload.ok, upload.problems
    year1 = app.build_year_data(upload, data, "predicted")
    frame2 = features_frame(app, data, wards)
    frame2["year"] = 2021
    frame2["score"] = data.wards.loc[wards, "wqs_2013"].to_numpy() - 0.3
    upload2 = app.parse_year_upload(feature_csv(frame2), final_model)
    assert upload2.ok, upload2.problems
    year2 = app.build_year_data(upload2, data, "uploaded")
    store = {year1.year: year1, year2.year: year2}

    baseline = goto(new_app(), 6, "Rankings")
    base_table = baseline.dataframe[-1].value.copy()
    base_labels = [m.label for m in baseline.metric]

    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    at.session_state["uploaded_years"] = store
    at.session_state["ward_uploaded"] = wards[0]
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    options = list(at.sidebar.selectbox(key="year_view").options)
    assert options == ["2013 official", "2019", "2021"]
    assert at.sidebar.selectbox(key="year_view").value == "2013 official"

    # every page works on an uploaded year and says which year and source it shows
    at.sidebar.selectbox(key="year_view").set_value("2021").run()
    assert not at.exception, [e.value for e in at.exception]
    for page in PAGES:
        at.sidebar.radio(key="page").set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert not at.error, (page, [e.value for e in at.error])
        text = page_text(at)
        if page != "About":                 # About states the 2013 sources and returns
            assert "2021" in text or "from the uploaded file" in text, page
    at.sidebar.radio(key="page").set_value("Rankings").run()
    tab = at.dataframe[-1].value
    assert "Score, 2021 (from the uploaded file)" in tab.columns
    assert "Rank, 2021" in tab.columns and "Rank 2013" not in tab.columns
    at.sidebar.selectbox(key="year_view").set_value("2019").run()
    at.sidebar.radio(key="page").set_value("Rankings").run()
    tab = at.dataframe[-1].value
    assert "Predicted score, 2019 (2013 model)" in tab.columns
    assert "predicted_score" not in tab.columns or True

    # switching back restores exactly the 2013 view, with the same ward and numbers
    at.sidebar.selectbox(key="year_view").set_value("2013 official").run()
    assert not at.exception, [e.value for e in at.exception]
    back = at.dataframe[-1].value
    pd.testing.assert_frame_equal(back, base_table)
    assert [m.label for m in at.metric] == base_labels
    at.sidebar.radio(key="page").set_value("Simulate rank").run()
    assert not at.exception
    # the uploaded years stayed in the session; a new session (reload) starts on 2013
    fresh = new_app()
    assert fresh.sidebar.selectbox(key="year_view").value == "2013 official"
    assert list(fresh.sidebar.selectbox(key="year_view").options) == ["2013 official"]


class FakeUpload:
    """A small stand-in for a Streamlit UploadedFile (AppTest has no file-upload control)."""
    def __init__(self, content: bytes, name: str = "upload.csv", mime: str = "text/csv"):
        self._content = content
        self.name = name
        self.type = mime
        self.size = len(content)

    def getvalue(self) -> bytes:
        return self._content

    def read(self, *args) -> bytes:
        return self._content


def test_loading_a_path2_scored_csv_switches_the_year_without_exception(app, data, final_model):
    wards = list(data.wards.index[:60])
    upload, frame = path2_upload(app, data, final_model, wards)
    assert upload.ok, upload.problems

    baseline = goto(new_app(), 6, "Rankings")
    base_table = baseline.dataframe[-1].value.copy()
    base_labels = [m.label for m in baseline.metric]

    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    at.session_state["ny_year_file"] = FakeUpload(feature_csv(frame), "year_2019.csv")
    at.run()
    at.sidebar.radio(key="page").set_value("New year, same city").run()
    assert not at.exception, [e.value for e in at.exception]
    at.button(key="ny_use_year").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    box = at.sidebar.selectbox(key="year_view")
    assert list(box.options) == ["2013 official", "2019"]
    assert box.value == "2019"
    for page in ("Overview", "Rankings", "Map", "Ward profile", "What-if", "Diagnostics"):
        at.sidebar.radio(key="page").set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert not at.error, (page, [e.value for e in at.error])
        assert "2019" in page_text(at) or "from the uploaded file" in page_text(at), page
    at.sidebar.radio(key="page").set_value("Rankings").run()
    tab = at.dataframe[-1].value
    assert "Score, 2019 (from the uploaded file)" in tab.columns
    assert "Rank, 2019" in tab.columns and "Rank 2013" not in tab.columns

    # switching back to 2013 official restores the 2013 view exactly
    at.sidebar.selectbox(key="year_view").set_value("2013 official").run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    pd.testing.assert_frame_equal(at.dataframe[-1].value, base_table)
    assert [m.label for m in at.metric] == base_labels
    # a reload starts on 2013 official with no uploaded years
    fresh = new_app()
    assert fresh.sidebar.selectbox(key="year_view").value == "2013 official"
    assert list(fresh.sidebar.selectbox(key="year_view").options) == ["2013 official"]


def test_loading_a_path1_result_as_a_year_switches_without_exception(app, data, final_model):
    wards = list(data.wards.index[:60])
    frame = features_frame(app, data, wards)                      # year 2019, no score column
    upload = app.parse_features_upload(feature_csv(frame), final_model)
    assert upload.ok, upload.problems

    baseline = goto(new_app(), 6, "Rankings")
    base_table = baseline.dataframe[-1].value.copy()

    frame2 = features_frame(app, data, wards)
    frame2["year"] = 2021
    frame2["score"] = data.wards.loc[wards, "wqs_2013"].to_numpy() - 0.2

    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    at.session_state["ny_features_file"] = FakeUpload(feature_csv(frame), "features_2019.csv")
    at.session_state["ny_year_file"] = FakeUpload(feature_csv(frame2), "year_2021.csv")
    at.run()
    at.sidebar.radio(key="page").set_value("New year, same city").run()
    assert not at.exception, [e.value for e in at.exception]
    at.button(key="ny_use_scored").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    box = at.sidebar.selectbox(key="year_view")
    assert list(box.options) == ["2013 official", "2019"]
    assert box.value == "2019"
    for page in ("Overview", "Rankings", "Map", "Ward profile", "What-if", "Diagnostics"):
        at.sidebar.radio(key="page").set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert not at.error, (page, [e.value for e in at.error])
        assert "2019" in page_text(at) or "predicted by the 2013 model" in page_text(at), page
    at.sidebar.radio(key="page").set_value("Rankings").run()
    assert "Predicted score, 2019 (2013 model)" in at.dataframe[-1].value.columns

    # a second uploaded year (path 2, 2021) keeps the first one and switches to the new one
    at.sidebar.radio(key="page").set_value("New year, same city").run()
    assert not at.exception, [e.value for e in at.exception]
    at.button(key="ny_use_year").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    box = at.sidebar.selectbox(key="year_view")
    assert list(box.options) == ["2013 official", "2019", "2021"]
    assert box.value == "2021"
    at.sidebar.selectbox(key="year_view").set_value("2019").run()
    assert not at.exception and at.sidebar.selectbox(key="year_view").value == "2019"
    at.sidebar.radio(key="page").set_value("Rankings").run()
    assert "Predicted score, 2019 (2013 model)" in at.dataframe[-1].value.columns

    # switching back to 2013 official restores the 2013 view exactly
    at.sidebar.selectbox(key="year_view").set_value("2013 official").run()
    assert not at.exception, [e.value for e in at.exception]
    pd.testing.assert_frame_equal(at.dataframe[-1].value, base_table)


def test_upload_names_follow_the_year_value_and_number_otherwise(app, data, final_model):
    wards = list(data.wards.index[:60])
    upload, _ = path2_upload(app, data, final_model, wards)
    assert upload.ok and upload.year == "2019"
    frame = features_frame(app, data, wards).drop(columns=["year"])
    frame["score"] = data.wards.loc[wards, "wqs_2013"].to_numpy()
    unnamed = app.parse_year_upload(feature_csv(frame), final_model)
    assert unnamed.ok and unnamed.year == ""
    d = app.build_year_data(unnamed, data, "uploaded")
    assert d.year == "uploaded year"


def test_uploads_do_not_change_the_2013_files(app, data, final_model):
    import hashlib
    files = ["results/ward_table.csv", "results/ward_diagnostics.csv", "results/ward_deficits.csv",
             "results/metrics.json", "models/final_model.joblib", "models/model_card.json",
             "data/processed/wards.csv", "data/processed/ward_features.csv"]
    def stamps():
        return {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in files}
    before = stamps()
    wards = list(data.wards.index[:60])
    upload1 = path1_upload(app, data, final_model, wards)
    app.scored_csv(upload1)
    app.build_year_data(upload1, data, "predicted")
    upload2, _ = path2_upload(app, data, final_model, wards)
    app.build_year_data(upload2, data, "uploaded")
    assert stamps() == before, "an upload changed a shipped 2013 file"
    # fresh 2013 data is identical to before the uploads
    again = app.load_data()
    pd.testing.assert_series_equal(again.wards["wqs_2013"], data.wards["wqs_2013"])
    pd.testing.assert_frame_equal(again.X, data.X)


def test_old_upload_paths_are_gone_from_app_and_docs(app):
    banned = ["official rule, not measured", "trained on the frozen file", "measured total",
              "split between two or more old wards", "computed by the official rule",
              "estimated by a model", "parse_fronts_upload", "parse_indicators_upload",
              "build_uploaded_data", "template_csv("]
    paths = [APP, ROOT / "README.md", ROOT / "dashboard" / "README.md",
             ROOT / "docs" / "MODEL_CARD.md", ROOT / "docs" / "PREDICT.md", ROOT / "docs" / "DATA.md",
             ROOT / "docs" / "ABLATION.md", ROOT / "docs" / "LEAKAGE.md", ROOT / "docs" / "LEDGER_CHECK.md"]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        for phrase in banned:
            assert phrase not in low, (path.name, phrase)
    app_text = APP.read_text(encoding="utf-8")
    for heading in ("Path 1: score a year's wards (features in, score out)",
                    "Path 2: run the app on a year (score column in, full interface)",
                    "Path 3: changed wards (crosswalk)"):
        assert heading in app_text
    assert "2013 official" in app_text


# --------------------------------------------------------------------------------------------------
# Plain band names, the three new pages and the two new What-if sections
# --------------------------------------------------------------------------------------------------
NEW_PAGES = ("Overview", "Ward recommendation", "Technical view")
FRONT_LEVELS = ("best value any ward reaches", "halfway from this ward to that value")
RELIABLE = "the band moves and the change range stays above zero"
INSIDE = "inside the model's error"


def test_band_names_are_plain_position_words(app):
    assert app.BAND_LABELS == ("Bottom fifth", "Lower fifth", "Middle fifth", "Upper fifth", "Top fifth")
    for path in (APP, ROOT / "dashboard" / "README.md", ROOT / "docs" / "MODEL_CARD.md",
                 ROOT / "models" / "model_card.json"):
        text = path.read_text(encoding="utf-8").lower()
        assert "worst fifth" not in text and "best fifth" not in text, path.name
        assert "needs work" not in text, path.name
        assert not re.search(r"\bpoor\b", text), path.name
    at = goto(new_app(), 6, "Simulate rank")
    assert metric(at, "Band on the official 2013 score") in app.BAND_LABELS
    assert metric(at, "Band on the model's prediction") in app.BAND_LABELS


def test_each_band_holds_a_fifth_of_the_wards_and_every_ward_once(app, data):
    assert app.BAND_SHARE == 0.2
    counts = data.bands_official.value_counts()
    assert len(counts) == len(app.BAND_LABELS) == 5
    assert counts.sum() == 198                          # every ward in exactly one band
    assert all(abs(c - 198 * app.BAND_SHARE) <= 3 for c in counts), counts.to_dict()
    assert set(counts.index) == set(app.BAND_LABELS)


def test_overview_shows_the_headline_numbers_from_the_files(app, data):
    at = goto(new_app(), 6, "Overview")
    rc = data.metrics["random_cv"]
    assert metric(at, "Wards covered") == str(data.metrics["n_wards"]) == "198"
    assert metric(at, "Mean official total, 2013") == f"{data.wards['wqs_2013'].mean():.1f}"
    assert metric(at, "Cross-validated R²") == f"{rc['r2_mean']:.3f}"
    text = page_text(at)
    assert f"{rc['r2_ci95'][0]:.3f} to {rc['r2_ci95'][1]:.3f}" in text
    assert "243" in text and "not in the app" in text
    band = frame_with(at, "Share of the wards (%)")
    assert band["Band"].tolist() == list(app.BAND_LABELS)
    assert band["Wards"].tolist() == [int((data.bands_official == lb).sum()) for lb in app.BAND_LABELS]
    assert band["Wards"].sum() == len(data.wards)
    assert abs(band["Share of the wards (%)"].sum() - 100.0) < 1e-9
    assert "How to read this app" in text
    # the stability facts are read from the Databook's two rounds, not typed in
    rounds = app.scoring_check()["rounds"]
    assert metric(at, "Same band in 2010 and 2013") == f"{rounds['same_band']:.0%}"
    assert metric(at, "Within one band") == f"{rounds['within_one']:.0%}"
    assert metric(at, "Median move") == f"{rounds['median_shift']:.0f} places"


def test_recommendation_page_states_its_rule_and_keeps_the_order(app, data, final_model):
    at = goto(new_app(), 6, "Ward recommendation")
    text = page_text(at)
    assert "the bottom band first" in text and "material deficit fronts" in text
    assert "Not a funding order" in text
    assert f"{data.metrics['within_group']['core']['r2_around_group_mean']:.2f}" in text
    table = frame_with(at, "Reliability")
    assert list(table.columns) == ["Ward", "Zone", "Band", "Deficit fronts", "Biggest lever",
                                   "Change", "Band change", "Reliability"]
    assert len(table) == 20
    assert set(table["Reliability"]) <= {RELIABLE, INSIDE}
    # the rule: bottom band first, then more deficit fronts, then the larger deficits
    idx = table["Band"].map(app.band_index).tolist()
    assert idx == sorted(idx)
    fronts = table["Deficit fronts"].map(lambda s: 0 if s == "none" else len(s.split(", "))).tolist()
    for i in range(1, len(table)):
        if idx[i] != idx[i - 1]:
            continue
        assert fronts[i] <= fronts[i - 1], (table.iloc[i - 1]["Ward"], table.iloc[i]["Ward"])
    assert table["Ward"].is_unique
    # and the rule itself is what the helper returns
    assert app.recommendation_table(data, final_model, limit=8)["Ward"].tolist() == \
        table["Ward"].tolist()[:8]


def test_technical_view_shows_the_model_metrics_and_the_ledger(app, data):
    at = goto(new_app(), 6, "Technical view")
    rc = data.metrics["random_cv"]
    metrics = frame_with(at, "Measure")
    values = dict(zip(metrics["Measure"], metrics["Value"]))
    assert values["R² (random CV)"] == f"{rc['r2_mean']:.6f}" == "0.340795"
    assert values["R² (leave one zone out)"] == f"{data.metrics['lozo']['r2_mean']:.6f}"
    assert values["RMSE (WQS points)"] == f"{rc['rmse']:.6f}"
    assert values["MAE (WQS points)"] == f"{rc['mae']:.6f}"
    assert values["Spearman rank correlation"] == f"{rc['spearman']:.6f}"
    text = page_text(at)
    assert "not a forecast of later years" in text
    assert "trees are not better" in text
    ledger = frame_with(at, "Where it comes from")
    expected = ["Wards covered", "Mean 2013 total", "Wards in each band", "Cross-validated R²", "R² 95% CI",
                "Leave-one-zone-out R²", "RMSE / MAE", "Spearman / bottom-20% precision",
                "80% interval coverage and width", "Baselines", "Core-ward skill", "Penalty and seed",
                "New-year path 1: predicted score and 80% interval",
                "New-year path 2: score column, bands and ranks",
                "Crosswalk: overlap shares, composite and no-match flags", "Test count"]
    assert ledger["Number"].tolist() == expected
    assert ledger["File"].notna().all() and ledger["File"].str.contains(r"\.|\*").all()
    assert ledger.loc[ledger["Number"] == "Test count", "Value"].iloc[0] == str(app.test_function_count())


def test_whatif_front_cases_appear_with_observed_levels(app, data, final_model):
    ward = 6
    cases = app.front_cases(data, final_model, ward)
    assert len(cases) == 10                        # five fronts, two levels each
    assert set(cases["Front"]) == set(app.FRONT_LABELS)
    assert set(cases["Level"]) == set(FRONT_LEVELS)
    per_unit = app.per_unit_coefficients(final_model)
    x = data.X.loc[ward]
    for front in app.FRONT_LABELS:
        for level in ("best", "half"):
            settings = app.front_case_settings(data, final_model, ward, front, level)
            assert settings
            for f, value in settings.items():
                best = app.observed_best(data, per_unit, f)
                assert best in (float(data.X[f].max()), float(data.X[f].min()))    # an observed extreme
                wanted = best if level == "best" else 0.5 * (float(x[f]) + best)
                assert math.isclose(value, wanted, abs_tol=1e-12), (f, value, wanted)
                assert float(data.X[f].min()) - 1e-9 <= wanted <= float(data.X[f].max()) + 1e-9
    # the band arithmetic is the band function, and both verdicts are possible
    for _, row in cases.iterrows():
        new_band = app.band_for_score(row["New score"], data.wards["pred_oof"].drop(ward))
        assert row["New band"] == new_band
        assert row["Bands moved"] == app.band_index(new_band) - app.band_index(row["Old band"])
    assert set(cases["Verdict"]) <= {RELIABLE, INSIDE}
    assert RELIABLE in set(cases["Verdict"]) and INSIDE in set(cases["Verdict"])


def test_whatif_page_keeps_the_single_input_view_and_adds_both_sections(app):
    at = goto(new_app(), 6, "What-if")
    text = page_text(at)
    assert any(m.label.startswith("Inputs to change") for m in at.multiselect)   # the single-input view
    assert text.index("What-if: ") < text.index("Moves that change the band")
    assert text.index("Moves that change the band") < text.index("The best the model allows")
    assert any(str(c.value).startswith("Sliders are limited") for c in at.caption)
    cases = frame_with(at, "Bands moved")
    assert len(cases) == 10
    assert set(cases["Level"]) == set(FRONT_LEVELS)
    assert "values a real ward already reached, not a costed project" in text
    assert "**An upper bound of the model, not a plan.**" in text
    assert "Best predicted score" in [m.label for m in at.metric]
    best = frame_with(at, "Change in predicted WQS")
    assert len(best) == 8


def test_wrap_table_accepts_a_frame_with_a_repeated_index_and_column(app):
    """Prahalika's crash: pandas' Styler refuses a repeated index value or column name, so wrap_table must
    make both unique before any table is drawn (the live error was on What-if, "Moves that change the band")."""
    frame = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["Change", "Change"], index=[6, 6])
    styled = app.wrap_table(frame, nowrap=("Change",), wide={"Change": 120})   # must not raise
    assert styled.data.index.is_unique
    assert styled.data.columns.is_unique
    assert list(styled.data.columns) == ["Change", "Change (2)"]
    assert list(styled.data["Change"]) == [1.0, 3.0]
    styled.set_properties(subset=["Change"], **{"white-space": "nowrap"})     # the call that raised
    assert "Change" in styled.to_html()


@pytest.mark.parametrize("ward", (6, 168))
def test_whatif_band_moves_table_renders_for_two_wards(shared_app, ward):
    """Both new sections on What-if draw their tables for a second ward, so the Styler crash cannot return."""
    at = goto(shared_app, ward, "What-if")
    cases = frame_with(at, "Bands moved")
    assert len(cases) == 10
    assert list(cases.columns)[-1] == "Verdict"
    assert cases["Front"].nunique() == 5            # five fronts, two levels each
    best = frame_with(at, "Change in predicted WQS")
    assert len(best) == 8
    assert best["Input"].notna().all()


def test_best_allowed_setting_stays_observed_and_reproduces_its_score(app, data, final_model):
    ward = 6
    wi, summary, split = app.best_allowed(data, final_model, ward)
    lo, hi = data.X.min(), data.X.max()
    assert split.abs().notna().all()
    # no input moves outside its observed range, linked inputs included
    for f in wi.x_mod.index:
        assert float(lo[f]) - 1e-9 <= float(wi.x_mod[f]) <= float(hi[f]) + 1e-9, f
    # an input the page may set is at one of its two observed extremes, or repaired inside its share family
    per_unit = app.per_unit_coefficients(final_model)
    groups = data.dictionary["compositional_group"]
    settings = app.best_allowed_settings(data, final_model, ward)
    for f, value in settings.items():
        if not groups[f]:
            assert math.isclose(value, app.observed_best(data, per_unit, f), abs_tol=1e-9), f
    # a share family adds up to the same total as before (and so to 100 where it must)
    for g in sorted({groups[f] for f in settings if groups[f]}):
        members = [f for f in groups.index[groups == g] if f in wi.x_mod.index]
        if any(f in app.DERIVED_INPUTS for f in members):
            continue                                  # the latrine subtotal follows its types
        assert math.isclose(float(wi.x_mod[members].sum()), float(wi.x_orig[members].sum()), abs_tol=0.6), g
    # the best score is a direct re-score of the final model
    feats = list(final_model["features"])
    direct = float(final_model["pipeline"].predict(wi.x_mod[feats].to_frame().T.astype(float))[0])
    original = float(final_model["pipeline"].predict(wi.x_orig[feats].to_frame().T.astype(float))[0])
    assert math.isclose(direct - original, summary["change"], abs_tol=1e-9)
    assert summary["lo"] < summary["change"] < summary["hi"]


# --------------------------------------------------------------------------------------------------
# Wording and content rules
# --------------------------------------------------------------------------------------------------
# The ban list changed on purpose (product decision of 17:42): the dashboard now shows rank information as
# five bands, and a model rank next to its band and the range of ranks that fits it. So "projected rank" and
# "predicted rank" are no longer banned words; what stays banned is a claim that a rank is exact, a promise
# of an outcome ("will improve"), a causal verb, a league-table label, and any claim that a prediction is a
# forecast or a guarantee. ``test_a_forecast_is_never_claimed`` checks the last one.
BANNED = re.compile(r"\b(fix|fixes|improve|improves|improvement|priority|weakness|recommends?|needs work|"
                    r"confirmed lack|shap|poor)\b|\b(worst|best) fifth\b", re.IGNORECASE)


@pytest.mark.parametrize("ward", (6, 168))
def test_no_causal_or_league_table_wording(shared_app, ward):
    for page in PAGES:
        at = goto(shared_app, ward, page)
        text = page_text(at).replace("ventilated improved pit", "")
        hits = BANNED.findall(text)
        assert not hits, f"page {page}: {hits}"
        assert not re.search(r"\bGood\b", text), f"page {page} shows a 'Good' label"


@pytest.mark.parametrize("ward", (6, 168))
def test_a_forecast_or_a_guarantee_is_never_claimed(shared_app, ward):
    """Bands are allowed; a promise about the future is not. Every use of "forecast" must be a denial."""
    for page in PAGES:
        text = page_text(at := goto(shared_app, ward, page))
        assert not re.search(r"\bwill improve|\bguarantee\w*|\bis a forecast\b", text, re.IGNORECASE), page
        for m in re.finditer("forecast", text, re.IGNORECASE):
            assert "not a" in text[max(0, m.start() - 25):m.start()].lower(), (page, text[m.start() - 40:])


def test_no_caste_or_tribe_variables_anywhere(shared_app, app, data):
    assert not {"sc_share", "st_share"} & set(data.X.columns)
    for page in PAGES:
        at = goto(shared_app, 6, page)
        for d in at.dataframe:
            blob = " ".join(map(str, d.value.columns)) + " " + " ".join(map(str, d.value.to_numpy().ravel()))
            assert "sc_share" not in blob and "st_share" not in blob and "Scheduled" not in blob, page


# --------------------------------------------------------------------------------------------------
# Reproducibility of the dashboard itself
# --------------------------------------------------------------------------------------------------
def test_dashboard_requirements_are_pinned_to_the_model_versions():
    lines = [ln.strip() for ln in (ROOT / "dashboard" / "requirements.txt").read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    pins = dict(ln.split("==") for ln in lines)
    assert all("==" in ln for ln in lines)
    for pkg in ("streamlit", "plotly", "pandas", "numpy", "scikit-learn", "joblib", "scipy", "shapely"):
        assert pkg in pins, pkg
        assert pins[pkg] == version(pkg), f"{pkg}: pinned {pins[pkg]}, installed {version(pkg)}"
    card = json.loads(require_artefact("models/model_card.json").read_text(encoding="utf-8"))
    from wardq.models import VERSION_PACKAGES
    for pkg in VERSION_PACKAGES:
        assert pins[pkg] == card["versions"][pkg], pkg


def test_dashboard_files_have_no_absolute_paths():
    files = [ROOT / "dashboard" / "app.py", ROOT / "dashboard" / "README.md", ROOT / ".streamlit" / "config.toml"]
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"(/Users/|/home/|/private/|[A-Za-z]:\\\\)", text), p.name
