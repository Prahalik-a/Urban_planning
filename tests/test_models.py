"""Model zoo, CV utilities, CV+ intervals, final model and the headline metrics file."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV

from wardq import models as M
from wardq import validation as V
from wardq.config import FINAL_MODEL_PATH, MODEL_CARD_PATH, N_JOBS
from wardq.uncertainty import CVPlus, cvplus_bounds, nested_cvplus_intervals

FAST_MODELS = ("null", "growth_ols", "core_outer", "ridge", "lasso", "enet", "pls", "stack", "avg")


# --------------------------------------------------------------------------------------------------
# Model zoo
# --------------------------------------------------------------------------------------------------
def test_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        M.make_model("xgboost_magic")


@pytest.mark.parametrize("name", FAST_MODELS)
def test_models_fit_and_predict(name, features, target, wards):
    Xin = M.model_input(name, features, wards)
    est = M.make_model(name).fit(Xin, target)
    pred = np.ravel(est.predict(Xin))
    assert pred.shape == (198,) and np.isfinite(pred).all()
    assert isinstance(M.selected_hyperparameters(name, est), dict)


@pytest.mark.parametrize("name", ["rf", "et", "gbr", "pls"])
def test_learners_are_tuned_inside_the_estimator(name, root):
    m = M.make_model(name)
    assert isinstance(m, GridSearchCV)
    assert all(len(v) >= 2 for v in m.param_grid.values()), "every tuned parameter needs a grid"
    assert m.cv.n_splits == 5 and m.cv.shuffle and m.cv.random_state == M.SEED
    if name != "pls":
        assert m.estimator.random_state == M.SEED
    assert N_JOBS <= 3
    # the saved results were produced with the grids of the current code
    summary = json.loads((root / "results" / "hyperparameters_summary.json").read_text(encoding="utf-8"))
    recorded = {k: v["grid"] for k, v in summary[name]["grid_boundary"].items() if "grid" in v}
    assert recorded == {k.replace("model__", ""): [float(x) for x in v] for k, v in m.param_grid.items()}


def test_tuning_grids_report_their_ends(root, features, target):
    """Reviews VA-3 / VE-F9 / VF-14: every tuned parameter (including elastic net's l1_ratio and the
    lasso/elastic-net alpha paths) records how often the chosen value sits at a grid end, and whether
    that end is a natural limit; max_features reaches one feature per split."""
    summary = json.loads((root / "results" / "hyperparameters_summary.json").read_text(encoding="utf-8"))
    for name in ("rf", "et"):
        mf = summary[name]["grid_boundary"]["max_features"]
        assert mf["lower_end_is_smallest_possible_value"], f"{name}: max_features grid must reach one feature"
        assert M.is_natural_lower_limit("max_features", min(M.GRIDS[name]["max_features"]), features.shape[1])
    enet = summary["enet"]["grid_boundary"]
    assert enet["l1_ratio"]["grid"] == [float(v) for v in M.ENET_L1_RATIOS]
    assert enet["l1_ratio"]["upper_end_is_largest_possible_value"]
    for name in ("lasso", "enet"):
        path = summary[name]["grid_boundary"]["alpha_path"]
        assert sum(v for k, v in path.items() if k.startswith("share_at_")) == pytest.approx(1.0)
    m = M.make_model("enet").fit(features, target)
    hp = M.selected_hyperparameters("enet", m)
    assert hp["alpha_path_position"] in ("lower_end", "upper_end", "inside")


def test_linear_models_tune_internally():
    assert hasattr(M.make_model("ridge").named_steps["model"], "alphas")
    assert M.make_model("lasso").named_steps["model"].cv.n_splits == 5
    assert M.make_model("enet").named_steps["model"].cv.n_splits == 5


def test_baselines_use_only_their_column(features, target, wards):
    g = M.make_model("growth_ols").fit(features, target)
    shuffled = features.copy()
    other = [c for c in features.columns if c != "log_pop_growth"]
    shuffled[other] = shuffled[other].sample(frac=1, random_state=0).to_numpy()
    assert np.array_equal(g.predict(features), g.predict(shuffled))
    Xin = M.model_input("core_outer", features, wards)
    c = M.make_model("core_outer").fit(Xin, target)
    assert len(set(np.round(c.predict(Xin), 12))) == 2
    assert "outer_zone" not in features.columns


def test_core_outer_needs_metadata(features, target):
    with pytest.raises(ValueError, match="metadata"):
        V.run_cv("core_outer", features, target, V.repeated_kfold(198, n_repeats=1), n_jobs=1)


def test_group_mean_rejects_unseen_group():
    X = pd.DataFrame({"outer_zone": [0, 0, 1]})
    m = M.GroupMeanRegressor().fit(X.iloc[:2], [1.0, 2.0])
    with pytest.raises(ValueError, match="not in the training data"):
        m.predict(X)


def test_run_cv_is_deterministic(features, target, wards):
    sp = V.repeated_kfold(198, n_repeats=1)[:2]
    a = V.run_cv("stack", features, target, sp, n_jobs=1)
    b = V.run_cv("stack", features, target, sp, n_jobs=2)
    pd.testing.assert_frame_equal(a, b)


def test_run_cv_cache_round_trip(features, target, tmp_path):
    sp = V.repeated_kfold(198, n_repeats=2)
    a = V.run_cv("ridge", features, target, sp, n_jobs=1, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("cv_ridge_*.csv"))) == 1
    b = V.run_cv("ridge", features, target, sp, n_jobs=1, cache_dir=tmp_path)
    pd.testing.assert_frame_equal(a, b)
    changed = features.copy()
    changed.iloc[0, 0] += 1.0
    V.run_cv("ridge", changed, target, sp, n_jobs=1, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("cv_ridge_*.csv"))) == 2      # new data -> new cache key


# --------------------------------------------------------------------------------------------------
# Validation utilities
# --------------------------------------------------------------------------------------------------
def test_zone_folds_hold_out_whole_zones(wards):
    folds = V.zone_folds(wards)
    names = V.zone_fold_names(wards)
    assert len(folds) == 8 and len(set(names)) == 8
    for (_, _, tr, te), z in zip(folds, names):
        assert set(wards["zone"].iloc[te]) == {z}
        assert z not in set(wards["zone"].iloc[tr])


def test_metrics_known_values():
    y = np.arange(10, dtype=float)
    m = V.metrics(y, y)
    assert m["r2"] == 1.0 and m["rmse"] == 0.0 and m["spearman"] == pytest.approx(1.0)
    assert m["bottom20_precision"] == 1.0
    m0 = V.metrics(y, np.full(10, y.mean()) + np.linspace(0, 1e-9, 10))
    assert m0["r2"] == pytest.approx(0.0, abs=1e-6)
    assert V.metrics(y, y[::-1])["bottom20_precision"] == 0.0


def test_corrected_resampled_ttest_formula():
    d = np.array([0.1, 0.3, -0.1, 0.2, 0.0, 0.15])
    t, p = V.corrected_resampled_ttest(d, n_train=160, n_test=40)
    expected = d.mean() / np.sqrt((1 / 6 + 40 / 160) * d.var(ddof=1))
    assert t == pytest.approx(expected)
    assert 0 < p < 1
    assert V.corrected_resampled_ttest(np.zeros(5), 160, 40) == (0.0, 1.0)


def test_pooled_summary(features, target):
    oof = V.run_cv("ridge", features, target, V.repeated_kfold(198, n_repeats=3), n_jobs=1)
    s = V.pooled_summary(oof, n_boot=200)
    assert s["n_repeats"] == 3 and s["n_wards"] == 198
    assert s["r2_ci95"][0] < s["r2_mean"] < s["r2_ci95"][1]
    per = [V.metrics(g["y_true"], g["y_pred"])["r2"] for _, g in oof.groupby("repeat")]
    assert s["r2_mean"] == pytest.approx(np.mean(per))


# --------------------------------------------------------------------------------------------------
# CV+
# --------------------------------------------------------------------------------------------------
def test_cvplus_bounds_ranks():
    V_ = np.zeros((9, 1))
    res = np.arange(1, 10, dtype=float)
    # n = 9, alpha = 0.2: lower = floor(0.2 * 10) = 2nd smallest of -R, upper = ceil(0.8 * 10) = 8th smallest of +R
    lo, hi = cvplus_bounds(V_, res, 0.8)
    assert lo[0] == -8.0 and hi[0] == 8.0
    lo, hi = cvplus_bounds(V_, res, 0.95)           # floor(0.05 * 10) = 0 -> unbounded
    assert lo[0] == -np.inf and hi[0] == np.inf


def test_cvplus_covers_synthetic_data():
    rng = np.random.default_rng(3)
    n, p = 400, 5
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)],
                     index=pd.Index(np.arange(1, n + 1), name="ward_no"))
    y = X.to_numpy() @ np.array([1.0, -0.5, 0.2, 0.0, 0.0]) + rng.normal(scale=1.0, size=n)
    wards = pd.DataFrame({"ward_no": X.index})
    res = nested_cvplus_intervals(X, y, wards, model="ridge", level=0.8, n_repeats=2, n_jobs=1)
    assert 0.74 <= res.summary["coverage"] <= 0.86
    assert len(res.per_ward) == n and (res.per_ward["pi_lo"] < res.per_ward["pi_hi"]).all()


def test_cvplus_fit_predict(features, target):
    cp = CVPlus("ridge", n_splits=5, seed=1).fit(features, target)
    pred, lo, hi = cp.predict_interval(features.iloc[:10], 0.8)
    assert np.all(lo < hi) and np.all((pred > lo) & (pred < hi))
    with pytest.raises(ValueError, match="missing features"):
        cp.predict_interval(features.drop(columns=["asset_tv"]).iloc[:2])


# --------------------------------------------------------------------------------------------------
# Headline numbers and final model (artefacts of scripts 02 and 05)
# --------------------------------------------------------------------------------------------------
def test_metrics_json_schema(metrics_json, features):
    m = metrics_json
    assert m["final_model"] == M.FINAL_MODEL == "ridge"
    assert m["n_wards"] == 198 and m["n_features"] == features.shape[1]
    for k in ("r2_mean", "r2_sd", "r2_ci95", "r2_ci95_cluster", "rmse", "mae", "spearman", "bottom20_precision"):
        assert k in m["random_cv"] and k in m["lozo"]
    assert m["random_cv"]["r2_ci95_cluster"]["unit"] == "assembly constituency"
    assert m["lozo"]["r2_ci95_cluster"]["unit"] == "zone" and m["lozo"]["r2_ci95_cluster"]["n_clusters"] == 8
    assert set(m["within_group"]) >= {"core", "outer"}
    cc = m["intervals"]["conditional_coverage"]
    assert set(cc["by_observed_quintile"]) == {"Q1_lowest", "Q2", "Q3", "Q4", "Q5_highest"}
    assert len(cc["by_zone"]) == 8
    assert set(m["baselines"]) == {"null", "growth_ols", "core_outer"}
    assert m["intervals"]["level"] == 0.8
    assert 0.7 < m["intervals"]["coverage"] < 0.9 and m["intervals"]["mean_width"] > 0
    assert m["random_cv"]["r2_ci95"][0] < m["random_cv"]["r2_mean"] < m["random_cv"]["r2_ci95"][1]
    assert m["generated_by"].startswith("scripts/02_benchmark.py")


def test_ridge_agrees_with_paper(metrics_json):
    """Same splits as the paper; only the Scheduled Caste/Tribe shares are removed (paper: -0.0006)."""
    assert metrics_json["random_cv"]["r2_mean"] == pytest.approx(0.3414, abs=0.005)
    assert metrics_json["baselines"]["growth_ols"] == pytest.approx(0.275, abs=0.005)
    assert metrics_json["intervals"]["coverage"] == pytest.approx(0.807, abs=0.02)


def test_metrics_reproduce_from_oof_file(metrics_json, root):
    oof = V.read_result_csv(root / "results" / "oof_predictions.csv")
    ridge = oof[(oof["model"] == "ridge") & (oof["scheme"] == "random")]
    s = V.pooled_summary(ridge.assign(hyperparams="{}"))
    assert s["r2_mean"] == pytest.approx(metrics_json["random_cv"]["r2_mean"], abs=1e-6)
    assert s["r2_ci95"] == pytest.approx(metrics_json["random_cv"]["r2_ci95"], abs=1e-6)


def test_within_group_skill_and_cluster_cis_reproduce(metrics_json, root, wards):
    """Reviews VF-13 / VE-F6 / VF-06: the within-core/outer skill and the cluster-bootstrap CIs in
    metrics.json are recomputed here from results/oof_predictions.csv."""
    oof = V.read_result_csv(root / "results" / "oof_predictions.csv")
    ridge = oof[(oof["model"] == "ridge") & (oof["scheme"] == "random")]
    w = wards.set_index("ward_no")
    # independent computation of the within-group skill
    for flag, name in ((0, "core"), (1, "outer")):
        r2, rho = [], []
        for _, d in ridge[ridge["ward_no"].isin(w.index[w["outer_zone"] == flag])].groupby("repeat"):
            y, p = d["y_true"].to_numpy(float), d["y_pred"].to_numpy(float)
            r2.append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
            rho.append(pd.Series(y).corr(pd.Series(p), method="spearman"))
        got = metrics_json["within_group"][name]
        assert got["n"] == int((w["outer_zone"] == flag).sum())
        assert got["r2_around_group_mean"] == pytest.approx(np.mean(r2), abs=1e-6)
        assert got["spearman"] == pytest.approx(np.mean(rho), abs=1e-6)
    ci = V.cluster_bootstrap_ci(ridge, w["constituency"], "assembly constituency")
    assert metrics_json["random_cv"]["r2_ci95_cluster"]["ci95"] == pytest.approx(ci["ci95"], abs=1e-6)
    lozo = oof[(oof["model"] == "ridge") & (oof["scheme"] == "lozo")]
    ci = V.cluster_bootstrap_ci(lozo, w["zone"], "zone")
    assert metrics_json["lozo"]["r2_ci95_cluster"]["ci95"] == pytest.approx(ci["ci95"], abs=1e-6)


def test_cluster_bootstrap_widens_with_clustered_errors():
    """With errors shared inside clusters, resampling clusters gives a wider CI than resampling units."""
    rng = np.random.default_rng(0)
    n, k = 200, 10
    cluster = np.repeat(np.arange(k), n // k)
    y = rng.normal(size=n)
    pred = y + rng.normal(scale=0.3, size=k)[cluster] + rng.normal(scale=0.3, size=n)
    oof = pd.DataFrame({"ward_no": np.arange(n), "repeat": 0, "fold": 0, "y_true": y, "y_pred": pred})
    s = V.pooled_summary(oof.assign(hyperparams="{}"), n_boot=500)
    c = V.cluster_bootstrap_ci(oof, pd.Series(cluster, index=np.arange(n)), "cluster", n_boot=500)
    assert c["n_clusters"] == k
    assert (c["ci95"][1] - c["ci95"][0]) > (s["r2_ci95"][1] - s["r2_ci95"][0])
    with pytest.raises(ValueError, match="no cluster"):
        V.cluster_bootstrap_ci(oof, pd.Series(cluster[:-1], index=np.arange(n - 1)), "cluster")


def test_ward_table_intervals_are_centred_on_the_shown_prediction(root, metrics_json):
    """Reviews VC-6 / VE-F3: the interval shown next to the repeat-averaged prediction has its bounds
    averaged over the same repeats, contains that prediction, and its coverage is reported."""
    t = V.read_result_csv(root / "results" / "ward_table.csv").set_index("ward_no").sort_index()
    cv = V.read_result_csv(root / "results" / "cvplus_intervals.csv")
    mean = cv.groupby("ward_no")[["y_pred", "pi_lo", "pi_hi"]].mean().loc[t.index]
    assert np.allclose(t["pred_oof"], mean["y_pred"], rtol=0, atol=1e-10)
    assert np.allclose(t["pi80_lo"], mean["pi_lo"], rtol=0, atol=1e-12)
    assert np.allclose(t["pi80_hi"], mean["pi_hi"], rtol=0, atol=1e-12)
    assert ((t["pi80_lo"] < t["pred_oof"]) & (t["pred_oof"] < t["pi80_hi"])).all()
    covered = ((t["wqs_2013"] >= t["pi80_lo"]) & (t["wqs_2013"] <= t["pi80_hi"])).mean()
    assert metrics_json["intervals"]["coverage_shown_intervals"] == pytest.approx(covered, abs=1e-6)


def test_benchmark_csv_complete(root):
    b = V.read_result_csv(root / "results" / "benchmark.csv")
    assert set(b.loc[b["scheme"] == "random", "model"]) == set(M.MODEL_NAMES)
    assert set(b.loc[b["scheme"] == "lozo", "model"]) == {"null", "growth_ols", "core_outer", "ridge", "et"}
    hp = V.read_result_csv(root / "results" / "hyperparameters.csv")
    assert len(hp[(hp["model"] == "et") & (hp["scheme"] == "random")]) == 50
    assert hp["hyperparams"].map(lambda s: isinstance(json.loads(s), dict)).all()


def test_benchmark_ridge_reproduces(features, target, root):
    """The saved out-of-fold ridge predictions are exactly what run_cv produces now."""
    oof = V.read_result_csv(root / "results" / "oof_predictions.csv")
    saved = oof[(oof["model"] == "ridge") & (oof["scheme"] == "random")].reset_index(drop=True)
    now = V.run_cv("ridge", features, target, V.repeated_kfold(198), n_jobs=1)
    assert np.allclose(saved["y_pred"].to_numpy(), now["y_pred"].to_numpy(), rtol=0, atol=1e-10)


def test_final_model_is_the_benchmarked_specification(final_model, features, target, metrics_json):
    pipe = final_model["pipeline"]
    ref = M.make_model(M.FINAL_MODEL).fit(features, target)
    assert final_model["alpha"] == pytest.approx(ref.named_steps["model"].alpha_)
    assert np.allclose(pipe.predict(features), ref.predict(features), atol=1e-10)
    assert list(final_model["features"]) == list(features.columns)
    boot = np.asarray(final_model["bootstrap_coefs"])
    assert boot.shape == (500, 1 + features.shape[1])
    assert set(final_model["train_ranges"]) == set(features.columns)
    with open(MODEL_CARD_PATH, encoding="utf-8") as fh:
        card = json.load(fh)
    assert card["cv_metrics"]["random_cv"] == metrics_json["random_cv"]
    assert card["versions"] == M.installed_versions()


def test_what_if_change_is_zero_without_change(final_model, features):
    X0 = features.iloc[:5]
    ch = M.predict_change(final_model, X0, X0.copy())
    assert (ch[["change", "change_lo", "change_hi"]].to_numpy() == 0.0).all()
    X1 = X0.copy()
    X1["water_tap_treated"] = X1["water_tap_treated"] + 5.0
    ch1 = M.predict_change(final_model, X0, X1)
    assert (ch1["change"] != 0).all() and (ch1["change_lo"] <= ch1["change_hi"]).all()


def test_load_final_model_refuses_a_corrupted_or_replaced_file(tmp_path):
    """Review VD-F2: a truncated or replaced model file gives FinalModelError with the retrain command,
    never a raw unpickling traceback."""
    if not FINAL_MODEL_PATH.exists():
        pytest.fail("run python scripts/05_train_final_model.py")
    card = tmp_path / "model_card.json"
    shutil.copy(MODEL_CARD_PATH, card)
    truncated = tmp_path / "final_model.joblib"
    truncated.write_bytes(FINAL_MODEL_PATH.read_bytes()[:5000])
    with pytest.raises(M.FinalModelError, match="05_train_final_model.py"):
        M.load_final_model(truncated, card)
    # the checksum matches but the file is not a model dict: still a clear error
    c = json.loads(card.read_text(encoding="utf-8"))
    c["model_sha256"] = M.sha256_file(truncated)
    card.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(M.FinalModelError, match="cannot be read"):
        M.load_final_model(truncated, card)
    del c["model_sha256"]
    card.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(M.FinalModelError, match="checksum"):
        M.load_final_model(FINAL_MODEL_PATH, card)


def test_load_final_model_refuses_an_unreadable_model_card(tmp_path):
    """Recheck R3: a truncated model card gives FinalModelError with the retrain command, not a raw
    JSONDecodeError."""
    if not FINAL_MODEL_PATH.exists():
        pytest.fail("run python scripts/05_train_final_model.py")
    card = tmp_path / "model_card.json"
    card.write_bytes(MODEL_CARD_PATH.read_bytes()[:3000])
    with pytest.raises(M.FinalModelError, match="cannot be read.*05_train_final_model.py"):
        M.load_final_model(FINAL_MODEL_PATH, card)


def test_load_final_model_refuses_other_versions(tmp_path):
    if not FINAL_MODEL_PATH.exists():
        pytest.fail("run python scripts/05_train_final_model.py")
    card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    card["versions"]["scikit-learn"] = "0.0.1"
    bad = tmp_path / "model_card.json"
    bad.write_text(json.dumps(card), encoding="utf-8")
    model_copy = tmp_path / "final_model.joblib"
    shutil.copy(FINAL_MODEL_PATH, model_copy)
    with pytest.raises(M.FinalModelError, match="05_train_final_model.py"):
        M.load_final_model(model_copy, bad)
    with pytest.raises(M.FinalModelError, match="05_train_final_model.py"):
        M.load_final_model(tmp_path / "missing.joblib", bad)
