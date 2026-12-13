"""
In-fold feature filters (wardq.transformers) and the ablation on identical folds
(scripts/04_ablation.py): issues 8 and 21.

* CorrelationFilter / TargetCorrelationFilter learn from the rows they are fitted on only, remove one
  feature of every highly correlated pair deterministically, and fail loudly on bad input.
* Every variant of the ablation is evaluated on the same folds, its preprocessing never sees the
  test wards, and the reference is exactly the benchmarked final-model specification.
* The artefacts (results/ablation*.csv, docs/ABLATION.md) are internally consistent.
"""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wardq import models as M
from wardq import transformers as T
from wardq import validation as V
from wardq.transformers import CorrelationFilter, TargetCorrelationFilter, abs_corr_matrix

ABLATION_OUTPUTS = ("results/ablation.csv", "results/ablation_folds.csv", "results/ablation_filter_selection.csv",
                    "results/ablation.json", "results/figures/ablation.png")


@pytest.fixture(scope="module")
def ab(root):
    """scripts/04_ablation.py imported as a module (its main() is not run)."""
    spec = importlib.util.spec_from_file_location("ablation_script", root / "scripts" / "04_ablation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def artefact(root, relpath: str):
    p = root / relpath
    if not p.exists():
        pytest.fail(f"{relpath} not found: run python scripts/04_ablation.py (or bash run_all.sh) before the tests")
    return p


@pytest.fixture(scope="module")
def ablation(root) -> pd.DataFrame:
    return V.read_result_csv(artefact(root, "results/ablation.csv"))


# --------------------------------------------------------------------------------------------------
# CorrelationFilter
# --------------------------------------------------------------------------------------------------
def _frame(cols: dict) -> pd.DataFrame:
    return pd.DataFrame(cols, index=pd.RangeIndex(len(next(iter(cols.values()))), name="ward_no"))


def test_corr_filter_removes_one_of_each_pair_keeping_the_one_more_related_to_y():
    rng = np.random.default_rng(0)
    z, e1, e2, e3, c = rng.normal(size=(5, 1000))
    X = _frame({"a": z, "b": z + 0.3 * e1, "c": c, "d": -z + 0.3 * e2})   # |r(a, b)| = |r(a, d)| ~ 0.96
    y = z + e3                                     # a is the closest to y; b and d are noisy copies
    f = CorrelationFilter(0.9).fit(X, y)
    assert f.get_feature_names_out().tolist() == ["a", "c"]
    assert {p["removed"] for p in f.removed_pairs()} == {"b", "d"}
    assert all(p["kept"] == "a" for p in f.removed_pairs())
    assert np.array_equal(f.transform(X), X[["a", "c"]].to_numpy())


def test_corr_filter_resolves_a_chain_by_removing_only_the_middle():
    """A~B and B~C exceed the threshold, A~C does not; |r with y|: A > B > C. Removing B resolves
    both pairs, so C must stay. (The earlier draft's loop did not update the kept set and would
    also have removed C, the weaker member of the already-resolved pair B~C.)"""
    rng = np.random.default_rng(1)
    u = rng.normal(size=4000)
    v = 0.8 * u + 0.6 * rng.normal(size=4000)                       # corr(A, C) ~ 0.80
    X = _frame({"A": u, "B": 1.2 * u + v, "C": v})                  # corr(A, B) ~ 0.96, corr(B, C) ~ 0.94
    y = u + rng.normal(size=4000)                                   # |r with y|: A > B > C
    R = abs_corr_matrix(X.to_numpy())
    assert R[0, 1] > R[1, 2] > 0.9 > R[0, 2]
    f = CorrelationFilter(0.9).fit(X, y)
    assert f.get_feature_names_out().tolist() == ["A", "C"]
    assert [p["removed"] for p in f.removed_pairs()] == ["B"]


def test_corr_filter_is_deterministic_and_independent_of_row_order(features, target):
    f1 = CorrelationFilter(0.9).fit(features, target)
    f2 = CorrelationFilter(0.9).fit(features, target)
    assert np.array_equal(f1.support_, f2.support_) and f1.removed_ == f2.removed_
    perm = np.random.default_rng(3).permutation(len(target))
    f3 = CorrelationFilter(0.9).fit(features.iloc[perm], target[perm])
    assert np.array_equal(f1.support_, f3.support_)
    assert [(k, d) for k, d, _ in f1.removed_] == [(k, d) for k, d, _ in f3.removed_]


def test_corr_filter_leaves_no_kept_pair_above_the_threshold(features, target):
    for thr in (0.8, 0.9, 0.95):
        f = CorrelationFilter(thr).fit(features, target)
        R = abs_corr_matrix(features.to_numpy()[:, f.support_])
        assert R.max() <= thr
        assert (~f.support_).sum() == len(f.removed_)          # one removal per resolved pair


def test_corr_filter_keep_first_is_target_free_and_ties_keep_the_earlier_column():
    rng = np.random.default_rng(4)
    a, c = rng.normal(size=(2, 100))
    X = _frame({"a": a, "a_copy": a.copy(), "c": c})
    f_none = CorrelationFilter(0.9, keep="first").fit(X)
    f_y = CorrelationFilter(0.9, keep="first").fit(X, rng.normal(size=100))
    assert f_none.get_feature_names_out().tolist() == f_y.get_feature_names_out().tolist() == ["a", "c"]
    # keep='target' with an exact copy: equal |r| with y, so the earlier column is kept
    assert CorrelationFilter(0.9).fit(X, a + c).get_feature_names_out().tolist() == ["a", "c"]


def test_corr_filter_threshold_is_strict_and_constant_columns_are_uncorrelated():
    rng = np.random.default_rng(5)
    a = rng.normal(size=50)
    X = _frame({"a": a, "a_copy": a.copy(), "const": np.full(50, 0.1)})
    assert CorrelationFilter(1.0).fit(X, a).support_.all()       # |r| = 1 is not > 1
    f = CorrelationFilter(0.9).fit(X, a)
    assert f.get_feature_names_out().tolist() == ["a", "const"]
    assert np.isfinite(abs_corr_matrix(X.to_numpy())).all()


def test_corr_filter_fit_sees_training_rows_only_and_transform_does_not_refit():
    rng = np.random.default_rng(6)
    n = 400
    z, e, c = rng.normal(size=(3, n))
    train = np.arange(n) < 300
    b = np.where(train, z + 0.3 * e, rng.normal(size=n))    # b is a noisy copy of a in training rows only
    X = _frame({"a": z, "b": b, "c": c})
    y = z + rng.normal(size=n)
    f = CorrelationFilter(0.9).fit(X[train], y[train])
    assert f.get_feature_names_out().tolist() == ["a", "c"]
    assert np.array_equal(f.transform(X[~train]), X.loc[~train, ["a", "c"]].to_numpy())
    # the test rows (where a and b are unrelated) would not have triggered the filter
    assert CorrelationFilter(0.9).fit(X[~train], y[~train]).support_.all()


@pytest.mark.parametrize("make, msg", [
    (lambda X, y: CorrelationFilter(0.9).fit(X), "requires y"),
    (lambda X, y: CorrelationFilter(1.5).fit(X, y), "threshold"),
    (lambda X, y: CorrelationFilter(0.9, keep="largest").fit(X, y), "keep must be"),
    (lambda X, y: TargetCorrelationFilter(0.05).fit(X), "requires y"),
    (lambda X, y: TargetCorrelationFilter(0.999).fit(X, y), "no column"),
    (lambda X, y: CorrelationFilter(0.9).fit(X.assign(a=np.nan), y), "NaN"),
    (lambda X, y: CorrelationFilter(0.9).fit(X, y[:-1]), "rows but y has"),
])
def test_filters_fail_loudly(make, msg):
    rng = np.random.default_rng(7)
    X = _frame({"a": rng.normal(size=40), "b": rng.normal(size=40)})
    with pytest.raises(ValueError, match=msg):
        make(X, rng.normal(size=40))


def test_target_filter_keeps_features_correlated_with_training_y():
    rng = np.random.default_rng(8)
    y = rng.normal(size=500)
    X = _frame({"signal": y + rng.normal(size=500), "noise": rng.normal(size=500),
                "const": np.ones(500)})
    f = TargetCorrelationFilter(0.2).fit(X, y)
    assert f.get_feature_names_out().tolist() == ["signal"]
    assert f.abs_corr_target_[2] == 0.0


def test_filters_on_the_ward_data(features, target):
    """Sizes of the selections on all 198 wards (for orientation only; the ablation fits in-fold)."""
    cf = CorrelationFilter(0.9).fit(features, target)
    tf = TargetCorrelationFilter(0.05).fit(features, target)
    assert 70 <= cf.support_.sum() < features.shape[1]
    assert 80 <= tf.support_.sum() < features.shape[1]


# --------------------------------------------------------------------------------------------------
# Variants of the ablation
# --------------------------------------------------------------------------------------------------
def _variants(ab, features):
    from wardq.features import feature_domains
    return {v.variant_id: v for v in ab.build_variants(list(features.columns), feature_domains())}


def test_variant_set(ab, features):
    vs = _variants(ab, features)
    fam = pd.Series([v.family for v in vs.values()]).value_counts().to_dict()
    assert fam == {"reference": 2, "context": 1, "drop_domain": 9, "only_domain": 9, "preprocessing": 12}
    for v in vs.values():
        if v.family == "drop_domain":
            assert v.domain and len(v.columns) < features.shape[1]
        if v.family == "only_domain":
            other = vs[v.variant_id.replace(":only_", ":drop_")]
            assert sorted(v.columns + other.columns) == sorted(features.columns)
    assert all(v.reference_id in vs for v in vs.values() if v.reference_id)


def test_reference_is_the_benchmarked_final_model(ab):
    ref = ab.make_estimator("ridge", "standardised")
    bench = M.make_model(M.FINAL_MODEL)
    assert repr(ref) == repr(bench)
    assert [n for n, _ in ref.steps] == ["scale", "model"]
    assert np.array_equal(ref.named_steps["model"].alphas, M.RIDGE_ALPHAS)


def test_preprocessing_variants_are_built_as_documented(ab):
    raw = ab.make_estimator("ridge", "raw")
    assert [n for n, _ in raw.steps] == ["model"] and isinstance(raw.named_steps["model"], RidgeCV)
    pca = ab.make_estimator("ridge", "pca_tuned")
    assert isinstance(pca, GridSearchCV) and None in pca.param_grid["pca__n_components"]
    assert pca.cv.n_splits == 5 and pca.cv.shuffle and pca.cv.random_state == M.SEED
    assert [n for n, _ in ab.make_estimator("ridge", "draft_selection").steps] == \
        ["univariate", "filter", "scale", "model"]
    et = ab.make_estimator("et", "standardised").named_steps["model"]
    assert isinstance(et, ExtraTreesRegressor) and et.random_state == M.SEED
    assert {k: et.get_params()[k] for k in M.FIXED_ET} == M.FIXED_ET
    with pytest.raises(ValueError, match="unknown preprocessing"):
        ab.make_estimator("ridge", "magic")


def test_pca_with_all_components_reproduces_standardised_ridge(features, target):
    """Ridge is invariant to rotations, so 'all components' (in the PCA grid) equals the reference."""
    from sklearn.decomposition import PCA
    a = M.make_model("ridge").fit(features, target).predict(features)
    b = Pipeline([("scale", StandardScaler()), ("pca", PCA(svd_solver="full")),
                  ("model", RidgeCV(alphas=M.RIDGE_ALPHAS))]).fit(features, target).predict(features)
    assert np.max(np.abs(a - b)) < 1e-8


CHEAP = ("ridge:all:standardised", "ridge:drop_housing:standardised", "ridge:only_assets:standardised",
         "ridge:all:raw", "ridge:all:pca_var98", "ridge:all:corr_filter", "ridge:all:draft_selection",
         "et:all:standardised", "et:all:corr_filter", "null:all:none")


def test_all_variants_use_the_same_folds(ab, features, target):
    vs = _variants(ab, features)
    splits = V.repeated_kfold(len(target))[:5]                  # repeat 0
    expected = ab.splits_fingerprint(splits, features.index.to_numpy())
    runs = {vid: ab.cross_validate_variant(vs[vid], features, target, splits, n_jobs=1) for vid in CHEAP}
    for vid, (oof, folds) in runs.items():
        assert ab.folds_fingerprint(oof) == expected, vid
        assert len(folds) == 5 and folds["n_test"].sum() == len(target)
    assert ab.check_same_folds(runs, splits, features.index.to_numpy()) == expected
    # the reference reproduces the benchmark's code path (wardq.validation.run_cv) exactly
    ref = V.run_cv(M.FINAL_MODEL, features, target, splits, n_jobs=1)
    assert np.array_equal(runs["ridge:all:standardised"][0]["y_pred"].to_numpy(), ref["y_pred"].to_numpy())
    # a paired comparison refuses runs on different folds
    other = ab.cross_validate_variant(vs["ridge:all:raw"], features, target, V.repeated_kfold(len(target))[5:10],
                                      n_jobs=1)
    with pytest.raises(RuntimeError, match="identical folds|different numbers"):
        ab.paired_delta(other[0], runs["ridge:all:standardised"][0], other[1],
                        runs["ridge:all:standardised"][1], target)


FITS: list[frozenset] = []


def _spy(cls):
    """Subclass of an sklearn step that records the ward numbers of every fit."""
    class Spy(cls):
        def fit(self, X, y=None, **kw):
            if isinstance(X, pd.DataFrame):          # first step of a pipeline: ward numbers as index
                FITS.append(frozenset(int(i) for i in X.index))
            return super().fit(X, y, **kw)
    Spy.__name__ = f"Spy{cls.__name__}"
    return Spy


@pytest.mark.parametrize("vid, min_fits", [
    ("ridge:all:pca_tuned", 1 + 5 * 9), ("ridge:all:pca_var98", 1), ("et:all:standardised", 1),
    ("ridge:all:corr_filter", 1), ("ridge:all:univariate", 1), ("ridge:all:draft_selection", 1)])
def test_preprocessing_never_sees_test_wards(ab, features, target, monkeypatch, vid, min_fits):
    monkeypatch.setattr(ab, "StandardScaler", _spy(StandardScaler))
    monkeypatch.setattr(T, "CorrelationFilter", _spy(T.CorrelationFilter))
    monkeypatch.setattr(T, "TargetCorrelationFilter", _spy(T.TargetCorrelationFilter))
    v = _variants(ab, features)[vid]
    wards = features.index.to_numpy()
    for split in V.repeated_kfold(len(target))[:2]:
        _, _, tr, te = split
        FITS.clear()
        oof, folds = ab.cross_validate_variant(v, features, target, [split], n_jobs=1)
        assert len(FITS) >= min_fits
        assert FITS[0] == frozenset(wards[tr].tolist()) or vid == "ridge:all:pca_tuned"
        test_wards = set(wards[te].tolist())
        assert all(not (f & test_wards) and f <= set(wards[tr].tolist()) for f in FITS)
        assert set(oof["ward_no"]) == test_wards


def test_fold_info_reports_what_the_filters_kept(ab, features, target):
    v = _variants(ab, features)["ridge:all:draft_selection"]
    split = V.repeated_kfold(len(target))[0]
    _, folds = ab.cross_validate_variant(v, features, target, [split], n_jobs=1)
    _, _, tr, _ = split
    uni = TargetCorrelationFilter(0.05).fit(features.iloc[tr], target[tr])
    kept = features.columns[uni.support_]
    cf = CorrelationFilter(0.9).fit(features.iloc[tr][kept], target[tr])
    removed = json.loads(folds.loc[0, "removed"])
    assert removed == list(features.columns[~uni.support_]) + list(kept[~cf.support_])
    assert folds.loc[0, "n_inputs"] == cf.support_.sum()
    assert json.loads(folds.loc[0, "kept_instead"]) == [[p["kept"], p["removed"]] for p in cf.removed_pairs()]


# --------------------------------------------------------------------------------------------------
# Artefacts
# --------------------------------------------------------------------------------------------------
def test_ablation_outputs_exist(root):
    for p in ABLATION_OUTPUTS:
        assert artefact(root, p).stat().st_size > 0


def test_every_variant_used_the_common_folds(ab, ablation, target, features):
    expected = ab.splits_fingerprint(V.repeated_kfold(len(target)), features.index.to_numpy())
    assert set(ablation["folds_sha256"]) == {expected}
    assert (ablation["n_folds"].dropna() == 50).all()


def test_ablation_table_is_consistent(ablation):
    t = ablation.set_index("variant_id")
    assert len(t) == 33 and t.index.is_unique
    tested = ablation[ablation["compared_with"].notna()]
    assert len(tested) == 30
    for r in tested.itertuples():
        ref = t.loc[r.compared_with]
        assert abs(r.delta_r2 - (r.r2_mean - ref.r2_mean)) < 1e-12
        assert r.delta_r2_ci95_lo <= r.delta_r2 <= r.delta_r2_ci95_hi
        assert r.p <= r.p_holm <= 1.0
        assert r.significant_5pct_holm == (r.p_holm < 0.05)
    assert t.loc["et:all:raw", "compared_with"] == "et:all:standardised"
    assert t.loc["ridge:drop_assets:standardised", "compared_with"] == "ridge:all:standardised"
    assert ablation.groupby("holm_family").size().to_dict() == {
        "drop_domain": 9, "only_domain": 9, "preprocessing_et": 6, "preprocessing_ridge": 6}
    # a significant result in a Holm family implies p_holm below 0.05 for the smallest p of the family
    for fam, g in tested.groupby("holm_family"):
        g = g.sort_values("p")
        assert np.all(np.diff(g["p_holm"].to_numpy()) >= -1e-15), fam   # Holm is monotone in p


def test_reference_matches_the_benchmark(ablation, root):
    bench = V.read_result_csv(root / "results" / "benchmark.csv")
    b = bench[(bench["model"] == M.FINAL_MODEL) & (bench["scheme"] == "random")].iloc[0]
    r = ablation.set_index("variant_id").loc["ridge:all:standardised"]
    assert abs(r.r2_mean - b.r2_mean) < 1e-12 and abs(r.rmse - b.rmse) < 1e-12
    null = bench[(bench["model"] == "null") & (bench["scheme"] == "random")].iloc[0]
    assert abs(ablation.set_index("variant_id").loc["null:all:none", "r2_mean"] - null.r2_mean) < 1e-12


def test_reference_fold_errors_match_the_benchmark_predictions(root):
    folds = V.read_result_csv(artefact(root, "results/ablation_folds.csv"))
    oof = V.read_result_csv(root / "results" / "oof_predictions.csv")
    o = oof[(oof["model"] == M.FINAL_MODEL) & (oof["scheme"] == "random")].copy()
    o["se"] = (o["y_true"] - o["y_pred"]) ** 2
    sse = o.groupby(["repeat", "fold"])["se"].sum().reset_index()
    f = folds[folds["variant_id"] == "ridge:all:standardised"].merge(sse, on=["repeat", "fold"])
    assert len(f) == 50 and np.allclose(f["sse"], f["se"], rtol=0, atol=1e-10)


def test_filters_selected_the_same_inputs_for_both_learners(root):
    folds = V.read_result_csv(artefact(root, "results/ablation_folds.csv"))
    for key in ("corr_filter", "univariate", "draft_selection"):
        a = folds[folds["variant_id"] == f"ridge:all:{key}"].reset_index(drop=True)
        b = folds[folds["variant_id"] == f"et:all:{key}"].reset_index(drop=True)
        assert len(a) == 50 and a[["removed", "n_inputs"]].equals(b[["removed", "n_inputs"]])


def test_ablation_json_records_the_checks(root):
    with open(artefact(root, "results/ablation.json"), encoding="utf-8") as fh:
        js = json.load(fh)
    assert js["checks"]["all_variants_on_identical_folds"] is True
    assert js["checks"]["reference_equals_run_cv_ridge_max_abs_diff"] <= 1e-12
    assert set(js["families"]) == {"drop_domain", "only_domain", "preprocessing_ridge", "preprocessing_et"}


def test_ablation_doc_matches_the_results(ab, root):
    """The results section of docs/ABLATION.md is exactly what the script renders from the CSVs."""
    table = V.read_result_csv(artefact(root, "results/ablation.csv"))
    selection = V.read_result_csv(artefact(root, "results/ablation_filter_selection.csv"))
    assert ab.generated_block() == ab.render_results_markdown(table, selection)


def test_statements_in_the_ablation_doc_hold(ablation, features):
    """The hand-written conclusions of docs/ABLATION.md ('What the correct comparison shows')."""
    t = ablation.set_index("variant_id")
    sig = ablation.set_index("variant_id")["significant_5pct_holm"]
    # nothing in the drop-one and preprocessing tables is significant after Holm
    fams = ablation["holm_family"].isin(["drop_domain", "preprocessing_ridge", "preprocessing_et"])
    assert not ablation.loc[fams, "significant_5pct_holm"].any()
    # the earlier draft's selection keeps 71-80 of 105 features (about a quarter removed)
    d = t.loc["ridge:all:draft_selection"]
    assert (d.n_inputs_min, d.n_inputs_max) == (71, 80)
    assert 0.2 <= 1 - d.n_inputs_median / features.shape[1] <= 0.33
    # ... and has a lower point estimate with ridge, as does the correlation filter alone
    assert d.delta_r2 < 0 and t.loc["ridge:all:corr_filter", "delta_r2"] < 0
    assert abs(t.loc["ridge:all:univariate", "delta_r2"]) < 0.005
    # scaling: raw ridge has a higher, non-significant point estimate; trees are scale-invariant
    assert t.loc["ridge:all:raw", "delta_r2"] > 0 and not sig["ridge:all:raw"]
    assert abs(t.loc["et:all:raw", "delta_r2"]) < 1e-4
    # PCA: about 57 components for 98% of variance; tuned PCA picks few components
    assert t.loc["ridge:all:pca_var98", "n_inputs_median"] == 57
    assert t.loc["ridge:all:pca_tuned", "n_inputs_median"] <= 10 and t.loc["et:all:pca_tuned", "n_inputs_median"] <= 10
    assert t.loc["ridge:all:pca_tuned", "delta_r2"] > 0
    assert t.loc["et:all:pca_tuned", "delta_r2"] < 0 and t.loc["et:all:pca_var98", "delta_r2"] < 0
    # domains: largest drop-one loss is sanitation and drainage; best single domains are sanitation and water
    drop = ablation[ablation["family"] == "drop_domain"].set_index("domain")
    assert drop["delta_r2"].idxmin() == "Household sanitation and drainage"
    only = ablation[ablation["family"] == "only_domain"].set_index("domain").sort_values("r2_mean", ascending=False)
    assert set(only.index[:2]) == {"Household sanitation and drainage", "Household water access"}
    assert not only.loc[only.index[:2], "significant_5pct_holm"].any()
    assert (only.loc[["Housing", "Energy", "Household composition"], "r2_mean"] < 0.1).all()
    # one exact linear identity remains: log density = log population - log area (rank 104 of 105)
    assert np.allclose(features["log_density"], features["log_pop"] - features["log_area"])
    Xc = features.to_numpy() - features.to_numpy().mean(axis=0)
    assert np.linalg.matrix_rank(Xc) == features.shape[1] - 1
