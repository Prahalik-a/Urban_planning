"""
The earlier draft's augmentation (wardq.augmentation), kept only for the leakage demonstration:

* earlier_draft_augment reproduces the draft's code bit for bit, and -- applied before the split, as
  the draft did -- puts synthetic copies of the test wards (with their scores) into training;
* in_fold_augment and InFoldAugmentedRegressor never use a test ward;
* nothing in the main pipeline imports the module;
* results/leakage_demo.json agrees with the benchmark.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import RobustScaler

from conftest import on_reference_platform, reference_environment
from wardq import augmentation as A
from wardq import validation as V

ROOT = Path(__file__).resolve().parents[1]
DRAFT_SEED = 42        # the draft's np.random.seed before the hold-out shuffle
DRAFT_TEST_SIZE = 33


# --------------------------------------------------------------------------------------------------
# The draft's functions, copied verbatim from dashboard/sir_pipeline.py (STEP 2), as the reference
# --------------------------------------------------------------------------------------------------
def augment_gaussian(X, y, n_samples, noise_std=0.05, seed=42):
    """Add Gaussian noise to randomly selected samples."""
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X), n_samples, replace=True)
    X_aug = X[idx] + rng.normal(0, noise_std, (n_samples, X.shape[1]))
    y_aug = y[idx] + rng.normal(0, noise_std * 0.1, n_samples)
    y_aug = np.clip(y_aug, y.min() * 0.95, y.max() * 1.05)
    return X_aug, y_aug


def augment_mixup(X, y, n_samples, alpha=0.3, seed=42):
    """Interpolate between pairs of samples (Mixup)."""
    rng = np.random.RandomState(seed)
    idx1 = rng.choice(len(X), n_samples, replace=True)
    idx2 = rng.choice(len(X), n_samples, replace=True)
    lam = rng.beta(alpha, alpha, n_samples).reshape(-1, 1)
    X_aug = lam * X[idx1] + (1 - lam) * X[idx2]
    y_aug = lam.flatten() * y[idx1] + (1 - lam.flatten()) * y[idx2]
    return X_aug, y_aug


def augment_bootstrap_jitter(X, y, n_samples, jitter=0.02, seed=42):
    """Bootstrap resample with tiny feature jitter."""
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X), n_samples, replace=True)
    X_aug = X[idx] * (1 + rng.uniform(-jitter, jitter, (n_samples, X.shape[1])))
    y_aug = y[idx].copy()
    return X_aug, y_aug


def draft_holdout(n: int, seed: int = DRAFT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """The draft's split: np.random.seed(42); np.random.shuffle(real_idx); first 33 = test."""
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    return idx[:DRAFT_TEST_SIZE], idx[DRAFT_TEST_SIZE:]


class Recorder(RegressorMixin, BaseEstimator):
    """Records the rows (index) and groups of every fit; predicts the training mean."""

    def fit(self, X, y, groups=None):
        self.index_ = list(X.index)
        self.groups_ = None if groups is None else list(groups)
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


# --------------------------------------------------------------------------------------------------
# Faithful re-implementation
# --------------------------------------------------------------------------------------------------
def test_earlier_draft_augment_reproduces_the_draft_code_bit_for_bit():
    rng = np.random.RandomState(7)
    X = rng.normal(size=(198, 12))
    y = rng.uniform(2, 7, 198)
    ref_X = np.vstack([augment_gaussian(X, y, 70, noise_std=0.08, seed=1)[0],
                       augment_mixup(X, y, 70, alpha=0.4, seed=2)[0],
                       augment_bootstrap_jitter(X, y, 70, jitter=0.03, seed=3)[0]])
    ref_y = np.concatenate([augment_gaussian(X, y, 70, noise_std=0.08, seed=1)[1],
                            augment_mixup(X, y, 70, alpha=0.4, seed=2)[1],
                            augment_bootstrap_jitter(X, y, 70, jitter=0.03, seed=3)[1]])
    aug = A.earlier_draft_augment(X, y, space="as_given")
    assert np.array_equal(aug.X.to_numpy(), ref_X)
    assert np.array_equal(aug.y, ref_y)
    assert len(aug.y) == 210 == 3 * A.N_PER_METHOD


def test_parents_are_the_rows_the_draft_copied():
    rng = np.random.RandomState(3)
    X = rng.normal(size=(50, 4))
    y = rng.uniform(2, 7, 50)
    aug = A.earlier_draft_augment(X, y, space="as_given")
    info = aug.info
    jit = info[info.method == "jitter"]
    # jitter rows keep the parent's score exactly and stay within +-3% of every parent feature
    assert np.array_equal(aug.y[jit.index], y[jit["parent"].to_numpy()])
    ratio = aug.X.to_numpy()[jit.index] / X[jit["parent"].to_numpy()]
    assert np.all(np.abs(ratio - 1) <= A.JITTER + 1e-12)
    mix = info[info.method == "mixup"]
    lam = mix["weight_a"].to_numpy()
    blend = lam * y[mix["parent_a"].to_numpy()] + (1 - lam) * y[mix["parent_b"].to_numpy()]
    assert np.allclose(aug.y[mix.index], blend)
    assert np.array_equal(mix["parent"].to_numpy(), np.where(lam >= 0.5, mix["parent_a"], mix["parent_b"]))
    gau = info[info.method == "gaussian"]
    assert np.all(np.abs(aug.y[gau.index] - y[gau["parent"].to_numpy()]) < 0.05)   # score noise SD 0.008
    assert (info["synthetic_id"] < 0).all() and list(aug.X.index) == list(info["synthetic_id"])


def test_robust_space_returns_rows_in_feature_units(features, target):
    aug = A.earlier_draft_augment(features, target)
    assert list(aug.X.columns) == list(features.columns)
    jit = aug.info[aug.info.method == "jitter"]
    # jitter multiplies the robust-scaled value z by (1 + u), |u| <= 3%: in feature units the copy moves
    # by at most 3% x |z| x IQR from its parent
    sc = RobustScaler().fit(features.to_numpy(float))
    parent = features.loc[jit["parent"]].to_numpy()
    diff = np.abs(aug.X.loc[jit["synthetic_id"]].to_numpy() - parent)
    assert np.all(diff <= A.JITTER * np.abs(sc.transform(parent)) * sc.scale_ + 1e-9)
    assert set(aug.info["parent"]) <= set(features.index)


def test_augmentation_is_deterministic_and_validates_input(features, target):
    a, b = A.earlier_draft_augment(features, target), A.earlier_draft_augment(features, target)
    assert a.X.equals(b.X) and np.array_equal(a.y, b.y) and a.info.equals(b.info)
    c = A.earlier_draft_augment(features, target, seed=11)
    assert not np.array_equal(a.y, c.y)
    with pytest.raises(ValueError, match="same number of rows"):
        A.earlier_draft_augment(features, target[:-1])
    bad = features.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        A.earlier_draft_augment(bad, target)
    with pytest.raises(ValueError, match="space"):
        A.earlier_draft_augment(features, target, space="standard")


# --------------------------------------------------------------------------------------------------
# The leak: augmentation before the split (the earlier design)
# --------------------------------------------------------------------------------------------------
def test_earlier_draft_augment_before_split_copies_test_wards(features, target):
    """Applied to all wards before the hold-out (the draft's design), synthetic training rows are made
    from the test wards: copies with the test wards' own scores, closer to them than any two real wards."""
    aug = A.earlier_draft_augment(features, target)              # all 198 wards, before any split
    te, _ = draft_holdout(len(target))
    test_wards = set(features.index[te])
    assert len(test_wards) == DRAFT_TEST_SIZE
    from_test = aug.info[aug.info["parent"].isin(test_wards)]
    assert len(from_test) >= 20, "expected many synthetic rows derived from the test wards"
    assert len(aug.parents() & test_wards) >= 20
    # jitter copies of a test ward carry exactly its score
    jit = from_test[from_test.method == "jitter"]
    assert len(jit) > 0
    assert np.array_equal(aug.y[jit.index], pd.Series(target, index=features.index).loc[jit["parent"]].to_numpy())
    # near-copies: closer to a test ward than the two closest distinct real wards are to each other
    sc = RobustScaler().fit(features.to_numpy(float))
    Z = sc.transform(features.to_numpy(float))
    Dw = cdist(Z, Z)
    np.fill_diagonal(Dw, np.inf)
    d_syn = cdist(Z[te], sc.transform(aug.X.to_numpy(float))).min(axis=1)
    assert (d_syn < Dw.min()).sum() >= 10


def test_fixed_synthetic_regressor_feeds_test_ward_copies_to_the_fit(features, target):
    syn_all = A.earlier_draft_augment(features, target)
    te, tr = draft_holdout(len(target))
    m = A.FixedSyntheticRegressor(Recorder(), syn_all).fit(features.iloc[tr], target[tr])
    seen = m.estimator_.index_
    synthetic_seen = [i for i in seen if i < 0]
    parents = set(syn_all.info.set_index("synthetic_id").loc[synthetic_seen, "parent"])
    assert parents & set(features.index[te]), "the earlier design must expose test-ward copies (that is the leak)"


# --------------------------------------------------------------------------------------------------
# In-fold augmentation never uses a test ward
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fold", range(5))
def test_in_fold_augment_never_uses_test_wards(features, target, fold):
    _, _, tr, te = V.repeated_kfold(len(target))[fold]
    train_wards, test_wards = set(features.index[tr]), set(features.index[te])
    aug = A.in_fold_augment(features.iloc[tr], target[tr])
    assert aug.parents() <= train_wards
    assert not aug.parents() & test_wards
    # synthetic scores stay within the training scores' range (+-5% for the Gaussian clip)
    assert aug.y.min() >= target[tr].min() * 0.95 - 1e-12 and aug.y.max() <= target[tr].max() * 1.05 + 1e-12


class _Spy(RegressorMixin, BaseEstimator):
    """Wraps an estimator and records the index of every fit (synthetic rows have negative ids)."""
    seen: list = []

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y, groups=None):
        _Spy.seen.append(set(int(i) for i in X.index))
        from sklearn.base import clone
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


@pytest.mark.parametrize("fold", range(3))
def test_in_fold_augmentation_inside_cv_ignores_the_test_wards(features, target, fold):
    """Through the real CV loop (wardq.validation.run_cv): changing the test wards' scores and features
    must not change the predictions for them, and no fit may see a test ward (review VE-F5: the earlier
    version of this test passed the unchanged training rows twice, so it could not fail)."""
    from wardq.models import make_model
    split = V.repeated_kfold(len(target))[fold]
    _, _, tr, te = split
    test_wards = set(int(w) for w in features.index[te])

    def factory():
        return A.InFoldAugmentedRegressor(_Spy(make_model("ridge")))

    _Spy.seen = []
    a = V.run_cv(factory, features, target, [split], n_jobs=1)
    assert _Spy.seen and all(not (s & test_wards) for s in _Spy.seen), "a fit saw a test ward"
    y2 = target.copy()
    y2[te] += 5.0
    b = V.run_cv(factory, features, y2, [split], n_jobs=1)
    assert np.array_equal(a["y_pred"].to_numpy(), b["y_pred"].to_numpy())
    X2 = features.copy()
    X2.iloc[te] = X2.iloc[te] * 7.0 + 3.0
    c = V.run_cv(factory, X2, target, [split], n_jobs=1)
    model = factory().fit(features.iloc[tr], target[tr])
    assert np.allclose(c["y_pred"].to_numpy(), model.predict(X2.iloc[te]), rtol=0, atol=1e-12)
    # the earlier design, by contrast, does feed copies of the test wards to the fit (that is the leak)
    syn_all = A.earlier_draft_augment(features, target)
    _Spy.seen = []
    V.run_cv(lambda: A.FixedSyntheticRegressor(_Spy(make_model("ridge")), syn_all), features, target, [split],
             n_jobs=1)
    parents = syn_all.info.set_index("synthetic_id")["parent"]
    seen_parents = {int(parents[i]) for s in _Spy.seen for i in s if i < 0}
    assert seen_parents & test_wards


@pytest.mark.parametrize("fold", range(5))
def test_in_fold_regressor_fits_on_training_wards_and_their_copies_only(features, target, fold):
    _, _, tr, te = V.repeated_kfold(len(target))[fold]
    train_wards, test_wards = set(features.index[tr]), set(features.index[te])
    m = A.InFoldAugmentedRegressor(Recorder(), group_tuning=True).fit(features.iloc[tr], target[tr])
    seen = m.estimator_.index_
    real_seen = {i for i in seen if i > 0}
    assert real_seen == train_wards and not real_seen & test_wards
    assert len(seen) == len(tr) + 3 * A.N_PER_METHOD
    parents = set(m.augmentation_info_["parent_a"]) | set(m.augmentation_info_["parent_b"])
    assert parents <= train_wards
    # groups for tuning: every synthetic row is in the group of BOTH its parents (mixup blends two)
    groups = m.estimator_.groups_
    info = m.augmentation_info_
    group_of = dict(zip(features.index[tr], groups[:len(tr)]))
    syn_groups = groups[len(tr):]
    assert all(group_of[a] == g == group_of[b]
               for a, b, g in zip(info["parent_a"], info["parent_b"], syn_groups))


@pytest.mark.parametrize("fold", range(3))
def test_grouped_inner_folds_never_separate_a_synthetic_row_from_its_parents(features, target, fold):
    """Review VA-4: with parent_groups, an inner GroupKFold never puts a synthetic row in inner training
    while any of its parents (including the minor parent of a mixup row) is in inner validation."""
    from sklearn.model_selection import GroupKFold
    _, _, tr, _ = V.repeated_kfold(len(target))[fold]
    aug = A.in_fold_augment(features.iloc[tr], target[tr])
    groups = A.parent_groups(features.index[tr], aug)
    rows = list(features.index[tr]) + list(aug.info["synthetic_id"])
    parents = {s: {int(a), int(b)} for s, a, b in zip(aug.info["synthetic_id"], aug.info["parent_a"],
                                                      aug.info["parent_b"])}
    n_mixup_across = 0
    for inner_tr, inner_va in GroupKFold(n_splits=5).split(np.zeros(len(rows)), groups=groups):
        va_real = {rows[i] for i in inner_va if rows[i] > 0}
        for i in inner_tr:
            if rows[i] < 0:
                assert not parents[rows[i]] & va_real, "a synthetic row is trained on while a parent validates"
    # the dominant-parent grouping of the earlier version did separate mixup rows from a parent
    dominant = np.concatenate([np.asarray(features.index[tr]), aug.info["parent"].to_numpy()])
    for inner_tr, inner_va in GroupKFold(n_splits=5).split(np.zeros(len(rows)), groups=dominant):
        va_real = {rows[i] for i in inner_va if rows[i] > 0}
        n_mixup_across += sum(bool(parents[rows[i]] & va_real) for i in inner_tr if rows[i] < 0)
    assert n_mixup_across > 0


# --------------------------------------------------------------------------------------------------
# Augmentation stays out of the main pipeline
# --------------------------------------------------------------------------------------------------
IMPORT_PATTERN = re.compile(r"(from\s+wardq\s+import\s+[^\n]*\baugmentation\b|wardq\.augmentation|"
                            r"from\s+\.augmentation|from\s+\.\s+import\s+[^\n]*\baugmentation\b)")


def test_only_the_leakage_demo_imports_augmentation():
    allowed = {ROOT / "scripts" / "03_leakage_demo.py", ROOT / "src" / "wardq" / "augmentation.py"}
    offenders = []
    for folder in ("src", "scripts", "dashboard", "tools"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            if path in allowed:
                continue
            if IMPORT_PATTERN.search(path.read_text(encoding="utf-8")):
                offenders.append(path.relative_to(ROOT).as_posix())
    assert not offenders, f"augmentation imported outside the leakage demo: {offenders}"


# --------------------------------------------------------------------------------------------------
# The demo's results agree with the benchmark
# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def leakage_demo() -> dict:
    path = ROOT / "results" / "leakage_demo.json"
    if not path.exists():
        pytest.fail("results/leakage_demo.json not found: run python scripts/03_leakage_demo.py "
                    "(or bash run_all.sh) before the tests")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def test_leakage_demo_matches_the_benchmark(leakage_demo, metrics_json):
    assert leakage_demo["quick_mode"] is False
    cv = leakage_demo["b_repeated_cv"]
    # same folds, same ridge, no augmentation -> exactly the benchmark's predictions and headline R^2
    assert cv["ridge_none_max_abs_diff_vs_02_benchmark"] <= 1e-8
    assert cv["pooled"]["ridge"]["none"]["r2_mean"] == pytest.approx(metrics_json["random_cv"]["r2_mean"], abs=1e-6)
    assert leakage_demo["data"]["n_features"] == metrics_json["n_features"]


def test_leakage_demo_shows_the_leak(leakage_demo):
    h = leakage_demo["a_holdouts"]
    assert h["n_seeds"] == 100
    et = h["test_r2"]["et_draft"]
    # the earlier design inflates the trees' test R^2 far above both honest conditions
    assert et["earlier_design"]["median"] > et["none"]["median"] + 0.2
    assert et["earlier_design"]["median"] > et["in_fold"]["median"] + 0.2
    assert h["paired"]["et_draft"]["earlier_design_minus_in_fold"]["frac_seeds_positive"] >= 0.95
    # the draft's seed 42 is a favourable split under its own design
    assert h["seed42"]["et_draft"]["earlier_design"]["percentile_among_seeds"] >= 75
    cv = leakage_demo["b_repeated_cv"]["pooled"]["et_draft"]
    assert cv["earlier_design"]["r2_mean"] > cv["none"]["r2_mean"] + 0.2
    nc = leakage_demo["d_near_copies"]["per_holdout"]
    assert nc["earlier_design"]["n_near_copy"]["median"] > 0
    assert nc["earlier_design"]["n_nearest_is_own_synthetic"]["median"] > 0
    # in-fold rows are never made from a test ward; without augmentation there are no synthetic rows
    assert nc["in_fold"]["n_nearest_is_own_synthetic"]["max"] == 0
    assert nc["in_fold"]["n_test_wards_parent_of_train_synthetic"]["max"] == 0
    assert nc["none"]["n_train_synthetic"]["max"] == 0


def leakage_doc_claims(d: dict) -> list[str]:
    """Phrases of docs/LEAKAGE.md that quote results/leakage_demo.json; each must appear verbatim."""
    h, cvp = d["a_holdouts"], d["b_repeated_cv"]["pooled"]
    t, s42, pr = h["test_r2"], h["seed42"], h["paired"]
    tests = {(x["model"], x["a"]): x for x in d["b_repeated_cv"]["tests"]}
    nc = d["d_near_copies"]
    ph, err = nc["per_holdout"]["earlier_design"], nc["test_ward_errors"]
    vl = h["validation_split_leak"]["et_draft"]
    sel = d["c_model_selection_on_one_split"]
    paper = d["comparison_with_paper"]
    e3 = paper["paper_e3_reference"]
    nums = paper["numbers"]["et_draft"]

    def f2(x):
        return f"{x:.2f}"

    def iqr(m, c):
        return f"{f2(t[m][c]['median'])} ({f2(t[m][c]['q25'])} to {f2(t[m][c]['q75'])})"

    def holm(x):
        return "Holm p < 0.001" if x["p_holm"] < 0.001 else f"Holm p = {x['p_holm']:.0f}"

    close = max(abs(nums[k]["difference"]) for k in nums if k.startswith(("holdout_median_earlier", "holdout_median_none",
                                                                         "cv_pooled_")))
    winners = sel["winner_counts"]
    return [
        f"median test R² of {f2(t['et_draft']['in_fold']['median'])} or {f2(t['et_draft']['none']['median'])}",
        f"gives {f2(cvp['et_draft']['none']['r2_mean'])} for the draft's extra trees and "
        f"{f2(cvp['ridge']['none']['r2_mean'])} for the project's ridge",
        f"adds about another +{sel['optimism_vs_winner_mean_fold_r2']['mean']:.2f} of optimism",
        f"| Extra trees (draft): median (IQR) | **{f2(t['et_draft']['earlier_design']['median'])}** "
        f"({f2(t['et_draft']['earlier_design']['q25'])} to {f2(t['et_draft']['earlier_design']['q75'])}) | "
        f"{iqr('et_draft', 'in_fold')} | {iqr('et_draft', 'none')} |",
        f"| Extra trees: the draft's own split (seed 42) | **{s42['et_draft']['earlier_design']['test_r2']:.3f}** | "
        f"{s42['et_draft']['in_fold']['test_r2']:.3f} | {s42['et_draft']['none']['test_r2']:.3f} |",
        f"| Ridge (project): median (IQR) | {iqr('ridge', 'earlier_design')} | {iqr('ridge', 'in_fold')} | "
        f"{iqr('ridge', 'none')} |",
        f"The median gain is +{pr['et_draft']['earlier_design_minus_none']['median']:.2f} R²",
        f"by a median of +{pr['et_draft']['in_fold_minus_none']['median']:.3f} (higher in "
        f"{pr['et_draft']['in_fold_minus_none']['frac_seeds_positive']:.0%} of the hold-outs, Wilcoxon p = "
        f"{pr['et_draft']['in_fold_minus_none']['wilcoxon_p']:.2g})",
        f"| Extra trees (draft) | {cvp['et_draft']['none']['r2_mean']:.3f} | {cvp['et_draft']['in_fold']['r2_mean']:.3f} "
        f"(+{tests[('et_draft', 'in_fold')]['pooled_r2_diff']:.3f}; {holm(tests[('et_draft', 'in_fold')])}) | "
        f"**{cvp['et_draft']['earlier_design']['r2_mean']:.3f}** (+{tests[('et_draft', 'earlier_design')]['pooled_r2_diff']:.3f}; "
        f"{holm(tests[('et_draft', 'earlier_design')])}) |",
        f"| Ridge (project) | **{cvp['ridge']['none']['r2_mean']:.3f}** (identical to the benchmark) | "
        f"{cvp['ridge']['in_fold']['r2_mean']:.3f} (see section 7) | {cvp['ridge']['earlier_design']['r2_mean']:.3f} "
        f"({tests[('ridge', 'earlier_design')]['pooled_r2_diff']:.3f}; {holm(tests[('ridge', 'earlier_design')])}) |",
        f"| Ridge, tuning grouped by parent wards | | {cvp['ridge']['in_fold_grouped']['r2_mean']:.3f} "
        f"({tests[('ridge', 'in_fold_grouped')]['pooled_r2_diff']:.3f}; {holm(tests[('ridge', 'in_fold_grouped')])}) | |",
        f"median alpha {cvp['ridge']['earlier_design']['ridge_alpha_median']:.0f} in the cross-validation and "
        f"{t['ridge']['earlier_design']['ridge_alpha_median']:.0f} in the hold-outs with synthetic rows from all wards, "
        f"{cvp['ridge']['none']['ridge_alpha_median']:.0f} without",
        f"its median error is {f2(err['ridge']['median_abs_err_earlier_design_with_near_copy'])} WQS points, against "
        f"{f2(err['ridge']['median_abs_err_no_augmentation_same_wards_with_near_copy'])} for the same wards",
        f"distinct real wards are {f2(nc['near_copy_threshold_rel'])} units apart",
        f"- {ph['n_near_copy']['median']:.0f} of the 33 test wards have a near-copy",
        f"- For {ph['n_nearest_is_own_synthetic']['median']:.0f} test wards, the nearest training row",
        f"a median of {f2(ph['median_nn_rel_any']['median'])} units away, against "
        f"{f2(ph['median_nn_rel_real']['median'])} units for the nearest real ward",
        f"**Seed 42:** {nc['seed42']['earlier_design']['n_near_copy']} test wards have a near-copy, and "
        f"{nc['seed42']['earlier_design']['n_train_synthetic_with_test_dominant_parent']} synthetic training rows",
        f"near-copy is {f2(err['et_draft']['median_abs_err_earlier_design_with_near_copy'])} WQS points",
        f"without augmentation** it is {f2(err['et_draft']['median_abs_err_no_augmentation_same_wards_with_near_copy'])}, "
        f"and on wards without a near-copy it is {f2(err['et_draft']['median_abs_err_earlier_design_without_near_copy'])}",
        f"(Spearman ρ = {f2(nc['spearman_n_near_copy_vs_et_test_r2_earlier_design']['rho'])}, p = "
        f"{nc['spearman_n_near_copy_vs_et_test_r2_earlier_design']['p']:.1g})",
        f"**about {vl['earlier_design']['median_n_val_related']:.0f} of the {vl['earlier_design']['median_n_val']:.0f} "
        "validation rows**",
        f"Seed 42: {vl['seed42_earlier_design']['n_val_related']} of {vl['seed42_earlier_design']['n_val']}",
        f"R² {f2(vl['earlier_design']['median_val_r2_related'])} on those related rows and "
        f"{f2(vl['earlier_design']['median_val_r2_clean_real'])} on the "
        f"{vl['earlier_design']['median_n_val_clean_real']:.0f} unrelated real wards",
        f"from {f2(t['et_draft']['none']['min'])} to {f2(t['et_draft']['none']['max'])} over the 100 hold-outs",
        f"The draft's seed 42 gave {s42['et_draft']['earlier_design']['test_r2']:.3f} under its own design. That is "
        f"the **{s42['et_draft']['earlier_design']['percentile_among_seeds']:.0f}th percentile**",
        f"Only {t['et_draft']['earlier_design']['frac_seeds_r2_ge_reported_0.827']:.0%} of hold-outs reach",
        f"has median {f2(sel['best_single_split_r2']['median'])}",
        f"**+{sel['optimism_vs_winner_mean_fold_r2']['mean']:.3f} above the same model's honest repeated-CV value**, "
        f"and higher in {sel['optimism_vs_winner_mean_fold_r2']['frac_positive']:.0%} of the splits",
        f"PLS {winners['pls']} times, extra trees {winners['et']}, population-growth OLS {winners['growth_ols']}, "
        f"the stack {winners['stack']}, random forest {winners['rf']}, and ridge only "
        + ("once" if winners.get("ridge", 0) == 1 else f"{winners.get('ridge', 0)} times"),
        f"gives +{tests[('et_draft', 'in_fold')]['pooled_r2_diff']:.3f} R² in cross-validation (not significant)",
        f"it gives a median +{pr['et_draft']['in_fold_minus_none']['median']:.3f} (Wilcoxon p = "
        f"{pr['et_draft']['in_fold_minus_none']['wilcoxon_p']:.2g})",
        f"all its parent wards: {tests[('ridge', 'in_fold_grouped')]['pooled_r2_diff']:.3f} (not significant)",
        f"ridge falls to R² {f2(cvp['ridge']['in_fold']['r2_mean'])} when augmented",
        f"(median alpha {cvp['ridge']['in_fold']['ridge_alpha_median']:.0f} instead of "
        f"{cvp['ridge']['none']['ridge_alpha_median']:.0f})",
        f"| {nums['holdout_median_earlier_design']['here']:.3f} / {nums['holdout_median_in_fold']['here']:.3f} / "
        f"{nums['holdout_median_none']['here']:.3f} | {e3['holdout_median_test_r2']['et_draft']['earlier_design']:.3f} / "
        f"{e3['holdout_median_test_r2']['et_draft']['in_fold']:.3f} / {e3['holdout_median_test_r2']['et_draft']['none']:.3f} |",
        f"| {nums['seed42_earlier_design']['here']:.3f} ({nums['seed42_earlier_design']['percentile_here']:.0f}th) | "
        f"{nums['seed42_earlier_design']['paper_e3']:.3f} ({nums['seed42_earlier_design']['percentile_paper_e3']:.0f}th) |",
        f"| {nums['cv_pooled_earlier_design']['here']:.3f} / {nums['cv_pooled_in_fold']['here']:.3f} / "
        f"{nums['cv_pooled_none']['here']:.3f} | {nums['cv_pooled_earlier_design']['paper_e3']:.3f} / "
        f"{nums['cv_pooled_in_fold']['paper_e3']:.3f} / {nums['cv_pooled_none']['paper_e3']:.3f} |",
        f"| +{paper['best_of_k_optimism_mean']['here']:.3f} (12 models, 50 CV folds) | "
        f"+{paper['best_of_k_optimism_mean']['paper_e3']:.3f} (11 models, 200 random splits) |",
        f"| median {ph['n_synthetic_within_0.05']['median']:.0f} | median {e3['holdout_median_n_near_copy_per_33']:.0f} |",
        f"agree to within {math.ceil(close * 100) / 100:.2f} R²",
        f"({nums['holdout_median_in_fold']['here']:.3f} against {nums['holdout_median_in_fold']['paper_e3']:.3f})",
        f"wards, {f2(nc['near_copy_threshold_rel'])} times the median distance",
        f"near-copies per split ({ph['n_near_copy']['median']:.0f}) than E3's threshold does "
        f"({ph['n_synthetic_within_0.05']['median']:.0f})",
    ]


# Decimal numbers on the page that are not results of the demonstration: the draft's reported test R²
# (0.827), the draft's settings (0.008 score noise), E3's definitions and constants quoted from the paper's
# audit, and the exact reproduction of E3 (outside this repository).
LEAKAGE_LITERALS = {"0.827", "0.008", "0.05", "3.36", "3.63", "0.823387", "0.369281"}
DECIMAL = re.compile(r"(?<![\w.])[−-]?\d+(?:\.\d+)+(?!\w)")


def test_leakage_doc_quotes_the_current_results(leakage_demo):
    """docs/LEAKAGE.md quotes results/leakage_demo.json: every quoted phrase must match the JSON, and every
    decimal number on the page must come from such a phrase or be a documented literal (review VA-2: hand-
    typed numbers drifted from the JSON, and only seven of them were checked)."""
    if not on_reference_platform():
        pytest.skip(f"docs/LEAKAGE.md quotes the shipped run ({reference_environment()}); on this platform "
                    f"the demonstration moves in the fourth decimal, so the quoted Wilcoxon p no longer matches")
    doc = (ROOT / "docs" / "LEAKAGE.md").read_text(encoding="utf-8")
    flat = re.sub(r"\s+", " ", doc)
    claims = leakage_doc_claims(leakage_demo)
    missing = [c for c in claims if re.sub(r"\s+", " ", c) not in flat]
    assert not missing, "docs/LEAKAGE.md does not quote the current results (update the page):\n" + "\n".join(missing)
    code_free = re.sub(r"```.*?```", " ", doc, flags=re.S)
    traced = {t.lstrip("−-") for c in claims for t in DECIMAL.findall(c)} | LEAKAGE_LITERALS
    untraced = sorted({t.lstrip("−-") for t in DECIMAL.findall(code_free)} - traced)
    assert not untraced, f"docs/LEAKAGE.md states numbers that are not traced to the JSON: {untraced}"
