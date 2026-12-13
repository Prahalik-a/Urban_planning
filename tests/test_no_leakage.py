"""
No leakage: a spy transformer records the wards every fit sees. No fit -- outer, inner tuning,
stacking folds or CV+ -- may include the test wards of its outer fold, and no model adds rows
(augmentation).
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from wardq import models as M
from wardq import validation as V
from wardq.uncertainty import cvplus_outer_fold

FIT_LOG: list[frozenset] = []


class Spy(TransformerMixin, BaseEstimator):
    """Identity transformer that records the index (ward numbers) of every fit."""

    def fit(self, X, y=None):
        assert isinstance(X, pd.DataFrame), "the spy needs DataFrame input with ward numbers as index"
        assert X.index.is_unique, "duplicated rows reached a fit (augmentation?)"
        FIT_LOG.append(frozenset(int(i) for i in X.index))
        return self

    def transform(self, X):
        return X


def spied(est):
    return Pipeline([("spy", Spy()), ("est", est)])


def spy_pls():
    m = M.make_model("pls")
    m.estimator.steps.insert(0, ("spy", Spy()))          # inside the inner GridSearchCV
    return m


def spy_stack():
    m = M.make_model("stack")
    m.estimators = [(n, spied(e)) for n, e in m.estimators]   # inside the stacking folds
    return m


def spy_ridge():
    return spied(M.make_model("ridge"))


@pytest.fixture()
def splits(target):
    return V.repeated_kfold(len(target))[:5]


@pytest.mark.parametrize("factory, min_fits", [(spy_ridge, 1), (spy_pls, 31), (spy_stack, 18)])
def test_cv_fits_never_see_test_wards(features, target, splits, factory, min_fits):
    wards_arr = features.index.to_numpy()
    for split in splits:
        _, _, tr, te = split
        FIT_LOG.clear()
        oof = V.run_cv(factory, features, target, [split], n_jobs=1)
        test_wards = set(wards_arr[te].tolist())
        train_wards = set(wards_arr[tr].tolist())
        assert len(FIT_LOG) >= min_fits
        for fitted in FIT_LOG:
            assert not (fitted & test_wards), "a fit saw test wards"
            assert fitted <= train_wards
        assert set(oof["ward_no"]) == test_wards


def test_outer_fit_sees_exactly_the_training_wards(features, target, splits):
    """The outermost fit receives the training wards once each: no added (augmented) rows."""
    wards_arr = features.index.to_numpy()
    _, _, tr, te = splits[0]
    FIT_LOG.clear()
    V.run_cv(spy_ridge, features, target, [splits[0]], n_jobs=1)
    assert FIT_LOG == [frozenset(wards_arr[tr].tolist())]


def test_cvplus_nested_never_sees_test_wards(features, target, splits):
    wards_arr = features.index.to_numpy()
    _, _, tr, te = splits[0]
    FIT_LOG.clear()
    pred, lo, hi = cvplus_outer_fold(spy_ridge, features, target, tr, te, seed=1)
    assert len(FIT_LOG) == 1 + 5                      # full model + 5 inner fold models
    test_wards = set(wards_arr[te].tolist())
    assert all(not (f & test_wards) for f in FIT_LOG)
    assert len(pred) == len(te) and np.all(lo <= hi)


def test_cv_test_sets_partition_each_repeat(target):
    splits = V.repeated_kfold(len(target))
    assert len(splits) == 50
    for r in range(10):
        tests = np.concatenate([te for rr, _, _, te in splits if rr == r])
        assert np.array_equal(np.sort(tests), np.arange(len(target)))
    for _, _, tr, te in splits:
        assert not np.intersect1d(tr, te).size


def test_check_splits_rejects_overlap(target):
    tr, te = np.arange(0, 150), np.arange(140, 198)
    with pytest.raises(ValueError, match="overlap"):
        V.check_splits([(0, 0, tr, te)], len(target))


def _walk(obj, seen=None):
    """Every estimator object reachable through get_params(deep=True)."""
    seen = seen if seen is not None else []
    seen.append(obj)
    if hasattr(obj, "get_params"):
        for v in obj.get_params(deep=False).values():
            items = v if isinstance(v, (list, tuple)) else [v]
            for it in items:
                it = it[1] if isinstance(it, tuple) and len(it) == 2 else it
                if hasattr(it, "fit") or hasattr(it, "get_params"):
                    _walk(it, seen)
    return seen


@pytest.mark.parametrize("name", M.MODEL_NAMES)
def test_models_contain_no_augmentation(name):
    for obj in _walk(M.make_model(name)):
        mod = type(obj).__module__
        cls = type(obj).__name__.lower()
        assert "augment" not in mod and "augment" not in cls, (name, type(obj))
        assert not any(k in cls for k in ("smote", "resampl", "mixup", "jitter")), (name, type(obj))
        assert mod.startswith(("sklearn.", "wardq.models")), (name, mod)


def test_models_module_does_not_import_augmentation():
    src = inspect.getsource(M)
    assert "augmentation" not in src.split('"""', 2)[2]      # code after the module docstring


def test_benchmark_artefacts_are_out_of_fold(metrics_json, root, target):
    """Every ward appears exactly once per (model, scheme, repeat) in oof_predictions.csv."""
    oof = V.read_result_csv(root / "results" / "oof_predictions.csv")
    # model 'null' must survive parsing (pandas reads the string "null" as NaN unless told otherwise)
    assert set(oof["model"]) == set(M.MODEL_NAMES)
    counts = oof.groupby(["model", "scheme", "repeat", "ward_no"]).size()
    assert (counts == 1).all()
    per = oof.groupby(["model", "scheme", "repeat"])["ward_no"].nunique()
    assert (per == len(target)).all()
