"""
Prediction intervals by CV+ (Barber, Candes, Ramdas & Tibshirani 2021, Ann. Statist. 49(1)).

For a training set of n wards split into K folds, let mu_{-k} be the model fitted without fold k
and R_i = |y_i - mu_{-k(i)}(x_i)| the out-of-fold absolute residual of ward i. The level-(1 - a)
interval for a new ward x is

    [ q^-_a { mu_{-k(i)}(x) - R_i },  q^+_{1-a} { mu_{-k(i)}(x) + R_i } ]

with q^-_a the floor(a (n + 1))-th smallest and q^+_{1-a} the ceil((1 - a)(n + 1))-th smallest of
the n values. The point prediction is the model refitted on all n wards. Coverage is guaranteed
(>= 1 - 2a - small term, and close to 1 - a in practice) for exchangeable wards; it is a
marginal guarantee (on average over wards), not a per-ward one.

``nested_cvplus_intervals`` evaluates the procedure honestly: inside every training set of the
outer repeated 5-fold CV a CV+ (inner 5-fold) is fitted, and the intervals of the outer test wards
are checked against their observed WQS. Nothing about a test ward is used to build its interval.
Per ward it reports the repeat-0 interval (``per_ward``) and the interval whose bounds are averaged
over the repeats (``ward_mean``): the latter is centred on the repeat-averaged out-of-fold
prediction that the dashboard shows, and its own empirical coverage is reported (the CV+ coverage
guarantee is stated for a single CV+ fit, not for averaged bounds).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

from . import models as M
from .config import N_JOBS, N_REPEATS, N_SPLITS, PI_LEVEL, SEED
from .validation import ModelSpec, check_splits, repeated_kfold


def _make(model: ModelSpec, seed: int):
    if isinstance(model, str):
        if model in M.META_INPUTS:
            raise ValueError(f"CVPlus does not support model '{model}' (needs metadata inputs)")
        return M.make_model(model, n_jobs=1, seed=seed)
    return model()


def cvplus_bounds(V: np.ndarray, residuals: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact CV+ bounds. V[i, j] = mu_{-k(i)}(x_j) for training ward i and new ward j."""
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    n = len(residuals)
    alpha = 1.0 - level
    k_lo = math.floor(alpha * (n + 1) + 1e-9)        # 1-based ranks; tolerance guards float error
    k_hi = math.ceil((1 - alpha) * (n + 1) - 1e-9)
    lo_vals = np.sort(V - residuals[:, None], axis=0)
    hi_vals = np.sort(V + residuals[:, None], axis=0)
    lo = lo_vals[k_lo - 1] if k_lo >= 1 else np.full(V.shape[1], -np.inf)
    hi = hi_vals[k_hi - 1] if k_hi <= n else np.full(V.shape[1], np.inf)
    return lo, hi


class CVPlus:
    """
    CV+ prediction intervals around a model of ``wardq.models``.

    fit(X, y) fits the full model (point predictions) and ``n_splits`` fold models (out-of-fold
    residuals); predict_interval(X_new, level) returns (pred, lo, hi) arrays.
    """

    def __init__(self, model_name: ModelSpec = M.FINAL_MODEL, n_splits: int = N_SPLITS, seed: int = SEED):
        self.model_name = model_name
        self.n_splits = n_splits
        self.seed = seed

    def fit(self, X: pd.DataFrame, y) -> "CVPlus":
        y = np.asarray(y, float)
        n = len(y)
        if len(X) != n:
            raise ValueError("X and y must have the same number of rows")
        self.features_ = list(X.columns)
        self.full_model_ = _make(self.model_name, self.seed).fit(X, y)
        self.fold_models_ = []
        self.fold_of_ = np.full(n, -1)
        oof = np.full(n, np.nan)
        folds = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed).split(np.arange(n))
        for k, (tr, te) in enumerate(folds):
            m = _make(self.model_name, self.seed).fit(X.iloc[tr], y[tr])
            oof[te] = np.ravel(m.predict(X.iloc[te]))
            self.fold_of_[te] = k
            self.fold_models_.append(m)
        if (self.fold_of_ < 0).any() or not np.isfinite(oof).all():
            raise RuntimeError("CV+ inner folds did not cover every training ward")
        self.residuals_ = np.abs(y - oof)
        self.n_train_ = n
        return self

    def predict_interval(self, X_new: pd.DataFrame, level: float = PI_LEVEL):
        """(pred, lo, hi) for the rows of X_new at nominal coverage ``level``."""
        if not hasattr(self, "fold_models_"):
            raise RuntimeError("CVPlus is not fitted")
        missing = [c for c in self.features_ if c not in X_new.columns]
        if missing:
            raise ValueError(f"X_new is missing features {missing}")
        Xn = X_new[self.features_]
        mu = np.stack([np.ravel(m.predict(Xn)) for m in self.fold_models_])     # (K, m)
        lo, hi = cvplus_bounds(mu[self.fold_of_], self.residuals_, level)
        pred = np.ravel(self.full_model_.predict(Xn))
        return pred, lo, hi


# --------------------------------------------------------------------------------------------------
# Nested evaluation
# --------------------------------------------------------------------------------------------------
class NestedCVPlusResult(NamedTuple):
    per_ward: pd.DataFrame       # repeat-0 interval of every ward (ward_no, y_true, y_pred, pi_lo, pi_hi, covered)
    all_repeats: pd.DataFrame    # every (repeat, fold, test ward)
    summary: dict                # level, coverage (all repeats), mean width, per-repeat spread
    ward_mean: pd.DataFrame      # per ward, prediction and bounds averaged over the repeats (+ covered)


def cvplus_outer_fold(model: ModelSpec, X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, te: np.ndarray,
                      seed: int, level: float = PI_LEVEL):
    """CV+ fitted on the outer training wards ``tr`` only; (pred, lo, hi) for the test wards ``te``."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        cp = CVPlus(model, n_splits=N_SPLITS, seed=seed).fit(X.iloc[tr], np.asarray(y, float)[tr])
        return cp.predict_interval(X.iloc[te], level)


def nested_cvplus_intervals(X: pd.DataFrame, y, wards: pd.DataFrame, model: ModelSpec = M.FINAL_MODEL,
                            level: float = PI_LEVEL, n_repeats: int = N_REPEATS, seed: int = SEED,
                            n_jobs: int = N_JOBS) -> NestedCVPlusResult:
    """
    Honest out-of-fold CV+ intervals: outer repeated 5-fold CV (``n_repeats`` x 5, seed ``seed``,
    the same splits as the benchmark); inside each outer training set a CV+ with inner 5-fold
    (inner seed = seed + 100 * repeat + fold). Reports the repeat-0 interval of every ward and the
    empirical coverage / mean width over all repeats.
    """
    y = np.asarray(y, float)
    if not np.array_equal(wards["ward_no"].to_numpy(), X.index.to_numpy()):
        raise ValueError("wards and X must list the same wards in the same order")
    splits = repeated_kfold(len(y), n_repeats=n_repeats, seed=seed)
    check_splits(splits, len(y))
    outs = Parallel(n_jobs=n_jobs)(
        delayed(cvplus_outer_fold)(model, X, y, tr, te, seed + 100 * r + f, level) for r, f, tr, te in splits)
    ward = X.index.to_numpy()
    rows = []
    for (r, f, tr, te), (pred, lo, hi) in zip(splits, outs):
        rows.append(pd.DataFrame({"ward_no": ward[te].astype(int), "repeat": r, "fold": f, "y_true": y[te],
                                  "y_pred": pred, "pi_lo": lo, "pi_hi": hi}))
    allr = pd.concat(rows, ignore_index=True).sort_values(["repeat", "fold", "ward_no"]).reset_index(drop=True)
    allr["covered"] = ((allr["y_true"] >= allr["pi_lo"]) & (allr["y_true"] <= allr["pi_hi"])).astype(int)
    allr["width"] = allr["pi_hi"] - allr["pi_lo"]
    per_rep = allr.groupby("repeat").agg(coverage=("covered", "mean"), width=("width", "mean"))
    rep0 = allr[allr["repeat"] == 0].sort_values("ward_no").reset_index(drop=True)
    summary = {
        "method": "CV+ (Barber et al. 2021), inner 5-fold, nested in the outer repeated 5-fold CV",
        "model": model if isinstance(model, str) else "custom",
        "level": float(level),
        "n_repeats": int(n_repeats),
        "coverage": float(allr["covered"].mean()),
        "coverage_sd_over_repeats": float(per_rep["coverage"].std(ddof=1)) if n_repeats > 1 else None,
        "mean_width": float(allr["width"].mean()),
        "median_width": float(allr["width"].median()),
        "coverage_repeat0": float(rep0["covered"].mean()),
        "mean_width_repeat0": float(rep0["width"].mean()),
    }
    per_ward = rep0[["ward_no", "y_true", "y_pred", "pi_lo", "pi_hi", "covered"]]
    wm = (allr.groupby("ward_no", sort=True)[["y_true", "y_pred", "pi_lo", "pi_hi"]].mean().reset_index())
    wm["covered"] = ((wm["y_true"] >= wm["pi_lo"]) & (wm["y_true"] <= wm["pi_hi"])).astype(int)
    summary["coverage_ward_mean_bounds"] = float(wm["covered"].mean())
    summary["mean_width_ward_mean_bounds"] = float((wm["pi_hi"] - wm["pi_lo"]).mean())
    return NestedCVPlusResult(per_ward, allr, summary, wm)
