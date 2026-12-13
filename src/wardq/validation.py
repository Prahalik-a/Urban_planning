"""
Cross-validation, metrics and model comparison.

* ``repeated_kfold``: repeated K-fold splits (default 10 x 5, seed 2026) -- every ward is predicted
  exactly once per repeat by a model that never saw it. With the wards in ward-number order these
  are the same splits as the paper's analysis.
* ``zone_folds``: leave-one-zone-out (8 BBMP zones): spatial extrapolation to an unseen zone.
* ``run_cv``: the outer loop. Each fold fits a fresh estimator from ``wardq.models`` on the training
  wards only (tuning is nested inside the estimator) and predicts the test wards. Results can be
  cached on disk, keyed by a hash of the model, the data, the splits, the model code and the
  package versions, so re-runs are fast and identical.
* ``pooled_summary``: metrics of each repeat's pooled out-of-fold vector, mean and SD over repeats,
  and a ward-bootstrap 95% CI of the repeat-mean R^2. The ward bootstrap holds the predictions
  fixed and treats wards as independent, so it is somewhat too narrow; ``cluster_bootstrap_ci``
  resamples whole clusters (assembly constituencies, zones) instead, as a check.
* ``within_group_skill``: R^2 around each group's own mean and Spearman correlation within groups
  (e.g. core and outer wards): how well the predictions rank wards inside a group.
* ``corrected_resampled_ttest``: Nadeau & Bengio (2003) correction for overlapping training sets.
* ``read_result_csv``: reads results/*.csv keeping the model name 'null' as a string (pandas'
  default NA parsing would turn it into NaN; ``keep_default_na=False`` does the same in plain pandas).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Union

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.model_selection import LeaveOneGroupOut, RepeatedKFold

from . import models as M
from .config import N_BOOT, N_JOBS, N_REPEATS, N_SPLITS, SEED

Split = tuple[int, int, np.ndarray, np.ndarray]
ModelSpec = Union[str, Callable[[], object]]
OOF_COLUMNS = ["ward_no", "repeat", "fold", "y_true", "y_pred", "hyperparams"]
BOTTOM_FRAC = 0.20


# --------------------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------------------
def repeated_kfold(n: int, n_splits: int = N_SPLITS, n_repeats: int = N_REPEATS, seed: int = SEED) -> list[Split]:
    """[(repeat, fold, train_idx, test_idx)] of sklearn's RepeatedKFold (positional indices)."""
    rk = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return [(i // n_splits, i % n_splits, tr, te) for i, (tr, te) in enumerate(rk.split(np.arange(n)))]


def zone_folds(wards: pd.DataFrame) -> list[Split]:
    """Leave-one-zone-out: [(0, fold, train_idx, test_idx)], one fold per zone in alphabetical order
    (see ``zone_fold_names``). Positional indices refer to the row order of ``wards``."""
    groups = wards["zone"].to_numpy()
    idx = np.arange(len(wards))
    return [(0, j, tr, te) for j, (tr, te) in enumerate(LeaveOneGroupOut().split(idx, groups=groups))]


def zone_fold_names(wards: pd.DataFrame) -> list[str]:
    """Zone held out in each fold of ``zone_folds`` (same order)."""
    return [str(wards["zone"].iloc[te[0]]) for _, _, _, te in zone_folds(wards)]


def check_splits(splits: list[Split], n: int) -> None:
    """Training and test sets must be disjoint, and a ward is tested at most once per repeat."""
    seen: dict[int, set] = {}
    for r, f, tr, te in splits:
        if np.intersect1d(tr, te).size:
            raise ValueError(f"split (repeat {r}, fold {f}): training and test wards overlap")
        if min(np.min(tr), np.min(te)) < 0 or max(np.max(tr), np.max(te)) >= n:
            raise ValueError(f"split (repeat {r}, fold {f}): index out of range")
        s = seen.setdefault(r, set())
        if s & set(te.tolist()):
            raise ValueError(f"repeat {r}: a ward is tested twice")
        s.update(te.tolist())


# --------------------------------------------------------------------------------------------------
# Outer CV loop
# --------------------------------------------------------------------------------------------------
def _fit_predict(model: ModelSpec, X: pd.DataFrame, y: np.ndarray, meta, split: Split, seed: int):
    from threadpoolctl import threadpool_limits
    r, f, tr, te = split
    name = model if isinstance(model, str) else None
    with threadpool_limits(limits=1):
        est = M.make_model(model, n_jobs=1, seed=seed) if name else model()
        Xin = M.model_input(name, X, meta)
        est.fit(Xin.iloc[tr], y[tr])
        pred = np.ravel(est.predict(Xin.iloc[te])).astype(float)
    hp = M.selected_hyperparameters(name, est)
    return r, f, te, pred, json.dumps(hp, sort_keys=True)


# Source of the model zoo and of this module, hashed once per process: a cached CV result is only
# re-used if the code that produced it is unchanged.
_CODE_HASH = hashlib.sha256(Path(M.__file__).read_bytes() + Path(__file__).read_bytes()).hexdigest()


def _cache_key(model: str, X: pd.DataFrame, y: np.ndarray, splits: list[Split], meta, seed: int) -> str:
    h = hashlib.sha256()
    parts = [model, str(seed), json.dumps(M.installed_versions(), sort_keys=True), _CODE_HASH,
             json.dumps(list(map(str, X.columns))),
             json.dumps(list(map(int, X.index)))]
    for p in parts:
        h.update(p.encode())
    h.update(np.ascontiguousarray(X.to_numpy(dtype=float)).tobytes())
    h.update(np.ascontiguousarray(y, dtype=float).tobytes())
    for c in M.META_INPUTS.get(model, ()):
        h.update(np.ascontiguousarray(meta[c].to_numpy(dtype=float)).tobytes())
    for r, f, tr, te in splits:
        h.update(f"{r}:{f}".encode())
        h.update(np.asarray(tr, np.int64).tobytes())
        h.update(np.asarray(te, np.int64).tobytes())
    return h.hexdigest()


def run_cv(model: ModelSpec, X: pd.DataFrame, y, splits: list[Split], meta: pd.DataFrame | None = None,
           n_jobs: int = N_JOBS, seed: int = SEED, cache_dir: Path | None = None) -> pd.DataFrame:
    """
    Out-of-fold predictions of ``model`` (a make_model name, or a zero-argument factory returning an
    unfitted estimator) over ``splits``.

    X: feature matrix with index ward_no; y: target aligned with the rows of X; meta: ward table
    row-aligned with X (needed by 'core_outer'). Returns a DataFrame with one row per (split, test
    ward): ward_no, repeat, fold, y_true, y_pred, hyperparams (JSON of the hyper-parameters selected
    by the inner tuning of that fold's model), sorted by repeat, fold, ward_no.
    With ``cache_dir`` (model names only) the result is stored as CSV and re-used when the hash of
    model, data, splits, code and package versions is unchanged.
    """
    y = np.asarray(y, dtype=float)
    if len(y) != len(X):
        raise ValueError("X and y must have the same number of rows")
    if not np.isfinite(y).all():
        raise ValueError("y contains NaN or inf")
    check_splits(splits, len(X))
    cache_file = None
    if cache_dir is not None:
        if not isinstance(model, str):
            raise ValueError("run_cv: caching needs a model name, not a factory")
        key = _cache_key(model, X, y, splits, meta, seed)
        cache_file = Path(cache_dir) / f"cv_{model}_{key[:20]}.csv"
        if cache_file.exists():
            return pd.read_csv(cache_file, float_precision="round_trip", dtype={"hyperparams": str})
    outs = Parallel(n_jobs=n_jobs)(delayed(_fit_predict)(model, X, y, meta, s, seed) for s in splits)
    ward = X.index.to_numpy()
    rows = []
    for r, f, te, pred, hp in outs:
        rows.append(pd.DataFrame({"ward_no": ward[te].astype(int), "repeat": int(r), "fold": int(f),
                                  "y_true": y[te], "y_pred": pred, "hyperparams": hp}))
    oof = (pd.concat(rows, ignore_index=True).sort_values(["repeat", "fold", "ward_no"])
           .reset_index(drop=True)[OOF_COLUMNS])
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        oof.to_csv(cache_file, index=False, lineterminator="\n")
    return oof


def read_result_csv(path: Path) -> pd.DataFrame:
    """Read a results CSV safely: the model name 'null' stays a string (pandas' default would turn it
    into NaN), empty cells become NaN and floats are read back exactly."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""], float_precision="round_trip")


def fold_hyperparameters(oof: pd.DataFrame) -> pd.DataFrame:
    """One row per (repeat, fold) with the JSON of the selected hyper-parameters."""
    return oof.groupby(["repeat", "fold"], as_index=False)["hyperparams"].first()


# --------------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------------
def metrics(y, yhat, bottom_frac: float = BOTTOM_FRAC) -> dict:
    """r2, rmse, mae, spearman and bottom20_precision (share of the k = 20% lowest-WQS wards that are
    among the k lowest predictions; equals recall at fixed k)."""
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    if y.shape != yhat.shape or len(y) < 3:
        raise ValueError("metrics needs two vectors of equal length >= 3")
    resid = y - yhat
    k = max(1, int(round(bottom_frac * len(y))))
    worst = set(np.argsort(y, kind="stable")[:k])
    worst_pred = set(np.argsort(yhat, kind="stable")[:k])
    return {
        "r2": float(1.0 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "mae": float(np.mean(np.abs(resid))),
        "spearman": float(stats.spearmanr(y, yhat).statistic),
        "bottom20_precision": len(worst & worst_pred) / k,
    }


def oof_matrix(oof: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ward_no, y_true, P) with P[r, i] = prediction of ward i in repeat r. Requires every ward to be
    predicted exactly once in every repeat."""
    counts = oof.groupby(["repeat", "ward_no"]).size()
    if (counts != 1).any():
        raise ValueError("each ward must be predicted exactly once per repeat")
    P = oof.pivot(index="repeat", columns="ward_no", values="y_pred").sort_index()
    if P.isna().any().any():
        raise ValueError("every ward must be predicted in every repeat")
    y = oof.groupby("ward_no")["y_true"].first().loc[P.columns].to_numpy(float)
    return P.columns.to_numpy(), y, P.to_numpy(float)


def _r2_rows(y: np.ndarray, P: np.ndarray) -> np.ndarray:
    return 1.0 - np.sum((P - y) ** 2, axis=1) / np.sum((y - y.mean()) ** 2)


def pooled_summary(oof: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """
    Metrics of each repeat's pooled out-of-fold vector, summarised over repeats: '<metric>' = mean,
    '<metric>_sd' = SD (None with a single repeat). 'r2_mean'/'r2_sd' as headline names, and
    'r2_ci95' = 2.5-97.5% ward-bootstrap interval (``n_boot`` resamples of the wards) of the
    repeat-mean pooled R^2 (the headline estimand). Also metrics of the repeat-averaged prediction.
    """
    wards, y, P = oof_matrix(oof)
    per_rep = [metrics(y, p) for p in P]
    R = len(per_rep)
    out: dict = {"n_repeats": R, "n_wards": int(len(y))}
    for k in per_rep[0]:
        v = np.array([m[k] for m in per_rep])
        out[k] = float(v.mean())
        out[f"{k}_sd"] = float(v.std(ddof=1)) if R > 1 else None
    out["r2_mean"], out["r2_sd"] = out["r2"], out["r2_sd"]
    rng = np.random.RandomState(seed)
    n = len(y)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, n)
        boot[b] = _r2_rows(y[idx], P[:, idx]).mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out["r2_ci95"] = [float(lo), float(hi)]
    out["oof_mean_metrics"] = metrics(y, P.mean(axis=0))
    return out


def cluster_bootstrap_ci(oof: pd.DataFrame, cluster_of_ward: pd.Series, unit: str, n_boot: int = N_BOOT,
                         seed: int = SEED) -> dict:
    """
    95% CI of the repeat-mean pooled R^2 when whole clusters of wards are resampled with replacement
    (``cluster_of_ward``: ward_no -> cluster label, e.g. assembly constituency or zone). Like the ward
    bootstrap it holds the out-of-fold predictions fixed, but it keeps spatially related wards
    together, so it is wider when errors are clustered. With few clusters it is itself approximate.
    """
    wards, y, P = oof_matrix(oof)
    labels = pd.Series(cluster_of_ward).reindex(wards)
    if labels.isna().any():
        raise ValueError(f"cluster_bootstrap_ci: no cluster for wards {wards[labels.isna().to_numpy()].tolist()}")
    clusters = np.array(sorted(labels.unique(), key=str))
    members = [np.flatnonzero(labels.to_numpy() == c) for c in clusters]
    rng = np.random.RandomState(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.randint(0, len(clusters), len(clusters))])
        boot[b] = _r2_rows(y[idx], P[:, idx]).mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"unit": unit, "n_clusters": int(len(clusters)), "n_boot": int(n_boot), "ci95": [float(lo), float(hi)]}


def within_group_skill(oof: pd.DataFrame, group_of_ward: pd.Series) -> dict:
    """
    Skill inside each group of wards (e.g. core and outer): per repeat, R^2 around the group's own
    observed mean (1 - SSE / SS around the group mean, raw out-of-fold predictions, so a bias of
    the group counts as error) and the Spearman correlation within the group; mean over repeats.
    """
    labels = pd.Series(group_of_ward)
    out = {}
    for g in sorted(labels.unique(), key=str):
        wards = set(labels.index[labels == g])
        r2, rho = [], []
        for _, d in oof[oof["ward_no"].isin(wards)].groupby("repeat"):
            yv, pv = d["y_true"].to_numpy(float), d["y_pred"].to_numpy(float)
            r2.append(1.0 - np.sum((yv - pv) ** 2) / np.sum((yv - yv.mean()) ** 2))
            rho.append(float(stats.spearmanr(yv, pv).statistic))
        out[str(g)] = {"n": len(wards), "r2_around_group_mean": float(np.mean(r2)),
                       "spearman": float(np.mean(rho))}
    return out


def fold_scores(oof: pd.DataFrame) -> pd.DataFrame:
    """Per-fold test metrics: repeat, fold, n_test, mse, r2 (r2 NaN for folds with < 3 wards)."""
    rows = []
    for (r, f), g in oof.groupby(["repeat", "fold"]):
        e = g["y_true"].to_numpy() - g["y_pred"].to_numpy()
        ss = np.sum((g["y_true"] - g["y_true"].mean()) ** 2)
        rows.append({"repeat": int(r), "fold": int(f), "n_test": int(len(g)), "mse": float(np.mean(e ** 2)),
                     "r2": float(1 - np.sum(e ** 2) / ss) if len(g) >= 3 else np.nan})
    return pd.DataFrame(rows)


def corrected_resampled_ttest(diff, n_train: float, n_test: float) -> tuple[float, float]:
    """
    Nadeau & Bengio (2003) corrected resampled t-test for repeated K-fold CV. ``diff`` holds the
    per-fold differences of a score between two models evaluated on IDENTICAL folds (length J).
    The variance is inflated by (1/J + n_test/n_train) for the overlap of training sets.
    Returns (t, two-sided p) with J - 1 degrees of freedom.
    """
    d = np.asarray(diff, float)
    J = len(d)
    if J < 2:
        raise ValueError("need at least two folds")
    mean, var = d.mean(), d.var(ddof=1)
    if var == 0:
        return (0.0, 1.0) if mean == 0 else (float(np.sign(mean) * np.inf), 0.0)
    t = mean / np.sqrt((1.0 / J + n_test / n_train) * var)
    return float(t), float(2 * stats.t.sf(abs(t), df=J - 1))


def paired_comparison(oof_a: pd.DataFrame, oof_b: pd.DataFrame) -> dict:
    """Corrected resampled t-test of the per-fold MSE of model A minus model B (identical folds
    required). Negative mean_diff_mse = A is more accurate."""
    fa, fb = fold_scores(oof_a), fold_scores(oof_b)
    m = fa.merge(fb, on=["repeat", "fold"], suffixes=("_a", "_b"))
    if len(m) != len(fa) or len(m) != len(fb) or not (m["n_test_a"] == m["n_test_b"]).all():
        raise ValueError("paired_comparison: the two CV runs do not use identical folds")
    for (r, f), ga in oof_a.groupby(["repeat", "fold"]):
        gb = oof_b[(oof_b["repeat"] == r) & (oof_b["fold"] == f)]
        if set(ga["ward_no"]) != set(gb["ward_no"]):
            raise ValueError("paired_comparison: the two CV runs do not use identical folds")
    n = oof_a.groupby("repeat")["ward_no"].nunique().max()
    n_test = float(m["n_test_a"].mean())
    diff = (m["mse_a"] - m["mse_b"]).to_numpy()
    t, p = corrected_resampled_ttest(diff, n_train=n - n_test, n_test=n_test)
    return {"mean_diff_mse": float(diff.mean()), "t": t, "p": p, "n_folds": int(len(diff))}
