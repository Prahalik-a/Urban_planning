"""
03 -- The earlier draft's leak, measured (owner's issues 1, 6 and 7).

The earlier draft (dashboard/sir_pipeline.py) reported a test R^2 of 0.827 for extra trees. It made
210 synthetic rows from ALL 198 wards (re-implemented in wardq.augmentation.earlier_draft_augment)
and only then set 33 test wards aside (shuffle with seed 42), so near-copies of the test wards --
with their scores -- were in the training data. It then split the remaining rows 80/20 into
training and validation rows (random_state 42) and fitted the models on the training rows.

This script repeats that protocol on the project's 198 wards and 105 features, with the draft's
extra trees (RobustScaler + 200 trees, max depth 10, random_state 42) and with the project's ridge
(wardq.models 'ridge'), and measures:

  (a) hold-outs    100 random 33-ward hold-outs (shuffle seeds 0-99; seed 42 is the draft's split)
                   under three conditions: earlier_design (synthetic rows made from all wards before
                   the hold-out, then the draft's 80/20 training/validation split of real and
                   synthetic rows), in_fold (the real working wards are split 80/20 first, exactly as
                   for 'none', and synthetic rows are made from the training wards only) and none.
                   in_fold and none therefore fit on the same real training wards. Median / IQR of
                   the test R^2, percentile of seed 42, and the leak into the draft's validation
                   split (issue 6).
  (b) repeated CV  the 10 x 5 folds of scripts/02_benchmark.py: no augmentation vs in-fold
                   augmentation vs the earlier design inside every fold (paired corrected t-tests,
                   Holm); for ridge also in-fold augmentation with parent-grouped tuning.
  (c) selection    optimism of reporting the best of the project's 12 models on one split: best
                   fold R^2 in every fold of the 10 x 5 CV (results/oof_predictions.csv) against
                   the winner's own repeated-CV value.
  (d) near-copies  distance from every test ward to its nearest training row, real vs synthetic.

The project itself never augments (wardq.models contains no augmentation; tests/test_no_leakage.py).

Outputs
  results/leakage_demo.json            every summary number, with a comparison with the paper's E3
  results/leakage_demo_holdouts.csv    one row per hold-out seed x condition x model
  results/leakage_demo_cv_folds.csv    one row per CV fold x condition x model
  results/figures/leakage_demo.png     four-panel summary figure

Needs scripts/01 and 02 first (reads data/processed/, results/oof_predictions.csv and
results/benchmark.csv). About 3 min on 3 cores.

Run:  python scripts/03_leakage_demo.py [--quick]
      --quick: 6 hold-out seeds and 2 CV repeats, written to results/cache/leakage_quick/ (smoke test)
"""
import sys, pathlib  # noqa: E401
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from typing import NamedTuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from sklearn.ensemble import ExtraTreesRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import GridSearchCV, GroupKFold, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import RobustScaler, StandardScaler  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from wardq import augmentation as A  # noqa: E402
from wardq import models as M  # noqa: E402
from wardq import validation as V  # noqa: E402
from wardq.config import (CACHE, DATA_PROCESSED, FIGURES, N_JOBS, N_REPEATS, N_SPLITS, RESULTS, SEED,  # noqa: E402
                          TARGET, WARD_FEATURES, ensure_dir, fingerprint, limit_threads, rel, wardq_sources)
from wardq.data import load_wards  # noqa: E402
from wardq.features import build_features, load_ward_features  # noqa: E402

# ---- the earlier draft's protocol (sir_pipeline.py), kept verbatim --------------------------------
EARLIER_SEED = 42            # np.random.seed(42) before the hold-out shuffle; random_state everywhere
TEST_SIZE = 33               # real wards held out
VAL_FRACTION = 0.20          # train/validation split of the working set (real + synthetic rows)
REPORTED_ET_R2 = 0.827       # the draft's reported extra-trees test R^2
N_HOLDOUTS = 100             # hold-out shuffle seeds 0..99
# ---- diagnostics -----------------------------------------------------------------------------------
# A near-copy is a synthetic training row closer to a test ward than any two distinct real wards are to
# each other (data-driven; ~0.44 x the median nearest-ward distance here). Counts within fixed fractions
# of the median distance are also reported (0.05 = the paper's E3 definition).
REL_THRESHOLDS = (0.05, 0.10, 0.25)
CONDITIONS = ("earlier_design", "in_fold", "none")
CV_CONDITIONS = ("none", "in_fold", "in_fold_grouped", "earlier_design")
MODELS = ("et_draft", "ridge")
MODEL_LABELS = {"et_draft": "Extra trees (earlier draft: 200 trees, max depth 10)",
                "ridge": "Ridge (the project's final model)"}
CONDITION_LABELS = {
    "earlier_design": "Earlier design: synthetic rows from all wards, made before the split",
    "in_fold": "Synthetic rows from the training wards only (made after the hold-out and validation splits)",
    "in_fold_grouped": "Synthetic rows from the training wards only; tuning grouped by parent wards",
    "none": "No augmentation (the project)",
}

# ---- the paper's leakage audit (E3), for comparison ---------------------------------------------------
# Source: the paper's analysis, results/e3_leakage.json. Same 198 wards, official target, same hold-out
# seeds, same draft protocol and augmentation code; different features (the draft's
# dataset_model_ready.csv: 124 columns chosen with the target on all wards, robust-scaled on all
# wards) and, for ridge, the draft's Ridge(alpha=10) instead of the project's tuned ridge.
PAPER_E3 = {
    "features": "earlier draft's dataset_model_ready.csv (124 columns selected with the target on all "
                "198 wards, RobustScaler fitted on all wards)",
    "ridge_variant": "Ridge(alpha=10) on robust-scaled features (the draft's ridge)",
    "holdout_median_test_r2": {
        "et_draft": {"earlier_design": 0.6910, "in_fold": 0.3313, "none": 0.3048},
        "ridge": {"earlier_design": 0.3713, "in_fold": -0.0946, "none": -0.0708},
    },
    "holdout_iqr_test_r2": {
        "et_draft": {"earlier_design": [0.6185, 0.7376], "in_fold": [0.2220, 0.4179], "none": [0.1935, 0.3884]},
        "ridge": {"earlier_design": [0.2747, 0.4776], "in_fold": [-0.3237, 0.0514], "none": [-0.3005, 0.0920]},
    },
    "seed42_test_r2": {
        "et_draft": {"earlier_design": 0.8234, "in_fold": 0.3831, "none": 0.3693},
        "ridge": {"earlier_design": 0.5135, "in_fold": 0.0885, "none": 0.1603},
    },
    "seed42_percentile_earlier_design": {"et_draft": 97.0, "ridge": 85.0},
    "cv_pooled_r2": {
        "et_draft": {"none": 0.3091, "in_fold": 0.3190, "earlier_design": 0.7131},
        "ridge": {"none": -0.0556, "in_fold": -0.2173, "earlier_design": 0.4101},
    },
    "best_of_11_optimism_mean": 0.0655,
    "best_of_11_definition": "best test R^2 of the draft's 11 regressors on 200 random 80/20 splits minus the "
                             "winner's per-fold 10 x 5 CV R^2",
    "seed42_n_test_wards_with_synthetic_near_copy": 9,
    "seed42_median_nn_rel_earlier_design": 0.0899,
    "holdout_median_n_near_copy_per_33": 10.0,
}
FINGERPRINT_FILES = (wardq_sources("data", "features", "models", "validation", "augmentation")
                     + [ROOT / "scripts" / "03_leakage_demo.py", WARD_FEATURES, DATA_PROCESSED / "wards.csv",
                        RESULTS / "oof_predictions.csv", RESULTS / "benchmark.csv"])
OUT_FILES = {"json": "leakage_demo.json", "holdouts": "leakage_demo_holdouts.csv",
             "cv": "leakage_demo_cv_folds.csv", "figure": "leakage_demo.png"}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def rounded(obj, nd: int = 6):
    """Round floats for the JSON output (stable, readable; full precision stays in the CSVs).
    NaN (a quantity that is undefined, e.g. R^2 on an empty subset) becomes null; inf is an error."""
    if isinstance(obj, dict):
        return {str(k): rounded(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        if np.isnan(obj):
            return None
        if not np.isfinite(obj):
            raise ValueError("infinite number in JSON output")
        return round(float(obj), nd)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_json(obj, path: pathlib.Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rounded(obj), fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def describe(v) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0}
    q05, q25, med, q75, q95 = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "p05": float(q05), "q25": float(q25), "median": float(med),
            "q75": float(q75), "p95": float(q95), "max": float(v.max())}


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 3:
        return float("nan")
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


# --------------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------------
def make_et_draft():
    """The earlier draft's extra trees (sir_pipeline.py), after its RobustScaler (n_jobs 1)."""
    return Pipeline([("scale", RobustScaler()),
                     ("model", ExtraTreesRegressor(n_estimators=200, max_depth=10, random_state=EARLIER_SEED,
                                                   n_jobs=1))])


def make_base(model: str):
    if model == "et_draft":
        return make_et_draft()
    if model == "ridge":
        return M.make_model("ridge")
    raise ValueError(f"unknown model {model!r}")


def make_grouped_ridge() -> GridSearchCV:
    """The project's ridge (same scaling and alpha grid), tuned by GroupKFold with
    ``augmentation.parent_groups`` so that every synthetic row stays in the inner fold of all its
    parent wards (the safe way to tune on augmented data)."""
    return GridSearchCV(Pipeline([("scale", StandardScaler()), ("model", Ridge())]),
                        {"model__alpha": M.RIDGE_ALPHAS}, cv=GroupKFold(n_splits=5),
                        scoring="neg_mean_squared_error", error_score="raise")


def cv_estimator(model: str, condition: str, syn_all: A.Augmentation):
    if condition == "none":
        return make_base(model)
    if condition == "in_fold":
        return A.InFoldAugmentedRegressor(make_base(model))
    if condition == "in_fold_grouped":
        if model != "ridge":
            raise ValueError("in_fold_grouped is defined for ridge only (the draft's trees are not tuned)")
        return A.InFoldAugmentedRegressor(make_grouped_ridge(), group_tuning=True)
    if condition == "earlier_design":
        return A.FixedSyntheticRegressor(make_base(model), syn_all)
    raise ValueError(f"unknown condition {condition!r}")


def ridge_alpha(est) -> float:
    """Selected ridge alpha of a fitted (possibly wrapped) ridge; NaN for other models."""
    inner = getattr(est, "estimator_", est)
    if isinstance(inner, GridSearchCV):
        return float(inner.best_params_["model__alpha"])
    if isinstance(inner, Pipeline) and hasattr(inner.named_steps.get("model"), "alpha_"):
        return float(inner.named_steps["model"].alpha_)
    return float("nan")


# --------------------------------------------------------------------------------------------------
# (a) + (d): the draft's hold-out protocol
# --------------------------------------------------------------------------------------------------
def holdout_split(hold_seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The draft's split: shuffle the ward positions with seed ``hold_seed``; first 33 = test."""
    idx = np.arange(n)
    np.random.RandomState(hold_seed).shuffle(idx)        # == np.random.seed(s); np.random.shuffle(idx)
    return idx[:TEST_SIZE], idx[TEST_SIZE:]


class WorkingSet(NamedTuple):
    X: pd.DataFrame          # real working wards (index ward_no), then synthetic rows (negative ids)
    y: np.ndarray
    synthetic: np.ndarray    # bool per row
    family: list             # frozenset of the wards each row is made from (a real ward: itself)
    dominant: np.ndarray     # dominant parent ward of each row (a real ward: itself)


def working_set(X: pd.DataFrame, y: np.ndarray, wr: np.ndarray, condition: str,
                syn_all: A.Augmentation) -> tuple[WorkingSet, np.ndarray, np.ndarray]:
    """The working set of one hold-out and its (training, validation) row positions.

    earlier_design: the real working wards plus the 210 rows made from all wards before the hold-out,
                    split 80/20 together (the draft's protocol: copies end up on both sides).
    none:           the real working wards, split 80/20 (random_state 42).
    in_fold:        the same 80/20 split of the real working wards as 'none'; synthetic rows are made
                    from the training wards only and added to training; validation = real wards only.
    """
    real = X.iloc[wr]
    wards = real.index.to_numpy()
    fam = [frozenset([int(w)]) for w in wards]
    tr_real, va_real = train_test_split(np.arange(len(wr)), test_size=VAL_FRACTION, random_state=EARLIER_SEED)
    if condition == "none":
        ws = WorkingSet(real, y[wr].copy(), np.zeros(len(wr), bool), fam, wards.copy())
        return ws, tr_real, va_real
    if condition == "in_fold":
        aug = A.in_fold_augment(real.iloc[tr_real], y[wr][tr_real])
    elif condition == "earlier_design":
        aug = syn_all
    else:
        raise ValueError(f"unknown condition {condition!r}")
    fam += [frozenset([int(a), int(b)]) for a, b in zip(aug.info["parent_a"], aug.info["parent_b"])]
    ws = WorkingSet(pd.concat([real, aug.X]), np.concatenate([y[wr], aug.y]),
                    np.r_[np.zeros(len(wr), bool), np.ones(len(aug.y), bool)], fam,
                    np.concatenate([wards, aug.info["parent"].to_numpy()]))
    if condition == "in_fold":
        synthetic_rows = np.arange(len(wr), len(ws.y))
        return ws, np.concatenate([tr_real, synthetic_rows]), va_real
    tr, va = train_test_split(np.arange(len(ws.y)), test_size=VAL_FRACTION, random_state=EARLIER_SEED)
    return ws, tr, va


class DiagSpace(NamedTuple):
    """Space of the near-copy diagnostics: the draft's augmentation space (RobustScaler on all wards)."""
    scaler: RobustScaler
    Z: np.ndarray            # all wards, scaled
    d_med: float             # median distance from a ward to its nearest other ward
    near_copy_rel: float     # smallest distance between two distinct wards / d_med


def diag_space(X: pd.DataFrame) -> DiagSpace:
    scaler = RobustScaler().fit(X.to_numpy(float))
    Z = scaler.transform(X.to_numpy(float))
    D = cdist(Z, Z)
    np.fill_diagonal(D, np.inf)
    nn = D.min(axis=1)
    d_med = float(np.median(nn))
    return DiagSpace(scaler, Z, d_med, float(nn.min() / d_med))


def nearcopy_stats(test_pos: np.ndarray, test_wards: np.ndarray, Xtr: pd.DataFrame, ws: WorkingSet, tr: np.ndarray,
                   ds: DiagSpace) -> tuple[dict, pd.DataFrame]:
    """Distances (relative to the median nearest-ward distance) from each test ward to its nearest
    training row: any row, real wards only, synthetic rows only."""
    D = cdist(ds.Z[test_pos], ds.scaler.transform(Xtr.to_numpy(float))) / ds.d_med
    syn = ws.synthetic[tr]
    d_any = D.min(axis=1)
    d_real = D[:, ~syn].min(axis=1)
    d_syn = D[:, syn].min(axis=1) if syn.any() else np.full(len(test_pos), np.inf)
    nearest = D.argmin(axis=1)
    fam_tr = [ws.family[i] for i in tr]
    own = np.array([bool(syn[j]) and int(w) in fam_tr[j] for w, j in zip(test_wards, nearest)])
    syn_family = set().union(*[f for f, s in zip(fam_tr, syn) if s]) if syn.any() else set()
    test_set = set(int(w) for w in test_wards)
    dom_tr = ws.dominant[tr]
    out = {
        "n_train_rows": int(len(tr)), "n_train_real": int((~syn).sum()), "n_train_synthetic": int(syn.sum()),
        "n_near_copy": int((d_syn < ds.near_copy_rel).sum()),
        "n_nearest_is_own_synthetic": int(own.sum()),
        "n_test_wards_parent_of_train_synthetic": len(test_set & syn_family),
        "n_train_synthetic_with_test_dominant_parent": int(sum(bool(s) and int(d) in test_set
                                                               for s, d in zip(syn, dom_tr))),
        "median_nn_rel_any": float(np.median(d_any)), "median_nn_rel_real": float(np.median(d_real)),
    }
    for t in REL_THRESHOLDS:
        out[f"n_synthetic_within_{t:g}"] = int((d_syn < t).sum())
    per_ward = pd.DataFrame({"ward_no": test_wards.astype(int), "d_any_rel": d_any, "d_real_rel": d_real,
                             "d_syn_rel": d_syn, "nearest_is_own_synthetic": own})
    return out, per_ward


def validation_leak(ws: WorkingSet, tr: np.ndarray, va: np.ndarray, y_va_pred: np.ndarray) -> dict:
    """The draft's validation split (issue 6): R^2 on validation rows that share a parent ward with a
    training row ('related') vs real validation wards with no relative in training ('clean')."""
    fam_train = set().union(*[ws.family[i] for i in tr])
    related = np.array([bool(ws.family[i] & fam_train) for i in va])
    clean_real = ~related & ~ws.synthetic[va]
    y_va = ws.y[va]
    return {"n_val": int(len(va)), "n_val_related": int(related.sum()), "n_val_clean_real": int(clean_real.sum()),
            "val_r2_all": r2(y_va, y_va_pred), "val_r2_related": r2(y_va[related], y_va_pred[related]),
            "val_r2_clean_real": r2(y_va[clean_real], y_va_pred[clean_real])}


def holdout_task(X: pd.DataFrame, y: np.ndarray, ds: DiagSpace, syn_all: A.Augmentation,
                 hold_seed: int) -> tuple[list, list]:
    """All conditions and models for one hold-out seed. Returns (summary rows, per-test-ward rows)."""
    from threadpoolctl import threadpool_limits
    te, wr = holdout_split(hold_seed, len(y))
    test_wards = X.index.to_numpy()[te]
    rows, ward_rows = [], []
    with threadpool_limits(limits=1):
        for cond in CONDITIONS:
            ws, tr, va = working_set(X, y, wr, cond, syn_all)
            Xtr, ytr = ws.X.iloc[tr], ws.y[tr]
            nc, per_ward = nearcopy_stats(te, test_wards, Xtr, ws, tr, ds)
            for model in MODELS:
                est = make_base(model).fit(Xtr, ytr)
                p_te = np.ravel(est.predict(X.iloc[te]))
                p_tr = np.ravel(est.predict(Xtr))
                p_va = np.ravel(est.predict(ws.X.iloc[va]))
                m = V.metrics(y[te], p_te)
                rows.append({"seed": hold_seed, "condition": cond, "model": model,
                             "test_r2": m["r2"], "test_rmse": m["rmse"], "test_spearman": m["spearman"],
                             "train_r2": r2(ytr, p_tr), **validation_leak(ws, tr, va, p_va),
                             "ridge_alpha": ridge_alpha(est), **nc})
                ward_rows.append(per_ward.assign(seed=hold_seed, condition=cond, model=model,
                                                 abs_err=np.abs(y[te] - p_te)))
    return rows, ward_rows


def run_holdouts(X, y, ds: DiagSpace, syn_all, seeds) -> tuple[pd.DataFrame, pd.DataFrame]:
    outs = Parallel(n_jobs=N_JOBS)(delayed(holdout_task)(X, y, ds, syn_all, s) for s in seeds)
    rows = [r for o in outs for r in o[0]]
    wards = pd.concat([w for o in outs for w in o[1]], ignore_index=True)
    df = pd.DataFrame(rows).sort_values(["seed", "condition", "model"]).reset_index(drop=True)
    return df, wards


def summarise_holdouts(H: pd.DataFrame, W: pd.DataFrame, ds: DiagSpace) -> dict:
    out: dict = {"protocol": (f"{TEST_SIZE} real wards held out (shuffle seed s = 0..{H['seed'].max()}); the other "
                              f"wards split {1 - VAL_FRACTION:.0%}/{VAL_FRACTION:.0%} into training/validation "
                              f"(random_state {EARLIER_SEED}): earlier_design splits the real wards together with "
                              "the synthetic rows made from all wards (the draft); none and in_fold split the real "
                              "wards identically, and in_fold adds synthetic rows made from the training wards only; "
                              "models fitted on the training rows; test R^2 on the held-out real wards"),
                 "n_seeds": int(H["seed"].nunique()), "conditions": {c: CONDITION_LABELS[c] for c in CONDITIONS},
                 "models": {m: MODEL_LABELS[m] for m in MODELS}, "test_r2": {}, "seed42": {}, "paired": {},
                 "validation_split_leak": {}}
    has42 = EARLIER_SEED in set(H["seed"])
    for model in MODELS:
        out["test_r2"][model], out["seed42"][model] = {}, {}
        for cond in CONDITIONS:
            v = H[(H.model == model) & (H.condition == cond)].sort_values("seed")
            d = describe(v["test_r2"])
            d["frac_seeds_r2_ge_reported_0.827"] = float((v["test_r2"] >= REPORTED_ET_R2).mean())
            d["test_rmse_median"] = float(v["test_rmse"].median())
            d["test_spearman_median"] = float(v["test_spearman"].median())
            d["train_r2_median"] = float(v["train_r2"].median())
            if model == "ridge":
                d["ridge_alpha_median"] = float(v["ridge_alpha"].median())
            out["test_r2"][model][cond] = d
            if has42:
                s42 = float(v.loc[v.seed == EARLIER_SEED, "test_r2"].iloc[0])
                out["seed42"][model][cond] = {
                    "test_r2": s42,
                    "percentile_among_seeds": float(stats.percentileofscore(v["test_r2"], s42, kind="weak"))}
        piv = H[H.model == model].pivot(index="seed", columns="condition", values="test_r2")
        for a, b in (("earlier_design", "none"), ("earlier_design", "in_fold"), ("in_fold", "none")):
            diff = (piv[a] - piv[b]).to_numpy()
            w = stats.wilcoxon(diff) if np.any(diff != 0) else None
            out["paired"][model] = out["paired"].get(model, {})
            out["paired"][model][f"{a}_minus_{b}"] = {
                **describe(diff), "frac_seeds_positive": float((diff > 0).mean()),
                "wilcoxon_p": float(w.pvalue) if w is not None else 1.0}
        vl = H[(H.model == model)]
        out["validation_split_leak"][model] = {
            cond: {"median_n_val": float(g["n_val"].median()),
                   "median_n_val_related": float(g["n_val_related"].median()),
                   "median_n_val_clean_real": float(g["n_val_clean_real"].median()),
                   "median_val_r2_all": float(g["val_r2_all"].median()),
                   "median_val_r2_related": float(g["val_r2_related"].median()),
                   "median_val_r2_clean_real": float(g["val_r2_clean_real"].median()),
                   "median_test_r2": float(g["test_r2"].median())}
            for cond, g in vl.groupby("condition")}
        if has42:
            g = vl[(vl.seed == EARLIER_SEED) & (vl.condition == "earlier_design")].iloc[0]
            out["validation_split_leak"][model]["seed42_earlier_design"] = {
                k: g[k] for k in ("n_val", "n_val_related", "n_val_clean_real", "val_r2_all", "val_r2_related",
                                  "val_r2_clean_real")}
    out["near_copies"] = summarise_nearcopies(H, W, has42, ds)
    return out


def summarise_nearcopies(H: pd.DataFrame, W: pd.DataFrame, has42: bool, ds: DiagSpace) -> dict:
    """(d) Near-copy diagnostics: per hold-out (counts of 33) and per test ward (errors)."""
    one = H[H.model == MODELS[0]]              # distances do not depend on the model
    out: dict = {
        "space": ("project features, RobustScaler fitted on all 198 wards (the space the draft augmented in), "
                  "Euclidean distance divided by the median nearest-neighbour distance between real wards"),
        "median_nearest_ward_distance": ds.d_med,
        "near_copy_threshold_rel": ds.near_copy_rel,
        "near_copy_definition": (f"a synthetic training row closer to the test ward than the two closest distinct "
                                 f"real wards are to each other ({ds.near_copy_rel:.3f} x the median distance); "
                                 "n_synthetic_within_<t>: closer than t x the median distance (t = 0.05 is the "
                                 "paper's E3 definition)"),
        "per_holdout": {},
    }
    keys = ["n_train_synthetic", "n_near_copy", "n_nearest_is_own_synthetic", "n_test_wards_parent_of_train_synthetic",
            "n_train_synthetic_with_test_dominant_parent", "median_nn_rel_any", "median_nn_rel_real"] + \
        [f"n_synthetic_within_{t:g}" for t in REL_THRESHOLDS]
    for cond, g in one.groupby("condition"):
        out["per_holdout"][cond] = {k: describe(g[k]) for k in keys}
    if has42:
        g = one[(one.seed == EARLIER_SEED)].set_index("condition")
        out["seed42"] = {c: {k: g.loc[c, k] for k in keys} for c in CONDITIONS}
    e = H[(H.model == "et_draft") & (H.condition == "earlier_design")].set_index("seed")
    if e["n_near_copy"].nunique() > 1:
        rho = stats.spearmanr(e["n_near_copy"], e["test_r2"])
        out["spearman_n_near_copy_vs_et_test_r2_earlier_design"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    # per test ward: does a near-copy in training make the prediction accurate?
    errs = {}
    w_e = W[W.condition == "earlier_design"].copy()
    w_e["near_copy"] = w_e["d_syn_rel"] < ds.near_copy_rel
    for model in MODELS:
        a = w_e[w_e.model == model].set_index(["seed", "ward_no"])
        b = W[(W.condition == "none") & (W.model == model)].set_index(["seed", "ward_no"])["abs_err"]
        a = a.join(b.rename("abs_err_none"))
        errs[model] = {
            "n_test_instances": int(len(a)), "n_with_near_copy": int(a["near_copy"].sum()),
            "median_abs_err_earlier_design_with_near_copy": float(a.loc[a.near_copy, "abs_err"].median()),
            "median_abs_err_earlier_design_without_near_copy": float(a.loc[~a.near_copy, "abs_err"].median()),
            "median_abs_err_no_augmentation_same_wards_with_near_copy": float(a.loc[a.near_copy, "abs_err_none"].median()),
            "median_abs_err_no_augmentation_same_wards_without_near_copy": float(a.loc[~a.near_copy, "abs_err_none"].median()),
        }
    out["test_ward_errors"] = errs
    return out


# --------------------------------------------------------------------------------------------------
# (b): repeated 10 x 5 CV (the folds of scripts/02_benchmark.py)
# --------------------------------------------------------------------------------------------------
def cv_task(X: pd.DataFrame, y: np.ndarray, model: str, cond: str, syn_all: A.Augmentation, split):
    from threadpoolctl import threadpool_limits
    r, f, tr, te = split
    with threadpool_limits(limits=1):
        est = cv_estimator(model, cond, syn_all).fit(X.iloc[tr], y[tr])
        pred = np.ravel(est.predict(X.iloc[te])).astype(float)
    return model, cond, r, f, te, pred, ridge_alpha(est)


def run_cv_conditions(X, y, syn_all, splits) -> dict:
    jobs = [(m, c) for m in MODELS for c in CV_CONDITIONS if not (c == "in_fold_grouped" and m != "ridge")]
    outs = Parallel(n_jobs=N_JOBS)(delayed(cv_task)(X, y, m, c, syn_all, s) for m, c in jobs for s in splits)
    ward = X.index.to_numpy()
    res: dict = {}
    for m, c, r, f, te, pred, alpha in outs:
        res.setdefault((m, c), []).append(pd.DataFrame({"ward_no": ward[te].astype(int), "repeat": int(r),
                                                        "fold": int(f), "y_true": y[te], "y_pred": pred,
                                                        "ridge_alpha": alpha}))
    return {k: pd.concat(v, ignore_index=True).sort_values(["repeat", "fold", "ward_no"]).reset_index(drop=True)
            for k, v in res.items()}


def check_against_benchmark(oof_none_ridge: pd.DataFrame) -> float:
    """The 'none' ridge run must reproduce scripts/02_benchmark.py exactly (same folds, same model)."""
    bench = V.read_result_csv(RESULTS / "oof_predictions.csv")
    b = bench[(bench.model == M.FINAL_MODEL) & (bench.scheme == "random")]
    m = oof_none_ridge.merge(b, on=["ward_no", "repeat", "fold"], suffixes=("", "_02"))
    if len(m) != len(oof_none_ridge) or len(m) != len(b):
        raise RuntimeError("the CV folds differ from results/oof_predictions.csv: re-run scripts/02_benchmark.py")
    diff = float(np.max(np.abs(m["y_pred"] - m["y_pred_02"])))
    if diff > 1e-8:
        raise RuntimeError(f"ridge without augmentation differs from scripts/02_benchmark.py by {diff:.2e}: "
                           "re-run scripts/02_benchmark.py")
    return diff


def summarise_cv(oofs: dict, n_repeats: int) -> tuple[dict, pd.DataFrame]:
    out: dict = {"cv": f"repeated {N_SPLITS}-fold x {n_repeats} (seed {SEED}), the folds of scripts/02_benchmark.py; "
                       "test wards are always real wards",
                 "conditions": {c: CONDITION_LABELS[c] for c in CV_CONDITIONS}, "pooled": {}, "tests": []}
    fold_rows = []
    for (model, cond), oof in sorted(oofs.items()):
        s = V.pooled_summary(oof)
        fs = V.fold_scores(oof)
        alpha = oof.groupby(["repeat", "fold"])["ridge_alpha"].first()
        out["pooled"].setdefault(model, {})[cond] = {
            "r2_mean": s["r2_mean"], "r2_sd": s["r2_sd"], "r2_ci95": s["r2_ci95"], "rmse": s["rmse"],
            "spearman": s["spearman"], "per_fold_r2_mean": float(fs["r2"].mean()),
            **({"ridge_alpha_median": float(alpha.median())} if model == "ridge" else {})}
        fold_rows.append(fs.assign(model=model, condition=cond,
                                   ridge_alpha=alpha.reindex(pd.MultiIndex.from_frame(fs[["repeat", "fold"]])).to_numpy()))
    for model in MODELS:
        for cond in CV_CONDITIONS:
            if cond == "none" or (model, cond) not in oofs:
                continue
            a, b = oofs[(model, cond)], oofs[(model, "none")]
            pc = V.paired_comparison(a, b)
            fa, fb = V.fold_scores(a), V.fold_scores(b)
            d_r2 = (fa["r2"].to_numpy() - fb["r2"].to_numpy())
            out["tests"].append({"model": model, "a": cond, "b": "none",
                                 "pooled_r2_diff": out["pooled"][model][cond]["r2_mean"] - out["pooled"][model]["none"]["r2_mean"],
                                 "mean_diff_fold_r2": float(d_r2.mean()), "mean_diff_fold_mse": pc["mean_diff_mse"],
                                 "t": pc["t"], "p": pc["p"], "n_folds": pc["n_folds"]})
    p = np.array([t["p"] for t in out["tests"]])
    for t, ph in zip(out["tests"], multipletests(p, method="holm")[1]):
        t["p_holm"] = float(ph)
        t["significant_5pct_holm"] = bool(ph < 0.05)
    folds = pd.concat(fold_rows, ignore_index=True)[["model", "condition", "repeat", "fold", "n_test", "mse", "r2",
                                                      "ridge_alpha"]]
    return out, folds


# --------------------------------------------------------------------------------------------------
# (c): optimism of reporting the best model on one split
# --------------------------------------------------------------------------------------------------
def selection_optimism() -> tuple[dict, pd.DataFrame]:
    """Best-of-k on each single fold of the 10 x 5 CV (results/oof_predictions.csv) vs the winner's own
    repeated-CV value; k = the 12 models of scripts/02_benchmark.py. Returns (summary, per-split table)."""
    oof = V.read_result_csv(RESULTS / "oof_predictions.csv")
    oof = oof[oof.scheme == "random"]
    bench = V.read_result_csv(RESULTS / "benchmark.csv")
    pooled = bench[bench.scheme == "random"].set_index("model")["r2_mean"]
    models = list(M.MODEL_NAMES)
    if set(oof["model"]) != set(models) or set(pooled.index) != set(models):
        raise RuntimeError("results/oof_predictions.csv or benchmark.csv lacks models: re-run scripts/02_benchmark.py")
    T = pd.concat({m: V.fold_scores(oof[oof.model == m]).set_index(["repeat", "fold"])["r2"] for m in models},
                  axis=1)
    best = T.max(axis=1)
    winner = T.idxmax(axis=1)
    per_fold_cv = T.mean(axis=0)
    opt_like = best.to_numpy() - per_fold_cv.loc[winner].to_numpy()
    opt_pooled = best.to_numpy() - pooled.loc[winner].to_numpy()
    gain_vs_ridge = best.to_numpy() - T[M.FINAL_MODEL].to_numpy()
    per_split = pd.DataFrame({"repeat": T.index.get_level_values(0), "fold": T.index.get_level_values(1),
                              "winner": winner.to_numpy(), "best_r2": best.to_numpy(), "optimism": opt_like})
    summary = {
        "k_models": len(models), "models": models, "n_splits": int(len(T)),
        "split": "each fold of the 10 x 5 CV is one single train/test split (~158 training / ~40 test wards)",
        "definition": ("optimism = best fold R^2 among the k models (the number one would report after choosing "
                       "the model on that split) minus the same winner's mean fold R^2 over all 50 folds "
                       "(like-for-like); also minus its pooled repeated-CV R^2 (the headline estimand)"),
        "best_single_split_r2": describe(best),
        "winner_counts": {k: int(v) for k, v in winner.value_counts().sort_index().items()},
        "optimism_vs_winner_mean_fold_r2": {**describe(opt_like), "frac_positive": float((opt_like > 0).mean())},
        "optimism_vs_winner_pooled_cv_r2": {**describe(opt_pooled), "frac_positive": float((opt_pooled > 0).mean())},
        "best_minus_final_model_same_split": describe(gain_vs_ridge),
        "mean_fold_r2_by_model": {m: float(per_fold_cv[m]) for m in models},
        "pooled_cv_r2_by_model": {m: float(pooled[m]) for m in models},
        "frac_splits_best_ge_0.5": float((best >= 0.5).mean()),
        "frac_splits_best_ge_reported_0.827": float((best >= REPORTED_ET_R2).mean()),
    }
    return summary, per_split


# --------------------------------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------------------------------
COLOURS = {"none": "#2a78d6", "earlier_design": "#eb6834", "in_fold": "#1baf7a", "in_fold_grouped": "#147a56"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SHORT = {"none": "No augmentation", "earlier_design": "Earlier design\n(augment, then split)",
         "in_fold": "Augment training\nwards only", "in_fold_grouped": "Training wards only,\ngrouped tuning"}
MODEL_SHORT = {"et_draft": "Extra trees (draft)", "ridge": "Ridge (project)"}


def make_figure(H: pd.DataFrame, cvsum: dict, sel: dict, per_split: pd.DataFrame, W: pd.DataFrame, ds: DiagSpace,
                path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "wardq", "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), dpi=150)
    rng = np.random.RandomState(SEED)

    # A: hold-out test R^2
    ax = axes[0, 0]
    pos, ticks, labels = 0, [], []
    for model in MODELS:
        for cond in ("none", "in_fold", "earlier_design"):
            v = H[(H.model == model) & (H.condition == cond)].sort_values("seed")
            vals = v["test_r2"].to_numpy()
            ax.boxplot([vals], positions=[pos], widths=0.55, vert=False, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="none", edgecolor=INK2, lw=0.8), medianprops=dict(color=INK, lw=1.4),
                       whiskerprops=dict(color=INK2, lw=0.8), capprops=dict(color=INK2, lw=0.8))
            ax.scatter(vals, pos + rng.uniform(-0.18, 0.18, len(vals)), s=9, color=COLOURS[cond], alpha=0.55,
                       lw=0, zorder=3)
            if EARLIER_SEED in set(v["seed"]):
                s42 = float(v.loc[v.seed == EARLIER_SEED, "test_r2"].iloc[0])
                ax.scatter([s42], [pos], marker="D", s=34, color=INK, edgecolor="white", lw=0.8, zorder=4)
            ticks.append(pos)
            labels.append(f"{MODEL_SHORT[model]}: {SHORT[cond].replace(chr(10), ' ')}")
            pos += 1
        pos += 0.6
    ax.axvline(REPORTED_ET_R2, color=INK2, ls="--", lw=1)
    ax.text(REPORTED_ET_R2 - 0.01, -0.75, "draft reported 0.827", color=INK2, fontsize=7.3, ha="right", va="center")
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.set_yticks(ticks, labels, fontsize=7.3)
    ax.set_ylim(pos - 0.6 + 0.1, -1.1)
    ax.set_xlim(min(-0.25, float(H["test_r2"].min()) - 0.05), 1.0)      # every hold-out is shown
    ax.set_xlabel(f"Test R² on the {TEST_SIZE} held-out wards ({H['seed'].nunique()} random hold-outs; "
                  "◆ = the draft's seed 42)")
    ax.set_title("A  Hold-out test R² under the draft's protocol", loc="left", fontsize=9.5, color=INK)

    # B: repeated CV pooled R^2
    ax = axes[0, 1]
    conds = list(CV_CONDITIONS)
    width = 0.8 / len(conds)
    for i, model in enumerate(MODELS):
        present = [c for c in conds if c in cvsum["pooled"].get(model, {})]
        for j, cond in enumerate(present):
            s = cvsum["pooled"][model][cond]
            x = i + (j - (len(present) - 1) / 2) * width
            ax.bar(x, s["r2_mean"], width=width * 0.9, color=COLOURS[cond], edgecolor="white", lw=1)
            ax.errorbar(x, s["r2_mean"], yerr=[[s["r2_mean"] - s["r2_ci95"][0]], [s["r2_ci95"][1] - s["r2_mean"]]],
                        color=INK, lw=0.9, capsize=2)
            ax.text(x, max(s["r2_ci95"][1], 0) + 0.02, f"{s['r2_mean']:.2f}", ha="center", fontsize=7.3, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(MODELS)), [MODEL_SHORT[m] for m in MODELS])
    ax.set_ylabel("Pooled out-of-fold R² (10 × 5 CV; bars: 95% CI)")
    ax.set_ylim(min(-0.1, min(s["r2_ci95"][0] for d in cvsum["pooled"].values() for s in d.values()) - 0.05), 1.45)
    ax.set_yticks(np.arange(np.ceil(ax.get_ylim()[0] / 0.25) * 0.25, 1.01, 0.25))
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[c]) for c in conds]
    legend_b = {"none": "No augmentation", "in_fold": "Augment training wards",
                "in_fold_grouped": "Augment training wards, grouped tuning", "earlier_design": "Earlier design"}
    ax.legend(handles, [legend_b[c] for c in conds], frameon=False, fontsize=7.3, loc="upper left")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("B  Repeated 10 × 5 cross-validation (benchmark folds)", loc="left", fontsize=9.5, color=INK)

    # C: best-of-k optimism
    ax = axes[1, 0]
    o = sel["optimism_vs_winner_mean_fold_r2"]
    best = sel["best_single_split_r2"]
    vals = per_split["optimism"].to_numpy()
    lo = min(-0.4, np.floor(vals.min() / 0.05) * 0.05)
    hi = max(0.4, np.ceil(vals.max() / 0.05) * 0.05)
    ax.hist(vals, bins=np.arange(lo, hi + 0.051, 0.05), color=COLOURS["none"], edgecolor="white", lw=1)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axvline(o["mean"], color=INK, lw=1.2, ls="--")
    ax.text(o["mean"], ax.get_ylim()[1] * 0.95, f"  mean optimism {o['mean']:+.3f}\n  positive in "
            f"{o['frac_positive']:.0%} of splits", fontsize=7.5, color=INK, va="top")
    ax.set_xlabel(f"Best R² of {sel['k_models']} models on one split − that model's repeated-CV R²")
    ax.set_ylabel(f"Splits (of {sel['n_splits']})")
    ax.set_title(f"C  Choosing the best model on one split (best: median {best['median']:.2f})", loc="left",
                 fontsize=9.5, color=INK)

    # D: nearest training row
    ax = axes[1, 1]
    w = W[W.model == MODELS[0]]
    bins = np.logspace(-3, 1, 41)
    for cond in ("earlier_design", "in_fold", "none"):
        d = np.clip(w.loc[w.condition == cond, "d_any_rel"].to_numpy(), 1e-3, None)
        ax.hist(d, bins=bins, histtype="step", lw=1.6, color=COLOURS[cond], label=SHORT[cond].replace("\n", " "))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.axvline(ds.near_copy_rel, color=INK2, lw=0.8, ls=":")
    ax.text(ds.near_copy_rel * 0.9, ax.get_ylim()[1] * 0.45, "closest pair of\nreal wards", fontsize=7.3,
            color=INK2, ha="right", va="center")
    ax.set_xscale("log")
    ax.set_xlabel("Distance from a test ward to its nearest training row\n(÷ median distance between neighbouring wards)")
    ax.set_ylabel(f"Test wards ({TEST_SIZE} × {H['seed'].nunique()} hold-outs)")
    ax.legend(frameon=False, fontsize=7.3, loc="upper left", title="Nearest training row:", title_fontsize=7.3)
    ax.set_title("D  Near-copies of the test wards in training", loc="left", fontsize=9.5, color=INK)

    for a in axes.ravel():
        a.set_facecolor("white")
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def comparison_with_paper(hs: dict, cvsum: dict, sel: dict) -> dict:
    rows = {}
    for model in MODELS:
        rows[model] = {}
        for cond in CONDITIONS:
            here = hs["test_r2"][model][cond]["median"]
            paper = PAPER_E3["holdout_median_test_r2"][model][cond]
            rows[model][f"holdout_median_{cond}"] = {"here": here, "paper_e3": paper, "difference": here - paper}
            cv_here = cvsum["pooled"][model][cond]["r2_mean"]
            cv_paper = PAPER_E3["cv_pooled_r2"][model][cond]
            rows[model][f"cv_pooled_{cond}"] = {"here": cv_here, "paper_e3": cv_paper, "difference": cv_here - cv_paper}
        if hs["seed42"].get(model):
            s = hs["seed42"][model]["earlier_design"]
            rows[model]["seed42_earlier_design"] = {
                "here": s["test_r2"], "paper_e3": PAPER_E3["seed42_test_r2"][model]["earlier_design"],
                "percentile_here": s["percentile_among_seeds"],
                "percentile_paper_e3": PAPER_E3["seed42_percentile_earlier_design"][model]}
    return {
        "paper_e3_reference": PAPER_E3,
        "numbers": rows,
        "best_of_k_optimism_mean": {"here": sel["optimism_vs_winner_mean_fold_r2"]["mean"],
                                    "paper_e3": PAPER_E3["best_of_11_optimism_mean"]},
        "what_is_the_same": ("198 wards, hold-out seeds 0-99 (seed 42 gives the same 33 test wards), the draft's "
                             "hold-out/validation protocol, the draft's augmentation (70 + 70 + 70 rows, seeds 1-3; "
                             "bit-identical to sir_pipeline.py, tests/test_augmentation.py) and extra-trees settings"),
        "what_differs": [
            "Features: here the project's 105 documented, target-free features (raw units; robust-scaled only to "
            "set the noise scale); E3 used the draft's dataset_model_ready.csv (124 columns kept because they "
            "correlated with the target on all 198 wards, robust-scaled on all wards).",
            "Target: here the official Databook WQS 2013 (ward 1 = 3.63); E3's leakage run used the draft's score "
            "column (ward 1 = 3.36).",
            "Ridge: here the project's ridge (standardised, alpha tuned by RidgeCV); E3 used the draft's "
            "Ridge(alpha=10). The ridge rows are therefore not comparable one to one: the draft's ridge "
            "overfits its 124 columns (E3 'none' median below 0), the tuned ridge does not, but its tuning is "
            "itself fooled by synthetic rows (see b_repeated_cv, ridge_alpha_median).",
            "Selection optimism: here the project's 12 models on the 50 folds of the 10 x 5 CV (~40 test wards); "
            "E3 used the draft's 11 regressors on 200 random 80/20 splits.",
            "In-fold hold-out condition: here the 165 working wards are split into training and validation "
            "wards first and synthetic rows are made from the training wards only, so in_fold and none fit on "
            "the same real wards; E3's 'clean' condition made them from all 165 working wards before the "
            "validation split, which let copies of the validation wards into training and inflated its gain "
            "over no augmentation.",
        ],
        "reproduction_check": ("Checked once outside this repository (the draft's matrix is not part of the release): "
                               "earlier_draft_augment(space='as_given') applied to the draft's dataset_model_ready.csv "
                               "and score column, with this script's hold-out protocol and extra trees, gives E3's "
                               "seed-42 test R^2 exactly (0.823387 with augmentation before the split, 0.369281 "
                               "without)."),
    }


def key_findings(hs: dict, cvsum: dict, sel: dict) -> list[str]:
    """Plain-language findings, every number filled in from the results above."""
    t, s42, nc = hs["test_r2"], hs["seed42"], hs["near_copies"]
    cv = cvsum["pooled"]
    tests = {(x["model"], x["a"]): x for x in cvsum["tests"]}
    e, r = t["et_draft"], t["ridge"]
    pin = hs["paired"]["et_draft"]["in_fold_minus_none"]
    vl = hs["validation_split_leak"]["et_draft"]["earlier_design"]
    err = nc["test_ward_errors"]["et_draft"]
    ph = nc["per_holdout"]["earlier_design"]
    return [
        f"Extra trees, draft protocol, {hs['n_seeds']} hold-outs: median test R^2 {e['earlier_design']['median']:.2f} "
        f"(IQR {e['earlier_design']['q25']:.2f}-{e['earlier_design']['q75']:.2f}) with synthetic rows made before the "
        f"split, {e['in_fold']['median']:.2f} with synthetic rows from the training wards only, "
        f"{e['none']['median']:.2f} without augmentation.",
        f"The draft's split (seed 42) gives {s42['et_draft']['earlier_design']['test_r2']:.3f} under its own design, "
        f"the {s42['et_draft']['earlier_design']['percentile_among_seeds']:.0f}th percentile of the 100 hold-outs; "
        f"{e['earlier_design']['frac_seeds_r2_ge_reported_0.827']:.0%} of hold-outs reach the reported 0.827.",
        f"Repeated 10 x 5 CV, extra trees: {cv['et_draft']['earlier_design']['r2_mean']:.2f} with the earlier design vs "
        f"{cv['et_draft']['none']['r2_mean']:.2f} without augmentation (Holm p = "
        f"{tests[('et_draft', 'earlier_design')]['p_holm']:.1g}); in-fold augmentation "
        f"{cv['et_draft']['in_fold']['r2_mean']:.2f} (difference {tests[('et_draft', 'in_fold')]['pooled_r2_diff']:+.3f}, "
        f"Holm p = {tests[('et_draft', 'in_fold')]['p_holm']:.2g}).",
        f"Ridge (project): without augmentation {cv['ridge']['none']['r2_mean']:.3f} (= the benchmark). In-fold "
        f"augmentation with its usual leave-one-out tuning {cv['ridge']['in_fold']['r2_mean']:.2f}: near-copies make "
        f"almost no regularisation look best (median alpha {cv['ridge']['in_fold']['ridge_alpha_median']:.0f} vs "
        f"{cv['ridge']['none']['ridge_alpha_median']:.0f}). With tuning grouped by parent ward "
        f"{cv['ridge']['in_fold_grouped']['r2_mean']:.3f} (Holm p = {tests[('ridge', 'in_fold_grouped')]['p_holm']:.2g}): "
        "no gain over no augmentation.",
        f"Extra trees, hold-outs, synthetic rows from the training wards only vs no augmentation on the same real "
        f"training wards: median difference {pin['median']:+.3f} R^2 (positive in {pin['frac_seeds_positive']:.0%} "
        f"of the hold-outs, Wilcoxon p = {pin['wilcoxon_p']:.2g}).",
        f"Ridge (project) under the draft's hold-out protocol: median {r['earlier_design']['median']:.2f} with the "
        f"earlier design vs {r['none']['median']:.2f} without augmentation; the tuned ridge memorises less than "
        "the trees, and the synthetic rows also mislead its tuning.",
        f"Near-copies (earlier design): in a typical hold-out {ph['n_near_copy']['median']:.0f} of the 33 test wards "
        "have a synthetic training row closer to them than any two real wards are to each other, and for "
        f"{ph['n_nearest_is_own_synthetic']['median']:.0f} the nearest training row is a copy of the ward itself "
        f"(median distance {ph['median_nn_rel_any']['median']:.2f} vs {ph['median_nn_rel_real']['median']:.2f} to the "
        "nearest real ward, in units of the typical distance between neighbouring wards).",
        f"Extra trees' median absolute error on test wards with a near-copy: {err['median_abs_err_earlier_design_with_near_copy']:.2f} "
        f"WQS points (the same wards without augmentation: {err['median_abs_err_no_augmentation_same_wards_with_near_copy']:.2f}); "
        f"on wards without one: {err['median_abs_err_earlier_design_without_near_copy']:.2f}.",
        f"The draft's validation split leaked too: a median {vl['median_n_val_related']:.0f} of its "
        f"{vl['median_n_val']:.0f} validation rows share a parent ward with a training row (extra trees R^2 "
        f"{vl['median_val_r2_related']:.2f} on those, {vl['median_val_r2_clean_real']:.2f} on the "
        f"{vl['median_n_val_clean_real']:.0f} unrelated real wards).",
        f"Choosing the best of the project's {sel['k_models']} models on one split: the best single-split R^2 has median "
        f"{sel['best_single_split_r2']['median']:.2f}, on average {sel['optimism_vs_winner_mean_fold_r2']['mean']:+.3f} "
        f"above the winner's own repeated-CV value (positive in "
        f"{sel['optimism_vs_winner_mean_fold_r2']['frac_positive']:.0%} of splits); the pre-declared ridge "
        f"wins only {sel['winner_counts'].get('ridge', 0)} of {sel['n_splits']} splits although no model is "
        "detectably better than it.",
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 6 hold-out seeds, 2 CV repeats; writes to results/cache/leakage_quick/")
    args = ap.parse_args()
    limit_threads()
    out_dir = ensure_dir(CACHE / "leakage_quick") if args.quick else ensure_dir(RESULTS)
    fig_dir = out_dir if args.quick else ensure_dir(FIGURES)
    for f in ("oof_predictions.csv", "benchmark.csv"):
        if not (RESULTS / f).exists():
            raise FileNotFoundError(f"{rel(RESULTS / f)} not found: run python scripts/02_benchmark.py first")

    wards = load_wards()
    X = build_features(wards)
    if not load_ward_features().equals(X):
        raise RuntimeError("data/processed/ward_features.csv is stale: run python scripts/01_build_dataset.py")
    y = wards[TARGET].to_numpy(float)
    n = len(y)
    log(f"{n} wards, {X.shape[1]} features")

    # The earlier design: 210 synthetic rows from ALL wards, made once, before any split.
    syn_all = A.earlier_draft_augment(X, y)
    # Diagnostic space = the draft's augmentation space (RobustScaler on all wards).
    ds = diag_space(X)
    log(f"{len(syn_all.y)} synthetic rows from {len(syn_all.parents())} parent wards; median nearest-ward "
        f"distance {ds.d_med:.3f}; near-copy threshold {ds.near_copy_rel:.3f} x median")

    seeds = sorted({0, 1, 2, 3, 4, EARLIER_SEED}) if args.quick else list(range(N_HOLDOUTS))
    if EARLIER_SEED not in seeds:
        raise RuntimeError("the hold-out seeds must include the draft's seed 42")
    H, W = run_holdouts(X, y, ds, syn_all, seeds)
    hs = summarise_holdouts(H, W, ds)
    log("hold-outs done: median test R2 " + "; ".join(
        f"{m} {c} {hs['test_r2'][m][c]['median']:.3f}" for m in MODELS for c in CONDITIONS))

    n_rep = 2 if args.quick else N_REPEATS
    splits = [s for s in V.repeated_kfold(n, N_SPLITS, N_REPEATS, SEED) if s[0] < n_rep]
    oofs = run_cv_conditions(X, y, syn_all, splits)
    bench_diff = check_against_benchmark(oofs[("ridge", "none")]) if not args.quick else None
    cvsum, folds = summarise_cv(oofs, n_rep)
    cvsum["ridge_none_max_abs_diff_vs_02_benchmark"] = bench_diff
    log("CV done: pooled R2 " + "; ".join(f"{m} {c} {v['r2_mean']:.3f}" for m, d in cvsum["pooled"].items()
                                          for c, v in d.items()))

    sel, per_split = selection_optimism()
    log(f"selection: best-of-{sel['k_models']} optimism mean {sel['optimism_vs_winner_mean_fold_r2']['mean']:+.3f}")

    result = {
        "purpose": ("Measure the leak of the earlier draft (synthetic rows made from all wards before the hold-out; "
                    "owner's issues 1, 6 and 7). The project itself does not augment."),
        "data": {"n_wards": n, "n_features": int(X.shape[1]), "target": TARGET,
                 "synthetic_rows_earlier_design": int(len(syn_all.y)),
                 "synthetic_rows_per_method": syn_all.info["method"].value_counts().sort_index().to_dict(),
                 "wards_that_parent_a_synthetic_row": len(syn_all.parents()),
                 "median_nearest_ward_distance_robust_units": ds.d_med},
        "a_holdouts": {k: v for k, v in hs.items() if k != "near_copies"},
        "b_repeated_cv": cvsum,
        "c_model_selection_on_one_split": sel,
        "d_near_copies": hs["near_copies"],
        "key_findings": key_findings(hs, cvsum, sel),
        "comparison_with_paper": comparison_with_paper(hs, cvsum, sel) if not args.quick else None,
        "quick_mode": bool(args.quick),
        "generated_by": "scripts/03_leakage_demo.py (wardq.augmentation; wardq.validation)",
        "fingerprint": fingerprint(FINGERPRINT_FILES),
    }
    write_json(result, out_dir / OUT_FILES["json"])
    H.to_csv(out_dir / OUT_FILES["holdouts"], index=False, lineterminator="\n")
    folds.to_csv(out_dir / OUT_FILES["cv"], index=False, lineterminator="\n")
    make_figure(H, cvsum, sel, per_split, W, ds, fig_dir / OUT_FILES["figure"])
    log(f"wrote {rel(out_dir / OUT_FILES['json'])}, {OUT_FILES['holdouts']}, {OUT_FILES['cv']}, "
        f"{rel(fig_dir / OUT_FILES['figure'])}")


if __name__ == "__main__":
    main()
