"""
04 -- Ablation and preprocessing comparison on identical folds (issues 8 and 21).

Every variant is evaluated on the SAME repeated 5-fold x 10 splits as the benchmark
(wardq.validation.repeated_kfold, seed 2026), and every data-dependent step (scaling, PCA,
correlation filters, hyper-parameter tuning) is fitted inside the training wards of each fold.
Differences between variants are therefore paired: same wards, same test sets, same target.

(a) Domains, with the final model specification (ridge = wardq.models.make_model('ridge')):
      drop one domain at a time, and each domain on its own (domains of the feature dictionary).
(b) Preprocessing, with ridge and with extra trees, on all features:
      standardised     StandardScaler + learner (reference; for ridge exactly make_model('ridge'))
      raw              no scaling: the ridge penalty then acts on the features' own units
      pca_tuned        StandardScaler + PCA + learner; number of components tuned by an inner
                       5-fold CV (grid PCA_GRID; 'all' components is in the grid, which for ridge
                       reproduces the reference, because ridge is invariant to rotations)
      pca_var98        StandardScaler + PCA keeping 98% of the training variance (the earlier
                       draft's rule)
      corr_filter      CorrelationFilter: one feature of every pair with |r| > 0.9 removed (the
                       one less correlated with the training WQS; the earlier draft's rule)
      univariate       TargetCorrelationFilter: keep features with |r with WQS| >= 0.05
      draft_selection  univariate, then corr_filter: the earlier draft's documented selection
    Extra trees use the fixed a-priori settings of wardq.models.FIXED_ET (300 trees, max_features
    0.33, min_samples_leaf 2), so that only the preprocessing differs between its variants.
(c) Paired comparison with the reference of the same learner: corrected resampled t-test
    (Nadeau & Bengio 2003) on the 50 per-fold contributions to the difference in pooled R^2
    (-K x fold SSE difference / total sum of squares; their mean is exactly Delta R^2), with a
    corrected 95% interval; Holm adjustment within each family (drop one domain; one domain only;
    preprocessing with ridge; preprocessing with extra trees).

The script uses its own fold loop (same steps as wardq.validation.run_cv: check_splits, a fresh
estimator per fold, fit on the training wards only) because it also records what each fitted fold
model kept (features after a filter, PCA components, ridge alpha). It checks that its reference
run reproduces wardq.validation.run_cv('ridge') exactly.

Outputs
  results/ablation.csv                   one row per variant: metrics, Delta R^2 vs its reference,
                                         corrected test, Holm-adjusted p
  results/ablation_folds.csv             per variant and fold: test SSE, inputs reaching the
                                         learner, ridge alpha, features removed, tuned values
  results/ablation_filter_selection.csv  per feature: share of training folds in which each
                                         in-fold filter removed it
  results/ablation.json                  settings, split fingerprint, checks, summary
  results/figures/ablation.png
  docs/ABLATION.md                       the results section between the GENERATED markers

Fold results are cached in results/cache/ablation/ (keyed by the variant, data, splits, code and
package versions); --recompute ignores the cache. Uncached: a few minutes on 3 cores.
Read the CSVs with wardq.validation.read_result_csv (keeps the learner name 'null' a string).

Run:  python scripts/04_ablation.py [--recompute]
"""
import sys, pathlib  # noqa: E401
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import ExtraTreesRegressor  # noqa: E402
from sklearn.feature_selection import SelectorMixin  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.model_selection import GridSearchCV, KFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from wardq import models as M  # noqa: E402
from wardq import transformers as T  # noqa: E402
from wardq import validation as V  # noqa: E402
from wardq.config import (CACHE, DATA_PROCESSED, FIGURES, N_JOBS, N_REPEATS, N_SPLITS, RESULTS, SEED,  # noqa: E402
                          TARGET, WARD_FEATURES, ensure_dir, limit_threads, rel, wardq_sources)
from wardq.config import fingerprint as code_fingerprint  # noqa: E402
from wardq.data import load_wards  # noqa: E402
from wardq.features import build_features, feature_domains, load_ward_features  # noqa: E402

# --------------------------------------------------------------------------------------------------
# Pre-declared settings
# --------------------------------------------------------------------------------------------------
CORR_THRESHOLD = 0.9           # the earlier draft's |r| threshold for "highly correlated" pairs
MIN_ABS_R = 0.05               # the earlier draft's univariate threshold
PCA_VARIANCE = 0.98            # the earlier draft's PCA rule (share of variance kept)
PCA_GRID = (1, 2, 5, 10, 20, 40, 60, 80, None)   # None = all components
ALPHA = 0.05                   # significance level after Holm adjustment

PREPROCESSING = {
    "standardised": "Standardised (reference)",
    "raw": "No scaling (raw units)",
    "pca_tuned": "PCA, number of components tuned in-fold",
    "pca_var98": "PCA keeping 98% of the variance (earlier draft's rule), in-fold",
    "corr_filter": "Correlation filter |r| > 0.9 (earlier draft's rule), in-fold",
    "univariate": "Univariate filter |r with WQS| ≥ 0.05 (earlier draft's rule), in-fold",
    "draft_selection": "Earlier draft's selection: univariate, then correlation filter, in-fold",
}
LEARNERS = {"ridge": "Ridge", "et": "Extra trees (fixed settings)", "null": "Mean of training wards"}
HOLM_FAMILIES = ("drop_domain", "only_domain", "preprocessing_ridge", "preprocessing_et")

REF_RIDGE = "ridge:all:standardised"
REF_ET = "et:all:standardised"

OUT_TABLE = RESULTS / "ablation.csv"
OUT_FOLDS = RESULTS / "ablation_folds.csv"
OUT_SELECTION = RESULTS / "ablation_filter_selection.csv"
OUT_JSON = RESULTS / "ablation.json"
OUT_FIGURE = FIGURES / "ablation.png"
DOC = ROOT / "docs" / "ABLATION.md"
DOC_BEGIN = "<!-- BEGIN GENERATED by scripts/04_ablation.py: do not edit by hand -->"
DOC_END = "<!-- END GENERATED -->"

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


# --------------------------------------------------------------------------------------------------
# Variants
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Variant:
    learner: str                 # 'ridge' | 'et' | 'null'
    features: str                # 'all' | 'drop_<domain slug>' | 'only_<domain slug>'
    preprocessing: str           # key of PREPROCESSING, or 'none' (null model)
    family: str                  # 'reference' | 'context' | 'drop_domain' | 'only_domain' | 'preprocessing'
    label: str
    columns: tuple
    domain: str = ""

    @property
    def variant_id(self) -> str:
        return f"{self.learner}:{self.features}:{self.preprocessing}"

    @property
    def reference_id(self) -> str:
        if self.family in ("drop_domain", "only_domain"):
            return REF_RIDGE
        if self.family == "preprocessing":
            return REF_RIDGE if self.learner == "ridge" else REF_ET
        return ""

    @property
    def holm_family(self) -> str:
        if self.family == "preprocessing":
            return f"preprocessing_{self.learner}"
        return self.family if self.family in HOLM_FAMILIES else ""


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def domain_order(domains: dict) -> list[str]:
    """Domains in the order of their first feature in the dictionary."""
    return list(dict.fromkeys(domains.values()))


def build_variants(columns: list[str], domains: dict) -> list[Variant]:
    allc = tuple(columns)
    p = len(allc)
    out = [Variant("ridge", "all", "standardised", "reference",
                   f"Ridge, all {p} features, standardised (final model specification)", allc),
           Variant("et", "all", "standardised", "reference",
                   f"Extra trees (fixed settings), all {p} features, standardised", allc),
           Variant("null", "all", "none", "context", "Mean of the training wards (no information)", allc)]
    for d in domain_order(domains):
        keep = tuple(c for c in allc if domains[c] != d)
        out.append(Variant("ridge", f"drop_{slug(d)}", "standardised", "drop_domain",
                           f"Without {d} ({p - len(keep)} features removed)", keep, d))
    for d in domain_order(domains):
        only = tuple(c for c in allc if domains[c] == d)
        out.append(Variant("ridge", f"only_{slug(d)}", "standardised", "only_domain",
                           f"{d} only ({len(only)} features)", only, d))
    for learner in ("ridge", "et"):
        for key, label in PREPROCESSING.items():
            if key != "standardised":
                out.append(Variant(learner, "all", key, "preprocessing", f"{LEARNERS[learner]}: {label}", allc))
    ids = [v.variant_id for v in out]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicated variant ids")
    return out


def _learner(learner: str, seed: int):
    if learner == "ridge":
        return RidgeCV(alphas=M.RIDGE_ALPHAS)
    if learner == "et":
        return ExtraTreesRegressor(**M.FIXED_ET, n_jobs=1, random_state=seed)
    raise ValueError(f"unknown learner '{learner}'")


def make_estimator(learner: str, preprocessing: str, seed: int = SEED):
    """Unfitted estimator of a variant. Every data-dependent step is inside it (fitted in-fold)."""
    if learner == "null":
        if preprocessing != "none":
            raise ValueError("the null model takes no preprocessing")
        return M.make_model("null")
    if learner == "ridge" and preprocessing == "standardised":
        return M.make_model("ridge", seed=seed)          # exactly the benchmarked final-model spec
    model = _learner(learner, seed)
    scale = ("scale", StandardScaler())
    if preprocessing == "standardised":
        steps = [scale]
    elif preprocessing == "raw":
        steps = []
    elif preprocessing == "pca_var98":
        steps = [scale, ("pca", PCA(n_components=PCA_VARIANCE, svd_solver="full"))]
    elif preprocessing == "pca_tuned":
        pipe = Pipeline([scale, ("pca", PCA(svd_solver="full")), ("model", model)])
        return GridSearchCV(pipe, {"pca__n_components": list(PCA_GRID)},
                            cv=KFold(n_splits=5, shuffle=True, random_state=seed),
                            scoring="neg_mean_squared_error", n_jobs=1, refit=True, error_score="raise")
    elif preprocessing == "corr_filter":
        steps = [("filter", T.CorrelationFilter(CORR_THRESHOLD, keep="target")), scale]
    elif preprocessing == "univariate":
        steps = [("univariate", T.TargetCorrelationFilter(MIN_ABS_R)), scale]
    elif preprocessing == "draft_selection":
        steps = [("univariate", T.TargetCorrelationFilter(MIN_ABS_R)),
                 ("filter", T.CorrelationFilter(CORR_THRESHOLD, keep="target")), scale]
    else:
        raise ValueError(f"unknown preprocessing '{preprocessing}'")
    return Pipeline(steps + [("model", model)])


# --------------------------------------------------------------------------------------------------
# Fold loop
# --------------------------------------------------------------------------------------------------
def _py(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v if v is None or isinstance(v, str) else str(v)


def fold_info(est, columns) -> dict:
    """What a fitted fold estimator used: inputs reaching the learner, ridge alpha, features removed
    by the in-fold filters (with the partner kept by the correlation filter), tuned values."""
    hp = {}
    if isinstance(est, GridSearchCV):
        hp = {k: _py(v) for k, v in est.best_params_.items()}
        hp["inner_cv_rmse"] = float(np.sqrt(-est.best_score_))
        est = est.best_estimator_
    steps = est.steps if isinstance(est, Pipeline) else [("model", est)]
    model = steps[-1][1]
    current = list(columns)
    removed, pairs = [], []
    for _, step in steps[:-1]:
        if isinstance(step, T.CorrelationFilter):
            pairs += [[current[k], current[d]] for k, d, _ in step.removed_]
        if isinstance(step, SelectorMixin):
            mask = step.get_support()
            removed += [c for c, m in zip(current, mask) if not m]
            current = [c for c, m in zip(current, mask) if m]
    return {"n_inputs": int(model.n_features_in_),
            "alpha": float(model.alpha_) if hasattr(model, "alpha_") else float("nan"),
            "removed": removed, "kept_instead": pairs, "hyperparams": hp}


def _fit_predict_fold(variant: Variant, Xv: pd.DataFrame, y: np.ndarray, split, seed: int):
    from threadpoolctl import threadpool_limits
    r, f, tr, te = split
    with threadpool_limits(limits=1):
        est = make_estimator(variant.learner, variant.preprocessing, seed)
        est.fit(Xv.iloc[tr], y[tr])
        pred = np.ravel(est.predict(Xv.iloc[te])).astype(float)
    return int(r), int(f), te, pred, fold_info(est, variant.columns)


def cross_validate_variant(variant: Variant, X: pd.DataFrame, y: np.ndarray, splits, n_jobs: int = N_JOBS,
                           seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    (oof, folds) of one variant over ``splits``. oof: ward_no, repeat, fold, y_true, y_pred (sorted
    by repeat, fold, ward_no). folds: repeat, fold, n_test, sse, n_inputs, alpha, removed (JSON),
    kept_instead (JSON list of [kept, removed]), hyperparams (JSON).
    """
    y = np.asarray(y, dtype=float)
    V.check_splits(splits, len(X))
    Xv = X[list(variant.columns)]
    outs = Parallel(n_jobs=n_jobs)(delayed(_fit_predict_fold)(variant, Xv, y, s, seed) for s in splits)
    ward = X.index.to_numpy()
    oof_parts, fold_rows = [], []
    for r, f, te, pred, info in outs:
        oof_parts.append(pd.DataFrame({"ward_no": ward[te].astype(int), "repeat": r, "fold": f,
                                       "y_true": y[te], "y_pred": pred}))
        fold_rows.append({"repeat": r, "fold": f, "n_test": int(len(te)),
                          "sse": float(np.sum((y[te] - pred) ** 2)), "n_inputs": info["n_inputs"],
                          "alpha": info["alpha"], "removed": json.dumps(info["removed"]),
                          "kept_instead": json.dumps(info["kept_instead"]),
                          "hyperparams": json.dumps(info["hyperparams"], sort_keys=True)})
    oof = (pd.concat(oof_parts, ignore_index=True).sort_values(["repeat", "fold", "ward_no"])
           .reset_index(drop=True))
    folds = pd.DataFrame(fold_rows).sort_values(["repeat", "fold"]).reset_index(drop=True)
    return oof, folds


# ---- cache -------------------------------------------------------------------------------------
_CODE = (inspect.getsource(make_estimator) + inspect.getsource(_learner) + inspect.getsource(fold_info)
         + inspect.getsource(_fit_predict_fold) + inspect.getsource(cross_validate_variant)).encode()
for _mod in (T, M, V):
    _CODE += pathlib.Path(_mod.__file__).read_bytes()
CODE_HASH = hashlib.sha256(_CODE).hexdigest()


def _cache_key(variant: Variant, X: pd.DataFrame, y: np.ndarray, splits, seed: int) -> str:
    h = hashlib.sha256()
    settings = {"variant": asdict(variant), "seed": seed, "versions": M.installed_versions(),
                "code": CODE_HASH, "pca_grid": [_py(v) for v in PCA_GRID], "alphas": M.RIDGE_ALPHAS.tolist(),
                "fixed_et": M.FIXED_ET, "corr": CORR_THRESHOLD, "min_abs_r": MIN_ABS_R, "pca_var": PCA_VARIANCE,
                "index": list(map(int, X.index))}
    h.update(json.dumps(settings, sort_keys=True).encode())
    h.update(np.ascontiguousarray(X[list(variant.columns)].to_numpy(dtype=float)).tobytes())
    h.update(np.ascontiguousarray(y, dtype=float).tobytes())
    for r, f, tr, te in splits:
        h.update(f"{r}:{f}".encode())
        h.update(np.asarray(tr, np.int64).tobytes())
        h.update(np.asarray(te, np.int64).tobytes())
    return h.hexdigest()


def run_variant(variant: Variant, X, y, splits, cache_dir: pathlib.Path | None):
    """cross_validate_variant, re-using a cached result if variant, data, splits, code and package
    versions are unchanged. Floats are stored with full precision (JSON round trip is exact)."""
    path = None
    if cache_dir is not None:
        path = cache_dir / f"{slug(variant.variant_id)}_{_cache_key(variant, X, y, splits, SEED)[:20]}.json"
        if path.exists():
            with open(path, encoding="utf-8") as fh:
                obj = json.load(fh)
            return pd.DataFrame(obj["oof"]), pd.DataFrame(obj["folds"])
    oof, folds = cross_validate_variant(variant, X, y, splits)
    if path is not None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"oof": oof.to_dict(orient="list"), "folds": folds.to_dict(orient="list")}, fh)
    return oof, folds


# --------------------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------------------
def folds_fingerprint(oof: pd.DataFrame) -> str:
    """SHA-256 of the sorted (repeat, fold, ward_no) triples: equal iff two runs used the same folds."""
    a = oof[["repeat", "fold", "ward_no"]].sort_values(["repeat", "fold", "ward_no"]).to_numpy(np.int64)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def splits_fingerprint(splits, ward_no: np.ndarray) -> str:
    """The same fingerprint computed from the splits themselves."""
    rows = [(r, f, int(ward_no[i])) for r, f, _, te in splits for i in te]
    return folds_fingerprint(pd.DataFrame(rows, columns=["repeat", "fold", "ward_no"]))


def check_same_folds(runs: dict, splits, ward_no: np.ndarray) -> str:
    expected = splits_fingerprint(splits, ward_no)
    bad = [vid for vid, (oof, _) in runs.items() if folds_fingerprint(oof) != expected]
    if bad:
        raise RuntimeError(f"variants not evaluated on the common folds: {bad}")
    return expected


def check_reference_matches_run_cv(oof_ref: pd.DataFrame, X, y, splits, cache_dir) -> float:
    """The reference ridge run must reproduce wardq.validation.run_cv('ridge') (the benchmark's code
    path) on the same splits. Returns the largest absolute difference (0 expected)."""
    other = V.run_cv(M.FINAL_MODEL, X, y, splits, cache_dir=cache_dir)
    a = oof_ref.sort_values(["repeat", "fold", "ward_no"]).reset_index(drop=True)
    b = other.sort_values(["repeat", "fold", "ward_no"]).reset_index(drop=True)
    if not a[["repeat", "fold", "ward_no"]].equals(b[["repeat", "fold", "ward_no"]]):
        raise RuntimeError("reference run and run_cv('ridge') differ in their folds")
    diff = float(np.max(np.abs(a["y_pred"].to_numpy() - b["y_pred"].to_numpy())))
    if diff > 1e-12:
        raise RuntimeError(f"reference run differs from run_cv('ridge') by up to {diff:g}")
    return diff


def check_filters_learner_independent(runs: dict) -> list[str]:
    """In-fold filters see the same training rows whatever the learner, so ridge and extra trees
    must keep the same inputs in every fold."""
    checked = []
    for key in ("corr_filter", "univariate", "draft_selection", "pca_var98"):
        a, b = runs[f"ridge:all:{key}"][1], runs[f"et:all:{key}"][1]
        cols = ["n_inputs"] if key == "pca_var98" else ["n_inputs", "removed", "kept_instead"]
        if not a[cols].equals(b[cols]):
            raise RuntimeError(f"in-fold '{key}' selected different inputs for ridge and extra trees")
        checked.append(key)
    return checked


# --------------------------------------------------------------------------------------------------
# Summaries and paired tests
# --------------------------------------------------------------------------------------------------
def per_repeat_r2(oof: pd.DataFrame) -> np.ndarray:
    _, y, P = V.oof_matrix(oof)
    return np.array([V.metrics(y, p)["r2"] for p in P])


def paired_delta(oof_v: pd.DataFrame, oof_ref: pd.DataFrame, folds_v: pd.DataFrame, folds_ref: pd.DataFrame,
                 y_all: np.ndarray) -> dict:
    """Delta R^2 (variant - reference) and the corrected resampled t-test on identical folds."""
    for (r, f), g in oof_v.groupby(["repeat", "fold"]):
        h = oof_ref[(oof_ref["repeat"] == r) & (oof_ref["fold"] == f)]
        if set(g["ward_no"]) != set(h["ward_no"]):
            raise RuntimeError("paired_delta: the two runs do not use identical folds")
    m = folds_v.merge(folds_ref, on=["repeat", "fold"], suffixes=("_v", "_r"), validate="one_to_one")
    if len(m) != len(folds_v) or len(m) != len(folds_ref):
        raise RuntimeError("paired_delta: different numbers of folds")
    k = m.groupby("repeat").size()
    if (k != k.iloc[0]).any():
        raise RuntimeError("paired_delta: repeats with different numbers of folds")
    K = int(k.iloc[0])
    sst = float(np.sum((y_all - y_all.mean()) ** 2))
    d = -K * (m["sse_v"] - m["sse_r"]).to_numpy() / sst          # mean(d) = Delta pooled R^2
    rep = per_repeat_r2(oof_v) - per_repeat_r2(oof_ref)
    if abs(d.mean() - rep.mean()) > 1e-10:
        raise RuntimeError("paired_delta: per-fold contributions do not add up to Delta R^2")
    n = len(y_all)
    n_test = float(m["n_test_v"].mean())
    n_train = n - n_test
    t, p = V.corrected_resampled_ttest(d, n_train=n_train, n_test=n_test)
    J = len(d)
    se = float(np.sqrt((1.0 / J + n_test / n_train) * d.var(ddof=1)))
    half = float(stats.t.ppf(0.975, J - 1) * se)
    return {"delta_r2": float(rep.mean()), "delta_r2_sd_repeats": float(rep.std(ddof=1)),
            "delta_r2_ci95_lo": float(d.mean() - half), "delta_r2_ci95_hi": float(d.mean() + half),
            "share_repeats_better": float(np.mean(rep > 0)), "t": t, "p": p, "n_folds": J}


def summarise(variants: list[Variant], runs: dict, y: np.ndarray, fingerprint: str) -> pd.DataFrame:
    rows = []
    for v in variants:
        oof, folds = runs[v.variant_id]
        s = V.pooled_summary(oof)
        alphas = folds["alpha"].dropna().to_numpy(float)
        edge = (np.isclose(alphas, M.RIDGE_ALPHAS.min()) | np.isclose(alphas, M.RIDGE_ALPHAS.max()))
        row = {"variant_id": v.variant_id, "family": v.family, "learner": v.learner, "features": v.features,
               "preprocessing": v.preprocessing, "domain": v.domain, "label": v.label,
               "n_features_given": len(v.columns),
               "n_inputs_median": float(folds["n_inputs"].median()), "n_inputs_min": int(folds["n_inputs"].min()),
               "n_inputs_max": int(folds["n_inputs"].max()),
               "alpha_median": float(np.median(alphas)) if len(alphas) else np.nan,
               "alpha_share_at_grid_end": float(edge.mean()) if len(alphas) else np.nan,
               "r2_mean": s["r2_mean"], "r2_sd": s["r2_sd"], "r2_ci95_lo": s["r2_ci95"][0],
               "r2_ci95_hi": s["r2_ci95"][1], "rmse": s["rmse"], "rmse_sd": s["rmse_sd"], "mae": s["mae"],
               "spearman": s["spearman"], "bottom20_precision": s["bottom20_precision"],
               "compared_with": v.reference_id, "holm_family": v.holm_family, "n_folds": int(len(folds))}
        if v.reference_id:
            ref_oof, ref_folds = runs[v.reference_id]
            row.update(paired_delta(oof, ref_oof, folds, ref_folds, y))
        row["folds_sha256"] = folds_fingerprint(oof)
        if row["folds_sha256"] != fingerprint:
            raise RuntimeError(f"{v.variant_id}: folds differ from the common splits")
        rows.append(row)
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    for fam in HOLM_FAMILIES:
        idx = df.index[df["holm_family"] == fam]
        if len(idx) == 0:
            raise RuntimeError(f"no tests in family {fam}")
        df.loc[idx, "p_holm"] = multipletests(df.loc[idx, "p"].to_numpy(float), method="holm")[1]
    df["significant_5pct_holm"] = np.where(df["p_holm"].notna(), df["p_holm"] < ALPHA, False)
    cols = ["variant_id", "family", "learner", "features", "preprocessing", "domain", "label",
            "n_features_given", "n_inputs_median", "n_inputs_min", "n_inputs_max", "alpha_median",
            "alpha_share_at_grid_end", "r2_mean", "r2_sd", "r2_ci95_lo", "r2_ci95_hi", "rmse", "rmse_sd", "mae",
            "spearman", "bottom20_precision", "compared_with", "delta_r2", "delta_r2_sd_repeats",
            "delta_r2_ci95_lo", "delta_r2_ci95_hi", "share_repeats_better", "t", "p", "holm_family", "p_holm",
            "significant_5pct_holm", "n_folds", "folds_sha256"]
    return df[cols]


def filter_selection_table(runs: dict, columns: list[str], domains: dict) -> pd.DataFrame:
    """Per feature: share of the training folds in which each in-fold filter removed it, and the
    feature most often kept instead of it by the correlation filter."""
    out = pd.DataFrame({"feature": columns, "domain": [domains[c] for c in columns]})
    for key in ("corr_filter", "univariate", "draft_selection"):
        folds = runs[f"ridge:all:{key}"][1]
        counts = Counter(c for s in folds["removed"] for c in json.loads(s))
        out[f"share_removed_{key}"] = [counts.get(c, 0) / len(folds) for c in columns]
    folds = runs["ridge:all:corr_filter"][1]
    partners: dict = {}
    for s in folds["kept_instead"]:
        for kept, removed in json.loads(s):
            partners.setdefault(removed, Counter())[kept] += 1
    best = {c: sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0] for c, cnt in partners.items()}
    out["corr_filter_kept_instead"] = [best[c][0] if c in best else "" for c in columns]
    out["corr_filter_kept_instead_folds"] = [best[c][1] if c in best else 0 for c in columns]
    return out


def pca_component_counts(folds: pd.DataFrame) -> dict:
    vals = [json.loads(h)["pca__n_components"] for h in folds["hyperparams"]]
    cnt = Counter("all" if v is None else str(v) for v in vals)
    order = ["all" if v is None else str(v) for v in PCA_GRID]
    return {k: cnt[k] for k in order if cnt[k]}


# --------------------------------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------------------------------
def rounded(obj, nd: int = 6):
    """Round floats for the JSON output (full precision stays in the CSVs)."""
    if isinstance(obj, dict):
        return {k: rounded(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        if not np.isfinite(obj):
            raise ValueError("non-finite number in JSON output")
        return round(float(obj), nd)
    if isinstance(obj, (np.integer, np.bool_)):
        return obj.item()
    return obj


def write_csv(df: pd.DataFrame, path: pathlib.Path) -> None:
    df.to_csv(path, index=False, lineterminator="\n")


def summary_json(table: pd.DataFrame, runs: dict, fingerprint: str, checks: dict) -> dict:
    by = table.set_index("variant_id")
    fams = {}
    for fam in HOLM_FAMILIES:
        t = table[table["holm_family"] == fam]
        fams[fam] = {"n_tests": int(len(t)), "n_significant_holm": int(t["significant_5pct_holm"].sum()),
                     "significant": t.loc[t["significant_5pct_holm"], "variant_id"].tolist(),
                     "compared_with": sorted(set(t["compared_with"]))}
    return {
        "design": {
            "splits": f"repeated {N_SPLITS}-fold x {N_REPEATS} (wardq.validation.repeated_kfold, seed {SEED}), "
                      "identical for every variant",
            "folds_sha256": fingerprint,
            "in_fold": "scaling, PCA, filters and all tuning are fitted on the training wards of each fold only",
            "test": "Nadeau-Bengio corrected resampled t-test on the per-fold contributions to Delta R^2; "
                    f"Holm adjustment within each family; alpha {ALPHA}",
            "families": list(HOLM_FAMILIES),
            "et_settings": dict(M.FIXED_ET),
            "pca_grid": ["all" if v is None else v for v in PCA_GRID],
            "corr_threshold": CORR_THRESHOLD, "min_abs_r": MIN_ABS_R, "pca_variance": PCA_VARIANCE,
        },
        "reference": {vid: {"r2_mean": by.loc[vid, "r2_mean"],
                            "r2_ci95": [by.loc[vid, "r2_ci95_lo"], by.loc[vid, "r2_ci95_hi"]]}
                      for vid in (REF_RIDGE, REF_ET, "null:all:none")},
        "families": fams,
        "pca_tuned_components": {lr: pca_component_counts(runs[f"{lr}:all:pca_tuned"][1]) for lr in ("ridge", "et")},
        "inputs_after_filters": {key: {"median": by.loc[f"ridge:all:{key}", "n_inputs_median"],
                                       "min": by.loc[f"ridge:all:{key}", "n_inputs_min"],
                                       "max": by.loc[f"ridge:all:{key}", "n_inputs_max"]}
                                 for key in ("corr_filter", "univariate", "draft_selection", "pca_var98")},
        "checks": checks,
        "generated_by": "scripts/04_ablation.py",
        "fingerprint": code_fingerprint(FINGERPRINT_FILES),
    }


FINGERPRINT_FILES = (wardq_sources("data", "features", "models", "validation", "transformers")
                     + [ROOT / "scripts" / "04_ablation.py", WARD_FEATURES, DATA_PROCESSED / "wards.csv",
                        ROOT / "data" / "reference" / "feature_dictionary.csv"])


# ---- figure ------------------------------------------------------------------------------------
COLOURS = {"ridge": "#2a78d6", "et": "#eb6834"}
MARKERS = {"ridge": "o", "et": "s"}
INK, INK2, GRID, ZERO = "#0b0b0b", "#52514e", "#e6e5e1", "#8a8985"


def _dot(ax, x, y, lo, hi, learner, significant):
    c = COLOURS[learner]
    ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
    ax.plot([x], [y], marker=MARKERS[learner], ms=8, mew=2, mec=c, mfc=c if significant else "white", zorder=3)


def _style(ax, title, xlabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(ZERO)
    ax.tick_params(colors=INK2, labelsize=9, length=0)


def make_figure(table: pd.DataFrame, path: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ref = table.set_index("variant_id")
    drop = table[table["family"] == "drop_domain"].reset_index(drop=True)
    only = table[table["family"] == "only_domain"].reset_index(drop=True)
    pre_keys = [k for k in PREPROCESSING if k != "standardised"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 12.5), gridspec_kw={"height_ratios": [len(drop), len(only), 7]},
                             facecolor="white")
    # (a) drop one domain
    ax = axes[0]
    for i, r in drop.iterrows():
        _dot(ax, r.delta_r2, -i, r.delta_r2_ci95_lo, r.delta_r2_ci95_hi, "ridge", r.significant_5pct_holm)
    ax.axvline(0, color=ZERO, lw=1, zorder=1)
    ax.set_yticks(-np.arange(len(drop)))
    n_all = int(ref.loc[REF_RIDGE, "n_features_given"])
    ax.set_yticklabels([f"{r.domain} (−{n_all - int(r.n_features_given)})" for r in drop.itertuples()],
                       color=INK)
    _style(ax, "a  Drop one domain (ridge; number of features removed)",
           "Change in R² vs all features (95% corrected interval)")
    # (b) one domain only
    ax = axes[1]
    for i, r in only.iterrows():
        _dot(ax, r.r2_mean, -i, r.r2_ci95_lo, r.r2_ci95_hi, "ridge", r.significant_5pct_holm)
    r_all = ref.loc[REF_RIDGE, "r2_mean"]
    ax.axvline(0, color=ZERO, lw=1, zorder=1)
    ax.axvline(r_all, color=COLOURS["ridge"], lw=1, ls="--", zorder=1)
    ax.text(r_all, 0.62, f" all features: {r_all:.3f}", color=INK2, fontsize=8.5, va="bottom", ha="left")
    ax.set_yticks(-np.arange(len(only)))
    ax.set_yticklabels([f"{r.domain} ({r.n_features_given})" for r in only.itertuples()], color=INK)
    ax.set_ylim(-len(only) + 0.4, 1.0)
    _style(ax, "b  One domain on its own (ridge; number of features)",
           "Cross-validated R² (95% ward-bootstrap interval)")
    # (c) preprocessing
    ax = axes[2]
    for i, key in enumerate(pre_keys):
        for learner, off in (("ridge", 0.17), ("et", -0.17)):
            r = ref.loc[f"{learner}:all:{key}"]
            _dot(ax, r.delta_r2, -i + off, r.delta_r2_ci95_lo, r.delta_r2_ci95_hi, learner,
                 bool(r.significant_5pct_holm))
    ax.axvline(0, color=ZERO, lw=1, zorder=1)
    ax.set_yticks(-np.arange(len(pre_keys)))
    short = {"raw": "No scaling (raw units)", "pca_tuned": "PCA, components tuned in-fold",
             "pca_var98": "PCA, 98% of variance (draft rule)", "corr_filter": "Correlation filter |r| > 0.9",
             "univariate": "Univariate filter |r| ≥ 0.05", "draft_selection": "Draft selection (both filters)"}
    ax.set_yticklabels([short[k] for k in pre_keys], color=INK)
    _style(ax, "c  Preprocessing, fitted inside each training fold",
           "Change in R² vs standardised features, same learner (95% corrected interval)")
    handles = [Line2D([], [], color=COLOURS["ridge"], marker="o", ms=8, mew=2, mfc=COLOURS["ridge"], lw=2,
                      label="Ridge"),
               Line2D([], [], color=COLOURS["et"], marker="s", ms=8, mew=2, mfc=COLOURS["et"], lw=2,
                      label="Extra trees (fixed settings)"),
               Line2D([], [], color=INK2, marker="o", ms=8, mew=2, mfc=INK2, lw=0,
                      label="Filled: differs from reference (Holm p < 0.05)"),
               Line2D([], [], color=INK2, marker="o", ms=8, mew=2, mfc="white", lw=0,
                      label="Hollow: no detectable difference")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"Ablation on identical repeated {N_SPLITS}-fold × {N_REPEATS} splits "
                 f"({int(table['n_folds'].max())} folds, 198 wards)", x=0.02, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=160, facecolor="white", metadata={"Software": None})
    plt.close(fig)


# ---- docs ----------------------------------------------------------------------------------------
def fmt_num(v: float, nd: int = 3, signed: bool = False) -> str:
    """Fixed decimals, typographic minus; a value that rounds to zero is printed without a sign."""
    if round(float(v), nd) == 0:
        return f"{0:.{nd}f}"
    s = f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"
    return s.replace("-", "−")


def md_cell(text: str) -> str:
    """Escape the pipe character for a Markdown table cell."""
    return str(text).replace("|", "\\|")


def fmt_alpha(a: float) -> str:
    return f"{a:,.0f}" if a >= 10 else f"{a:.3g}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def fmt_delta(r) -> str:
    return (f"{fmt_num(r.delta_r2, signed=True)} [{fmt_num(r.delta_r2_ci95_lo, signed=True)}, "
            f"{fmt_num(r.delta_r2_ci95_hi, signed=True)}]")


def render_results_markdown(table: pd.DataFrame, selection: pd.DataFrame) -> str:
    """Results section of docs/ABLATION.md, rendered from results/ablation.csv and
    results/ablation_filter_selection.csv exactly as read back from disk."""
    by = table.set_index("variant_id")
    ridge, et, null = by.loc[REF_RIDGE], by.loc[REF_ET], by.loc["null:all:none"]
    L = []
    L.append(f"All numbers below come from `results/ablation.csv` (one row per variant) and "
             f"`results/ablation_filter_selection.csv`. Every variant was evaluated on the same "
             f"{int(ridge.n_folds)} folds (fingerprint `{ridge.folds_sha256[:12]}`). "
             "ΔR² is the variant's pooled out-of-fold R² minus the reference's, with a "
             "corrected 95% interval (not adjusted for multiple comparisons); *p (Holm)* is the "
             "corrected resampled t-test, Holm-adjusted within its table. **Bold** marks a difference "
             "that is significant at 5% after adjustment. ‘Repeats better’ counts the CV repeats in "
             "which the variant had the higher R²; the repeats re-use the same 198 wards, so it is a "
             "stability indicator, not independent evidence.")
    L.append("")
    L.append("**References** (repeated 5-fold × 10, all features)")
    L.append("")
    L.append("| Model | R² (95% CI) | RMSE | Spearman | Bottom-20% precision |")
    L.append("|---|---|---|---|---|")
    for r, name in ((ridge, "Ridge, standardised (final model specification)"),
                    (et, "Extra trees (fixed settings), standardised"), (null, "Mean of training wards (null)")):
        L.append(f"| {name} | {fmt_num(r.r2_mean)} ({fmt_num(r.r2_ci95_lo)} to {fmt_num(r.r2_ci95_hi)}) | "
                 f"{fmt_num(r.rmse)} | {fmt_num(r.spearman)} | {fmt_num(r.bottom20_precision, 2)} |")
    L.append("")

    def sig(r, text):
        return f"**{text}**" if r.significant_5pct_holm else text

    L.append("**Table A. Drop one domain** (ridge; reference: all features)")
    L.append("")
    L.append("| Domain removed | Features removed | R² | ΔR² [95% CI] | Repeats better | p (Holm) |")
    L.append("|---|---|---|---|---|---|")
    for r in table[table["family"] == "drop_domain"].itertuples():
        removed = int(ridge.n_features_given - r.n_features_given)
        L.append(f"| {r.domain} | {removed} | {fmt_num(r.r2_mean)} | {sig(r, fmt_delta(r))} | "
                 f"{int(round(r.share_repeats_better * N_REPEATS))}/{N_REPEATS} | {fmt_p(r.p_holm)} |")
    L.append("")
    L.append("**Table B. One domain on its own** (ridge; reference: all features)")
    L.append("")
    L.append("| Domain | Features | R² (95% CI) | ΔR² [95% CI] | p (Holm) |")
    L.append("|---|---|---|---|---|")
    for r in table[table["family"] == "only_domain"].itertuples():
        L.append(f"| {r.domain} | {r.n_features_given} | {fmt_num(r.r2_mean)} ({fmt_num(r.r2_ci95_lo)} to "
                 f"{fmt_num(r.r2_ci95_hi)}) | {sig(r, fmt_delta(r))} | {fmt_p(r.p_holm)} |")
    L.append("")
    L.append("**Table C. Preprocessing, fitted inside each training fold** (reference: standardised "
             "features with the same learner)")
    L.append("")
    L.append("| Preprocessing | Inputs to the learner (median, range) | Ridge R² | Ridge ΔR² [95% CI] | "
             "p (Holm) | Extra trees R² | Extra trees ΔR² [95% CI] | p (Holm) |")
    L.append("|---|---|---|---|---|---|---|---|")
    L.append(f"| {md_cell(PREPROCESSING['standardised'])} | {int(ridge.n_features_given)} | "
             f"{fmt_num(ridge.r2_mean)} | "
             f"– | – | {fmt_num(et.r2_mean)} | – | – |")
    for key in PREPROCESSING:
        if key == "standardised":
            continue
        a, b = by.loc[f"ridge:all:{key}"], by.loc[f"et:all:{key}"]
        if key == "pca_tuned":
            inputs = (f"ridge {fmt_num(a.n_inputs_median, 0)} ({a.n_inputs_min}–{a.n_inputs_max}); "
                      f"trees {fmt_num(b.n_inputs_median, 0)} ({b.n_inputs_min}–{b.n_inputs_max}) components")
        elif a.n_inputs_min == a.n_inputs_max:
            inputs = f"{a.n_inputs_min}" + (" components" if key.startswith("pca") else "")
        else:
            inputs = (f"{fmt_num(a.n_inputs_median, 0)} ({a.n_inputs_min}–{a.n_inputs_max})"
                      + (" components" if key.startswith("pca") else ""))
        L.append(f"| {md_cell(PREPROCESSING[key])} | {inputs} | {fmt_num(a.r2_mean)} | {sig(a, fmt_delta(a))} | "
                 f"{fmt_p(a.p_holm)} | {fmt_num(b.r2_mean)} | {sig(b, fmt_delta(b))} | {fmt_p(b.p_holm)} |")
    L.append("")
    raw = by.loc["ridge:all:raw"]
    L.append(f"Ridge on raw units chose its penalty at an end of the alpha grid "
             f"({fmt_alpha(M.RIDGE_ALPHAS.min())} to {fmt_alpha(M.RIDGE_ALPHAS.max())}) in "
             f"{fmt_num(100 * raw.alpha_share_at_grid_end, 0)}% of the folds (median alpha "
             f"{fmt_alpha(raw.alpha_median)}); the standardised reference did so in "
             f"{fmt_num(100 * ridge.alpha_share_at_grid_end, 0)}% (median alpha {fmt_alpha(ridge.alpha_median)}).")
    L.append("")
    L.append("**Significant after Holm adjustment (5%)**")
    L.append("")
    names = {"drop_domain": "Drop one domain", "only_domain": "One domain only",
             "preprocessing_ridge": "Preprocessing, ridge", "preprocessing_et": "Preprocessing, extra trees"}
    for fam in HOLM_FAMILIES:
        t = table[(table["holm_family"] == fam) & table["significant_5pct_holm"]]
        what = [r.domain if fam.endswith("domain") else PREPROCESSING[r.preprocessing] for r in t.itertuples()]
        items = ", ".join(f"{w} ({fmt_num(r.delta_r2, signed=True)})" for w, r in zip(what, t.itertuples())) or "none"
        L.append(f"- {names[fam]} ({int((table['holm_family'] == fam).sum())} tests): {items}.")
    L.append("")
    L.append("**Features removed by the in-fold correlation filter in at least half of the "
             f"{int(ridge.n_folds)} training folds** (with the feature most often kept instead; every "
             "feature is listed in `results/ablation_filter_selection.csv`)")
    L.append("")
    L.append("| Feature | Domain | Removed in | Kept instead |")
    L.append("|---|---|---|---|")
    top = (selection[selection["share_removed_corr_filter"] >= 0.5]
           .sort_values(["share_removed_corr_filter", "feature"], ascending=[False, True]))
    for r in top.itertuples():
        L.append(f"| `{r.feature}` | {r.domain} | {fmt_num(100 * r.share_removed_corr_filter, 0)}% | "
                 f"`{r.corr_filter_kept_instead}` ({plural(int(r.corr_filter_kept_instead_folds), 'fold')}) |")
    return "\n".join(L) + "\n"


def update_doc(markdown: str, path: pathlib.Path = DOC) -> None:
    """Replace the text between the GENERATED markers of docs/ABLATION.md."""
    if not path.exists():
        raise FileNotFoundError(f"{rel(path)} not found: it is part of the repository (restore it)")
    text = path.read_text(encoding="utf-8")
    if text.count(DOC_BEGIN) != 1 or text.count(DOC_END) != 1 or text.index(DOC_BEGIN) > text.index(DOC_END):
        raise ValueError(f"{rel(path)} must contain the markers {DOC_BEGIN!r} and {DOC_END!r} once each")
    head, rest = text.split(DOC_BEGIN)
    _, tail = rest.split(DOC_END)
    new = head + DOC_BEGIN + "\n" + markdown + DOC_END + tail
    if new != text:
        path.write_text(new, encoding="utf-8", newline="\n")


def generated_block(path: pathlib.Path = DOC) -> str:
    """The current text between the GENERATED markers (for the consistency test)."""
    text = path.read_text(encoding="utf-8")
    return text.split(DOC_BEGIN)[1].split(DOC_END)[0][1:]


# --------------------------------------------------------------------------------------------------
def load_inputs():
    wards = load_wards()
    X = build_features(wards)
    if not load_ward_features().equals(X):
        raise RuntimeError("data/processed/ward_features.csv is stale: run python scripts/01_build_dataset.py")
    return wards, X, wards[TARGET].to_numpy(float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--recompute", action="store_true", help="ignore cached fold results")
    args = ap.parse_args()
    limit_threads()
    ensure_dir(RESULTS)
    ensure_dir(FIGURES)
    cache = None if args.recompute else ensure_dir(CACHE / "ablation")
    wards, X, y = load_inputs()
    domains = feature_domains()
    splits = V.repeated_kfold(len(y), N_SPLITS, N_REPEATS, SEED)
    variants = build_variants(list(X.columns), domains)
    log(f"{len(y)} wards, {X.shape[1]} features, {len(splits)} folds, {len(variants)} variants")

    runs = {}
    for v in variants:
        t = time.time()
        runs[v.variant_id] = run_variant(v, X, y, splits, cache)
        log(f"{v.variant_id:42s} {time.time() - t:6.1f} s")

    fingerprint = check_same_folds(runs, splits, X.index.to_numpy())
    diff = check_reference_matches_run_cv(runs[REF_RIDGE][0], X, y, splits,
                                          None if args.recompute else ensure_dir(CACHE / "cv"))
    same_filters = check_filters_learner_independent(runs)
    checks = {"all_variants_on_identical_folds": True,
              "reference_equals_run_cv_ridge_max_abs_diff": diff,
              "filters_identical_for_ridge_and_extra_trees": same_filters}

    table = summarise(variants, runs, y, fingerprint)
    selection = filter_selection_table(runs, list(X.columns), domains)
    folds = pd.concat([runs[v.variant_id][1].assign(variant_id=v.variant_id) for v in variants], ignore_index=True)
    folds = folds[["variant_id", "repeat", "fold", "n_test", "sse", "n_inputs", "alpha", "removed",
                   "kept_instead", "hyperparams"]]

    write_csv(table, OUT_TABLE)
    write_csv(folds, OUT_FOLDS)
    write_csv(selection, OUT_SELECTION)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(rounded(summary_json(table, runs, fingerprint, checks)), fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    # figure and docs are rendered from the CSVs as read back from disk
    table_disk = V.read_result_csv(OUT_TABLE)
    selection_disk = V.read_result_csv(OUT_SELECTION)
    make_figure(table_disk, OUT_FIGURE)
    update_doc(render_results_markdown(table_disk, selection_disk))
    log(f"wrote {rel(OUT_TABLE)}, {rel(OUT_FOLDS)}, {rel(OUT_SELECTION)}, {rel(OUT_JSON)}, {rel(OUT_FIGURE)}, "
        f"{rel(DOC)}")
    show = table[["variant_id", "n_inputs_median", "r2_mean", "delta_r2", "delta_r2_ci95_lo", "delta_r2_ci95_hi",
                  "p_holm"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
