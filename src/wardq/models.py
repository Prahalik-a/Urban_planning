"""
Model zoo and the final-model loader.

Every estimator returned by ``make_model`` is self-contained: scaling and hyper-parameter tuning
(RidgeCV / LassoCV / ElasticNetCV built-in CV, or GridSearchCV with an inner 5-fold CV) happen
INSIDE ``fit``, on the rows it is given. Any outer cross-validation of these estimators is therefore
nested, and nothing about the outer test wards can reach the fit. No estimator augments, resamples
or duplicates rows.

Models
  null        mean of the training wards (no information)
  growth_ols  OLS on one column: log population growth 2001-2011
  core_outer  training-fold mean WQS of core vs outer zones (zone membership is metadata passed
              by the CV loop, not a model feature)
  ridge       standardise + RidgeCV (60 alphas, 1e-2..1e5, efficient leave-one-out)   <- FINAL_MODEL
  lasso       standardise + LassoCV (60 alphas, inner 5-fold)
  enet        standardise + ElasticNetCV (l1_ratio 0.01..1, 40 alphas, inner 5-fold)
  pls         standardise + PLS regression, n_components tuned by inner 5-fold GridSearchCV
  rf, et      random forest / extra trees (300 trees), max_features and min_samples_leaf tuned
  gbr         scikit-learn gradient boosting (300 trees, subsample 0.8), learning rate and depth tuned
  stack       StackingRegressor(ridge, extra trees, pls) with internal 5-fold CV producing
              out-of-fold meta-features, non-negative linear meta-learner
  avg         mean of ridge and extra trees

The tree ensembles inside 'stack' and 'avg' use fixed, a-priori settings (300 trees,
max_features 0.33, min_samples_leaf 2, as in the paper) to keep the nested CV affordable.

FINAL_MODEL = 'ridge' was chosen before this benchmark, for its exact linear explanations, on the
basis of the paper's earlier benchmark of the same 198 wards, where it was not the most accurate
learner but no learner was detectably more accurate. It is not re-chosen on these results.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor,
                              StackingRegressor, VotingRegressor)
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FINAL_MODEL_PATH, MODEL_CARD_PATH, SEED, WARD_FEATURES, rel

FINAL_MODEL = "ridge"
MODEL_NAMES = ("null", "growth_ols", "core_outer", "ridge", "lasso", "enet", "pls", "rf", "et", "gbr",
               "stack", "avg")
MODEL_LABELS = {
    "null": "Mean of training wards (null)",
    "growth_ols": "OLS on population growth only",
    "core_outer": "Core/outer zone mean",
    "ridge": "Ridge regression",
    "lasso": "Lasso",
    "enet": "Elastic net",
    "pls": "Partial least squares",
    "rf": "Random forest",
    "et": "Extra trees",
    "gbr": "Gradient boosting",
    "stack": "Stacked ensemble (ridge, extra trees, PLS)",
    "avg": "Average of ridge and extra trees",
}
BASELINES = ("null", "growth_ols", "core_outer")
# Metadata columns (not features) that a model needs; appended by model_input() from the ward table.
META_INPUTS = {"core_outer": ("outer_zone",)}

RIDGE_ALPHAS = np.logspace(-2, 5, 60)
N_TREES = 300
GRIDS = {
    "pls": {"model__n_components": [1, 2, 3, 4, 6, 8]},
    # Grid ends chosen in some folds are reported in results/hyperparameters_summary.json.
    # max_features is a share of the features: with 105 features 0.01 means one feature per split
    # (scikit-learn uses max(1, int(share x features))), the smallest possible value, and 0.02 two.
    "rf": {"max_features": [0.01, 0.02, 0.05, 0.1, 0.2, 0.33], "min_samples_leaf": [1, 3, 6, 10, 15]},
    "et": {"max_features": [0.01, 0.02, 0.05, 0.1, 0.2, 0.33], "min_samples_leaf": [1, 3, 6, 10, 15]},
    "gbr": {"learning_rate": [0.005, 0.01, 0.03], "max_depth": [1, 2, 3]},
}
# Elastic-net mixing parameter: from almost ridge (0.01) to the lasso (1.0, its natural upper limit).
ENET_L1_RATIOS = [0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
# Grid ends that are the smallest possible value: an optimum there is not a too-narrow grid.
# (max_features: a share whose number of features, max(1, int(share x p)), is 1; see natural_lower_limit.)
NATURAL_LOWER_LIMITS = {"n_components": 1, "max_depth": 1, "min_samples_leaf": 1}
NATURAL_UPPER_LIMITS = {"l1_ratio": 1.0}
FIXED_ET = {"n_estimators": N_TREES, "max_features": 0.33, "min_samples_leaf": 2}
VERSION_PACKAGES = ("numpy", "pandas", "scikit-learn", "joblib", "scipy")


class FinalModelError(RuntimeError):
    """The saved final model is missing, stale or was produced with other package versions."""


# --------------------------------------------------------------------------------------------------
# Simple baselines (sklearn-compatible, so they work with clone(), Pipelines and the CV loop)
# --------------------------------------------------------------------------------------------------
class ColumnOLS(RegressorMixin, BaseEstimator):
    """Ordinary least squares on a single named column of X."""

    def __init__(self, column: str = "log_pop_growth"):
        self.column = column

    def fit(self, X: pd.DataFrame, y):
        _require_column(X, self.column, type(self).__name__)
        self.model_ = LinearRegression().fit(X[[self.column]].to_numpy(dtype=float), np.asarray(y, float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        _require_column(X, self.column, type(self).__name__)
        return self.model_.predict(X[[self.column]].to_numpy(dtype=float))


class GroupMeanRegressor(RegressorMixin, BaseEstimator):
    """Predicts the training mean of y within the group given by one column (e.g. outer_zone)."""

    def __init__(self, column: str = "outer_zone"):
        self.column = column

    def fit(self, X: pd.DataFrame, y):
        _require_column(X, self.column, type(self).__name__)
        s = pd.Series(np.asarray(y, float), index=X.index)
        self.means_ = {k: float(v) for k, v in s.groupby(X[self.column].to_numpy()).mean().items()}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        _require_column(X, self.column, type(self).__name__)
        groups = X[self.column].to_numpy()
        unseen = sorted(set(groups) - set(self.means_))
        if unseen:
            raise ValueError(f"GroupMeanRegressor: groups {unseen} of '{self.column}' were not in the "
                             "training data")
        return np.array([self.means_[g] for g in groups], dtype=float)


def _require_column(X, column: str, who: str) -> None:
    if not isinstance(X, pd.DataFrame) or column not in X.columns:
        raise ValueError(f"{who} needs a DataFrame with column '{column}'")


# --------------------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------------------
def _inner_cv(seed: int) -> KFold:
    return KFold(n_splits=5, shuffle=True, random_state=seed)


def _scaled(estimator) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


def _grid(estimator, grid: dict, seed: int, n_jobs: int) -> GridSearchCV:
    return GridSearchCV(estimator, grid, cv=_inner_cv(seed), scoring="neg_mean_squared_error",
                        n_jobs=n_jobs, refit=True, error_score="raise")


def _fixed_et(seed: int) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(**FIXED_ET, n_jobs=1, random_state=seed)


def make_model(name: str, n_jobs: int = 1, seed: int = SEED):
    """
    Unfitted estimator ``name`` (see MODEL_NAMES). ``n_jobs`` is passed to inner GridSearchCV only
    (keep 1 when the outer CV loop is parallel). All randomness is seeded with ``seed``.
    """
    if name == "null":
        return DummyRegressor(strategy="mean")
    if name == "growth_ols":
        return ColumnOLS("log_pop_growth")
    if name == "core_outer":
        return GroupMeanRegressor("outer_zone")
    if name == "ridge":
        return _scaled(RidgeCV(alphas=RIDGE_ALPHAS))
    if name == "lasso":
        return _scaled(LassoCV(alphas=60, cv=_inner_cv(seed), max_iter=100_000, random_state=seed))
    if name == "enet":
        return _scaled(ElasticNetCV(l1_ratio=ENET_L1_RATIOS, alphas=40, cv=_inner_cv(seed),
                                    max_iter=100_000, random_state=seed))
    if name == "pls":
        return _grid(_scaled(PLSRegression(n_components=2)), GRIDS["pls"], seed, n_jobs)
    if name == "rf":
        return _grid(RandomForestRegressor(n_estimators=N_TREES, n_jobs=1, random_state=seed),
                     GRIDS["rf"], seed, n_jobs)
    if name == "et":
        return _grid(ExtraTreesRegressor(n_estimators=N_TREES, n_jobs=1, random_state=seed),
                     GRIDS["et"], seed, n_jobs)
    if name == "gbr":
        return _grid(GradientBoostingRegressor(n_estimators=N_TREES, subsample=0.8, random_state=seed),
                     GRIDS["gbr"], seed, n_jobs)
    if name == "stack":
        base = [("ridge", make_model("ridge", n_jobs, seed)), ("et", _fixed_et(seed)),
                ("pls", make_model("pls", n_jobs, seed))]
        return StackingRegressor(base, final_estimator=LinearRegression(positive=True),
                                 cv=_inner_cv(seed), n_jobs=1)
    if name == "avg":
        return VotingRegressor([("ridge", make_model("ridge", n_jobs, seed)), ("et", _fixed_et(seed))])
    raise ValueError(f"Unknown model '{name}'; choose one of {MODEL_NAMES}")


def model_input(name: str | None, X: pd.DataFrame, meta: pd.DataFrame | None) -> pd.DataFrame:
    """X plus the metadata columns model ``name`` needs (META_INPUTS); X itself for every other model.
    ``meta`` must be row-aligned with X (same ward order)."""
    cols = META_INPUTS.get(name or "", ())
    if not cols:
        return X
    if meta is None:
        raise ValueError(f"Model '{name}' needs metadata columns {list(cols)}: pass meta=<ward table>")
    if len(meta) != len(X):
        raise ValueError("meta must have one row per row of X")
    if "ward_no" in meta.columns and not np.array_equal(meta["ward_no"].to_numpy(), X.index.to_numpy()):
        raise ValueError("meta and X are not in the same ward order")
    out = X.copy()
    for c in cols:
        out[c] = meta[c].to_numpy()
    return out


# --------------------------------------------------------------------------------------------------
# Selected hyper-parameters (for the record; nothing is chosen here)
# --------------------------------------------------------------------------------------------------
def _py(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v if v is None or isinstance(v, str) else str(v)


def is_natural_lower_limit(param: str, value: float, n_features: int) -> bool:
    """True if ``value`` is the smallest value ``param`` can take (an optimum there is not a sign of
    a too-narrow grid). max_features is a share: its smallest value is one feature per split."""
    if param == "max_features":
        return max(1, int(value * n_features)) == 1
    return NATURAL_LOWER_LIMITS.get(param) == value


def is_natural_upper_limit(param: str, value: float) -> bool:
    """True if ``value`` is the largest value ``param`` can take (e.g. l1_ratio 1 = the lasso)."""
    return NATURAL_UPPER_LIMITS.get(param) == value


def _alpha_path_position(alpha: float, path) -> str:
    """'lower_end', 'upper_end' or 'inside': where LassoCV / ElasticNetCV chose alpha on its path."""
    path = np.asarray(path, float)
    if np.isclose(alpha, path.min(), rtol=1e-12, atol=0):
        return "lower_end"
    if np.isclose(alpha, path.max(), rtol=1e-12, atol=0):
        return "upper_end"
    return "inside"


def selected_hyperparameters(name: str | None, model) -> dict:
    """Hyper-parameters chosen by the inner tuning of a fitted estimator (or the fitted constants of
    the baselines). Returns {} for estimators without tuning."""
    if isinstance(model, GridSearchCV):
        out = {k.replace("model__", ""): _py(v) for k, v in model.best_params_.items()}
        out["inner_cv_rmse"] = float(np.sqrt(-model.best_score_))
        return out
    if name == "null":
        return {"constant": float(np.ravel(model.constant_)[0])}
    if name == "growth_ols":
        return {"slope": float(model.model_.coef_[0]), "intercept": float(model.model_.intercept_)}
    if name == "core_outer":
        return {f"mean_outer_{int(k)}": v for k, v in sorted(model.means_.items())}
    if name == "ridge":
        return {"alpha": float(model.named_steps["model"].alpha_)}
    if name == "lasso":
        m = model.named_steps["model"]
        return {"alpha": float(m.alpha_), "alpha_path_position": _alpha_path_position(m.alpha_, m.alphas_),
                "n_nonzero": int(np.sum(m.coef_ != 0))}
    if name == "enet":
        m = model.named_steps["model"]
        path = np.asarray(m.alphas_)[list(np.ravel(m.l1_ratio)).index(m.l1_ratio_)]
        return {"alpha": float(m.alpha_), "alpha_path_position": _alpha_path_position(m.alpha_, path),
                "l1_ratio": float(m.l1_ratio_), "n_nonzero": int(np.sum(m.coef_ != 0))}
    if name == "stack":
        out = {f"weight_{n}": float(w) for (n, _), w in zip(model.estimators, model.final_estimator_.coef_)}
        out["meta_intercept"] = float(model.final_estimator_.intercept_)
        out["ridge_alpha"] = float(model.named_estimators_["ridge"].named_steps["model"].alpha_)
        out["pls_n_components"] = int(model.named_estimators_["pls"].best_params_["model__n_components"])
        return out
    if name == "avg":
        return {"ridge_alpha": float(model.named_estimators_["ridge"].named_steps["model"].alpha_)}
    return {}


# --------------------------------------------------------------------------------------------------
# Final model: versions, loading, what-if change
# --------------------------------------------------------------------------------------------------
def installed_versions() -> dict[str, str]:
    """Python and package versions of the running interpreter (as recorded in the model card)."""
    from importlib.metadata import version
    out = {"python": platform.python_version()}
    for pkg in VERSION_PACKAGES:
        out[pkg] = version(pkg)
    return out


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _retrain_hint() -> str:
    return "Re-create it with:  python scripts/05_train_final_model.py"


def check_model_card(card: dict) -> None:
    """Raise FinalModelError if the card's versions or data hash do not match this installation."""
    saved = card.get("versions", {})
    now = installed_versions()
    problems = []
    py_saved = ".".join(str(saved.get("python", "")).split(".")[:2])
    py_now = ".".join(now["python"].split(".")[:2])
    if py_saved != py_now:
        problems.append(f"python {saved.get('python')} (saved) vs {now['python']} (installed)")
    for pkg in VERSION_PACKAGES:
        if saved.get(pkg) != now[pkg]:
            problems.append(f"{pkg} {saved.get(pkg)} (saved) vs {now[pkg]} (installed)")
    if problems:
        raise FinalModelError("The saved final model was built with different package versions: "
                              + "; ".join(problems) + ". Install the pinned versions "
                              "(pip install -r requirements.txt) or retrain. " + _retrain_hint())
    expected = card.get("data_sha256", {}).get("data/processed/ward_features.csv")
    if WARD_FEATURES.exists() and expected != sha256_file(WARD_FEATURES):
        raise FinalModelError(f"{rel(WARD_FEATURES)} has changed since the final model was trained. "
                              + _retrain_hint())


def load_final_model(path: Path = FINAL_MODEL_PATH, card_path: Path = MODEL_CARD_PATH) -> dict:
    """
    Load models/final_model.joblib after checking models/model_card.json against the installed
    packages, the processed data and the SHA-256 of the model file itself. Returns the dict written
    by scripts/05_train_final_model.py: pipeline, features, alpha, cvplus, bootstrap_coefs,
    bootstrap_columns, bootstrap_level, train_ranges, medians. Raises FinalModelError (with the
    command to fix it) instead of loading an incompatible, corrupted or replaced pickle.
    """
    import joblib
    from .features import feature_names
    if not Path(path).exists() or not Path(card_path).exists():
        raise FinalModelError(f"Final model not found ({rel(Path(path))} / {rel(Path(card_path))}). "
                              + _retrain_hint())
    try:
        with open(card_path, encoding="utf-8") as fh:
            card = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise FinalModelError(f"{rel(Path(card_path))} cannot be read ({exc}). " + _retrain_hint()) from exc
    check_model_card(card)
    # The checksum detects a truncated, corrupted or replaced file before it is unpickled.
    expected = card.get("model_sha256")
    if expected is None:
        raise FinalModelError(f"{rel(Path(card_path))} records no checksum of the model file. " + _retrain_hint())
    if sha256_file(Path(path)) != expected:
        raise FinalModelError(f"{rel(Path(path))} does not match the checksum in {rel(Path(card_path))} "
                              "(corrupted, truncated or replaced). " + _retrain_hint())
    try:
        obj = joblib.load(path)
    except (EOFError, ValueError, TypeError, AttributeError, ImportError, pickle.UnpicklingError) as exc:
        raise FinalModelError(f"{rel(Path(path))} cannot be read ({type(exc).__name__}: {exc}). "
                              + _retrain_hint()) from exc
    required = ("pipeline", "features", "alpha", "cvplus", "bootstrap_coefs", "bootstrap_level", "train_ranges",
                "medians")
    missing = [k for k in required if not isinstance(obj, dict) or k not in obj]
    if missing:
        raise FinalModelError(f"{rel(Path(path))} lacks {missing}. " + _retrain_hint())
    if list(obj["features"]) != feature_names():
        raise FinalModelError("The final model's features differ from the feature dictionary. " + _retrain_hint())
    return obj


def predict_change(final: dict, X_orig: pd.DataFrame, X_mod: pd.DataFrame, level: float = 0.90) -> pd.DataFrame:
    """
    What-if change of the final model's prediction: predict(X_mod) - predict(X_orig), exactly 0 for
    unchanged rows, with a ward-bootstrap range (``level``) from the refits at the fixed alpha.
    An association under the model, not a causal effect.
    """
    feats = list(final["features"])
    A, B = X_orig[feats], X_mod[feats]
    pipe = final["pipeline"]
    change = pipe.predict(B) - pipe.predict(A)
    scale = pipe.named_steps["scale"].scale_
    dz = (B.to_numpy(float) - A.to_numpy(float)) / scale             # (rows, p) in standardised units
    boot = np.asarray(final["bootstrap_coefs"], float)[:, 1:]        # drop the intercept column
    draws = dz @ boot.T                                              # (rows, B)
    q = (1 - level) / 2
    lo, hi = np.quantile(draws, [q, 1 - q], axis=1)
    unchanged = ~np.any(dz != 0, axis=1)
    change = np.where(unchanged, 0.0, change)
    return pd.DataFrame({"change": change, "change_lo": np.where(unchanged, 0.0, lo),
                         "change_hi": np.where(unchanged, 0.0, hi)}, index=X_orig.index)
