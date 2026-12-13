"""
Synthetic-row augmentation of the earlier draft -- re-implemented ONLY to measure the leak it caused.

Nothing in the main pipeline (scripts 01, 02 and 04-06, the dashboard and the prediction tool)
imports this module: the project does not augment. ``scripts/03_leakage_demo.py`` is the only user.

The earlier draft (dashboard/sir_pipeline.py, STEP 2) added 210 synthetic rows to the 198 wards:

  gaussian  70 rows: a randomly drawn ward + N(0, 0.08) noise on every (robust-scaled) feature;
            score = parent score + N(0, 0.008), clipped to [0.95 min, 1.05 max]   (seed 1)
  mixup     70 rows: lam * ward A + (1 - lam) * ward B, lam ~ Beta(0.4, 0.4), same blend of the
            two scores                                                             (seed 2)
  jitter    70 rows: a randomly drawn ward with every feature multiplied by U(0.97, 1.03);
            score = parent score, UNCHANGED                                        (seed 3)

It did so on the robust-scaled matrix of ALL 198 wards (dataset_model_ready.csv) and only then set
the 33 test wards aside, so near-copies of the test wards (with their scores) were in training.

Functions
  earlier_draft_augment(X, y, seed)   the earlier draft's augmentation of whatever rows it is given
                                      (the earlier design gives it all wards, before any split)
  in_fold_augment(X_train, y_train)   the same generators applied to the training wards of one
                                      fold only -- the only acceptable way to augment
Both return an ``Augmentation``: the synthetic rows in the units of X, their scores and, for every
row, its method and parent ward(s), so that any synthetic row can be traced to the wards it copies.

Estimators (for the cross-validation of the demonstration)
  InFoldAugmentedRegressor   augments the rows passed to fit() only, then fits a clone of a model
  FixedSyntheticRegressor    adds a fixed set of synthetic rows (made before splitting) to every
                             fit -- the earlier design inside a CV loop (deliberately leaky)

Synthetic rows can lie outside the valid range of a feature (e.g. negative percentages); they are
never validated or shown as wards.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.preprocessing import RobustScaler

# Settings of the earlier draft (sir_pipeline.py, STEP 2), kept verbatim.
N_PER_METHOD = 70                   # 70 x 3 methods = 210 synthetic rows
GAUSSIAN_NOISE_STD = 0.08           # feature noise (robust-scaled units); score noise = 0.1 x this
MIXUP_ALPHA = 0.4                   # Beta(alpha, alpha) blending weight
JITTER = 0.03                       # multiplicative feature jitter U(1 - j, 1 + j); score unchanged
EARLIER_DRAFT_SEED = 1              # the draft seeded the three generators with 1, 2 and 3
METHODS = ("gaussian", "mixup", "jitter")
SPACES = ("robust", "as_given")
INFO_COLUMNS = ["synthetic_id", "method", "parent", "parent_a", "parent_b", "weight_a"]


class Augmentation(NamedTuple):
    """Synthetic rows with their provenance.

    X     synthetic feature rows (columns and units of the input X); index ``synthetic_id`` with
          negative values -1, -2, ... so that they can never be mistaken for ward numbers
    y     synthetic scores
    info  one row per synthetic row: synthetic_id, method, parent (dominant parent ward),
          parent_a, parent_b (the two blended wards for mixup; both = parent otherwise) and
          weight_a (weight of parent_a: lam for mixup, 1 otherwise)
    """
    X: pd.DataFrame
    y: np.ndarray
    info: pd.DataFrame

    def parents(self) -> set:
        """Every ward that contributed to at least one synthetic row."""
        return set(self.info["parent_a"].tolist()) | set(self.info["parent_b"].tolist())


# --------------------------------------------------------------------------------------------------
# Generators (random streams consumed exactly as in sir_pipeline.py)
# --------------------------------------------------------------------------------------------------
def _gaussian(Z: np.ndarray, y: np.ndarray, n: int, noise_std: float, seed: int):
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(Z), n, replace=True)
    Zs = Z[idx] + rng.normal(0, noise_std, (n, Z.shape[1]))
    ys = y[idx] + rng.normal(0, noise_std * 0.1, n)
    ys = np.clip(ys, y.min() * 0.95, y.max() * 1.05)
    return Zs, ys, idx, idx, np.ones(n)


def _mixup(Z: np.ndarray, y: np.ndarray, n: int, alpha: float, seed: int):
    rng = np.random.RandomState(seed)
    i1 = rng.choice(len(Z), n, replace=True)
    i2 = rng.choice(len(Z), n, replace=True)
    lam = rng.beta(alpha, alpha, n)
    Zs = lam[:, None] * Z[i1] + (1 - lam[:, None]) * Z[i2]
    ys = lam * y[i1] + (1 - lam) * y[i2]
    return Zs, ys, i1, i2, lam


def _jitter(Z: np.ndarray, y: np.ndarray, n: int, jitter: float, seed: int):
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(Z), n, replace=True)
    Zs = Z[idx] * (1 + rng.uniform(-jitter, jitter, (n, Z.shape[1])))
    ys = y[idx].copy()
    return Zs, ys, idx, idx, np.ones(n)


def _as_frame(X) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    A = np.asarray(X, dtype=float)
    if A.ndim != 2:
        raise ValueError("X must be two-dimensional")
    return pd.DataFrame(A)


def _synthesise(X, y, seed: int, n_per_method: int, space: str) -> Augmentation:
    """The three generators on the rows of X. Parents are the index values of X (ward numbers for
    the project's feature matrix; positions for an array)."""
    if space not in SPACES:
        raise ValueError(f"space must be one of {SPACES}, not {space!r}")
    Xf = _as_frame(X)
    yv = np.asarray(y, dtype=float)
    if len(Xf) != len(yv):
        raise ValueError("X and y must have the same number of rows")
    if len(Xf) < 2:
        raise ValueError("augmentation needs at least two rows")
    if n_per_method < 1:
        raise ValueError("n_per_method must be >= 1")
    A = Xf.to_numpy(dtype=float)
    if not (np.isfinite(A).all() and np.isfinite(yv).all()):
        raise ValueError("X and y must be finite")
    if not Xf.index.is_unique:
        raise ValueError("the index of X (parent ids) must be unique")
    scaler = RobustScaler().fit(A) if space == "robust" else None
    Z = scaler.transform(A) if scaler is not None else A

    parts = [_gaussian(Z, yv, n_per_method, GAUSSIAN_NOISE_STD, seed),
             _mixup(Z, yv, n_per_method, MIXUP_ALPHA, seed + 1),
             _jitter(Z, yv, n_per_method, JITTER, seed + 2)]
    Zs = np.vstack([p[0] for p in parts])
    ys = np.concatenate([p[1] for p in parts])
    ia = np.concatenate([p[2] for p in parts])
    ib = np.concatenate([p[3] for p in parts])
    wa = np.concatenate([p[4] for p in parts])
    Xs = scaler.inverse_transform(Zs) if scaler is not None else Zs

    ids = Xf.index.to_numpy()
    n_syn = len(ys)
    sid = -np.arange(1, n_syn + 1)
    dominant = np.where(wa >= 0.5, ia, ib)
    info = pd.DataFrame({
        "synthetic_id": sid,
        "method": np.repeat(METHODS, n_per_method),
        "parent": ids[dominant],
        "parent_a": ids[ia],
        "parent_b": ids[ib],
        "weight_a": wa,
    })[INFO_COLUMNS]
    Xout = pd.DataFrame(Xs, columns=Xf.columns, index=pd.Index(sid, name="synthetic_id"))
    return Augmentation(Xout, ys, info)


# --------------------------------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------------------------------
def earlier_draft_augment(X, y, seed: int = EARLIER_DRAFT_SEED, n_per_method: int = N_PER_METHOD,
                          space: str = "robust") -> Augmentation:
    """
    The earlier draft's augmentation (70 Gaussian-noise + 70 mixup + 70 jitter rows) of the rows
    of X. The earlier design called it on ALL wards before setting the test wards aside -- that
    is the leak this re-implementation exists to measure. Never use it in a model.

    space='robust' (default): as in the draft, the noise is added to RobustScaler-scaled features
    (the scaler is fitted on the rows given, as dataset_model_ready.csv was scaled on all wards)
    and the synthetic rows are mapped back to the units of X. space='as_given': X is augmented
    exactly as passed (for an already scaled matrix). seed, seed + 1 and seed + 2 seed the three
    generators; the default reproduces the draft's seeds 1, 2 and 3.
    """
    return _synthesise(X, y, seed, n_per_method, space)


def in_fold_augment(X_train, y_train, seed: int = EARLIER_DRAFT_SEED, n_per_method: int = N_PER_METHOD,
                    space: str = "robust") -> Augmentation:
    """
    The same generators applied to the TRAINING wards of one fold only (pass nothing else): the
    scaler that sets the noise scale is fitted on these rows, every synthetic row is made from
    them, and ``info`` records its parent ward(s), so that any later split or inner tuning can
    keep a synthetic row in the same group as its parents. This is the only acceptable way to
    augment; the project still does not, because it does not help (see docs/LEAKAGE.md).
    """
    return _synthesise(X_train, y_train, seed, n_per_method, space)


def parent_groups(index_real, aug: Augmentation) -> np.ndarray:
    """
    Group labels for real rows followed by synthetic rows, in the order of
    ``pd.concat([X_real, aug.X])`` -- for GroupKFold-style tuning on augmented data. Every parent of
    a synthetic row must sit in the same group as the row, so wards that are blended together by
    mixup are merged into one group (connected components of the parent pairs; label = smallest
    ward id of the component). A real ward that parents nothing is its own group. Then no inner
    split can put a synthetic row on one side and any of its parents on the other.
    """
    ids = [int(w) for w in np.asarray(index_real)]
    root = {w: w for w in ids}

    def find(w: int) -> int:
        while root[w] != w:
            root[w] = root[root[w]]
            w = root[w]
        return w

    for a, b in zip(aug.info["parent_a"].astype(int), aug.info["parent_b"].astype(int)):
        if a not in root or b not in root:
            raise ValueError(f"synthetic row with a parent ({a}, {b}) that is not among the real rows")
        ra, rb = find(a), find(b)
        if ra != rb:
            root[max(ra, rb)] = min(ra, rb)
    real = [find(w) for w in ids]
    synthetic = [find(int(a)) for a in aug.info["parent_a"]]
    return np.asarray(real + synthetic)


# --------------------------------------------------------------------------------------------------
# Estimators used by the leakage demonstration
# --------------------------------------------------------------------------------------------------
class InFoldAugmentedRegressor(RegressorMixin, BaseEstimator):
    """
    Fit-time augmentation from the rows passed to ``fit`` only (``in_fold_augment``), then a clone
    of ``estimator`` is fitted on real + synthetic rows. Inside an outer CV this is the correct,
    leak-free use of augmentation. With ``group_tuning=True`` the estimator's ``fit`` also receives
    ``groups`` (``parent_groups``: every synthetic row in the group of all its parent wards), so
    that an inner GroupKFold never separates a synthetic row from any of its parents.
    """

    def __init__(self, estimator, n_per_method: int = N_PER_METHOD, seed: int = EARLIER_DRAFT_SEED,
                 group_tuning: bool = False):
        self.estimator = estimator
        self.n_per_method = n_per_method
        self.seed = seed
        self.group_tuning = group_tuning

    def fit(self, X, y):
        Xf = _as_frame(X)
        yv = np.asarray(y, dtype=float)
        aug = in_fold_augment(Xf, yv, seed=self.seed, n_per_method=self.n_per_method)
        Xa = pd.concat([Xf, aug.X])
        ya = np.concatenate([yv, aug.y])
        est = clone(self.estimator)
        if self.group_tuning:
            est.fit(Xa, ya, groups=parent_groups(Xf.index, aug))
        else:
            est.fit(Xa, ya)
        self.estimator_ = est
        self.augmentation_info_ = aug.info
        self.n_real_ = len(Xf)
        return self

    def predict(self, X):
        return np.ravel(self.estimator_.predict(_as_frame(X)))


class FixedSyntheticRegressor(RegressorMixin, BaseEstimator):
    """
    Adds the SAME synthetic rows (made once, e.g. by ``earlier_draft_augment`` on all wards before
    any split) to every fit: the earlier design inside a CV loop. Deliberately leaky -- the rows
    include near-copies of whatever wards the fold tests. For the leakage demonstration only.
    """

    def __init__(self, estimator, synthetic: Augmentation):
        self.estimator = estimator
        self.synthetic = synthetic

    def fit(self, X, y):
        Xf = _as_frame(X)
        if list(Xf.columns) != list(self.synthetic.X.columns):
            raise ValueError("the synthetic rows have different columns from X")
        Xa = pd.concat([Xf, self.synthetic.X])
        ya = np.concatenate([np.asarray(y, dtype=float), self.synthetic.y])
        self.estimator_ = clone(self.estimator).fit(Xa, ya)
        self.n_real_ = len(Xf)
        return self

    def predict(self, X):
        return np.ravel(self.estimator_.predict(_as_frame(X)))
