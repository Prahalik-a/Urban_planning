"""
In-fold feature filters (scikit-learn transformers) for the ablation study.

The earlier draft of the project documented a three-step feature selection: drop near-zero-variance
columns, drop columns whose |r| with the score is below 0.05, and drop one column of every pair with
|r| > 0.9. Two things went wrong (issue 8):

* the steps were computed once on all 198 wards, outside any validation, so the target-based steps
  saw the test wards;
* the pair step never ran. It read columns ``feature_1``/``feature_2`` from a CSV that another
  script had overwritten with ``feature_A``/``feature_B``; the KeyError was swallowed by a bare
  ``try/except: pass``, and the model silently kept 124 features instead of the documented 90.

Here the two target-related steps are proper transformers. ``fit`` sees only the rows it is given
(inside a Pipeline evaluated by cross-validation: the training wards of the fold), and ``transform``
applies the stored selection to any rows. Invalid input raises; nothing is skipped silently.
scripts/04_ablation.py evaluates them against the reference model on identical folds. The final
model does not use them: the feature rules of ``wardq.features`` are fixed, documented and
target-free.

  CorrelationFilter(threshold=0.9, keep="target")
      Removes one column of every pair whose absolute Pearson correlation in the training rows
      exceeds ``threshold``. Pairs are visited from the most to the least correlated; when both
      members of a pair are still kept, the one with the smaller absolute correlation with the
      training target is removed (keep="target", the earlier draft's rule) or, target-free, the
      later column (keep="first"). A column is removed only while it still has a kept partner
      above the threshold, and afterwards no pair of kept columns exceeds the threshold. (The
      earlier draft's loop did not update the kept set while it ran, so in a chain A~B, B~C it
      could remove B and C although removing B alone resolves both pairs.)
  TargetCorrelationFilter(min_abs_r=0.05)
      Keeps the columns whose absolute Pearson correlation with the training target is at least
      ``min_abs_r``.

Decisions use correlations rounded to ``DECIMALS`` decimals and break ties by column position, so
the selection is deterministic and does not depend on the order of the rows. A column that is
constant in the training rows has correlation 0 with everything.

The near-zero-variance step of the earlier draft (variance < 0.01 on unscaled columns) is not
re-implemented: on unscaled data it selects by unit of measurement (a share in % has a much larger
variance than a ratio in 0-1), not by information.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

DECIMALS = 12
KEEP_RULES = ("target", "first")


# --------------------------------------------------------------------------------------------------
# Correlation helpers
# --------------------------------------------------------------------------------------------------
def _unit_columns(A: np.ndarray) -> np.ndarray:
    """Columns centred and scaled to unit Euclidean norm; constant columns become all zeros."""
    A = np.asarray(A, dtype=float)
    constant = np.ptp(A, axis=0) == 0
    centred = A - A.mean(axis=0)
    norm = np.sqrt(np.sum(centred ** 2, axis=0))
    out = np.zeros_like(centred)
    ok = ~constant & (norm > 0)
    out[:, ok] = centred[:, ok] / norm[ok]
    return out


def abs_corr_matrix(X) -> np.ndarray:
    """Absolute Pearson correlations between the columns of X (p x p, zero diagonal), rounded to
    ``DECIMALS`` decimals. Constant columns have correlation 0 with every column."""
    Z = _unit_columns(X)
    R = np.clip(np.abs(Z.T @ Z), 0.0, 1.0)
    np.fill_diagonal(R, 0.0)
    return np.round(R, DECIMALS)


def abs_corr_with_target(X, y) -> np.ndarray:
    """Absolute Pearson correlation of every column of X with y (length p), rounded to ``DECIMALS``
    decimals; 0 for constant columns (and for every column if y is constant)."""
    Z = _unit_columns(X)
    zy = _unit_columns(np.asarray(y, dtype=float).reshape(-1, 1))[:, 0]
    return np.round(np.clip(np.abs(Z.T @ zy), 0.0, 1.0), DECIMALS)


def _check_y(y, n_rows: int, who: str) -> np.ndarray:
    if y is None:
        raise ValueError(f"{who} requires y to be passed, but the target y is None (it learns from "
                         "the training target)")
    y = np.asarray(y, dtype=float).ravel()
    if len(y) != n_rows:
        raise ValueError(f"{who}: X has {n_rows} rows but y has {len(y)}")
    if not np.isfinite(y).all():
        raise ValueError(f"{who}: y contains NaN or inf")
    return y


def _input_names(est, n: int) -> list[str]:
    names = getattr(est, "feature_names_in_", None)
    return [str(c) for c in names] if names is not None else [f"x{i}" for i in range(n)]


# --------------------------------------------------------------------------------------------------
# Transformers
# --------------------------------------------------------------------------------------------------
class CorrelationFilter(SelectorMixin, BaseEstimator):
    """
    Remove one column of every highly correlated pair, learned from the training rows only.

    Parameters
    ----------
    threshold : pairs with |Pearson r| strictly greater than this are filtered (0 < threshold <= 1).
    keep : "target" keeps the member with the larger |r| with the training target (ties: the earlier
        column); "first" keeps the earlier column (target-free).

    Fitted attributes
    -----------------
    support_ : boolean mask of kept columns.
    removed_ : list of (kept_index, removed_index, abs_r), in the order the pairs were resolved.
    abs_corr_target_ : |r| of every column with the training target (keep="target"), else None.
    n_features_in_, feature_names_in_ : as in scikit-learn.
    """

    def __init__(self, threshold: float = 0.9, keep: str = "target"):
        self.threshold = threshold
        self.keep = keep

    def _check_params(self) -> None:
        if not (isinstance(self.threshold, (int, float)) and 0 < float(self.threshold) <= 1):
            raise ValueError(f"CorrelationFilter: threshold must be in (0, 1], got {self.threshold!r}")
        if self.keep not in KEEP_RULES:
            raise ValueError(f"CorrelationFilter: keep must be one of {KEEP_RULES}, got {self.keep!r}")

    def fit(self, X, y=None):
        self._check_params()
        X = validate_data(self, X, dtype=np.float64, ensure_min_samples=3)
        n_features = X.shape[1]
        ry = abs_corr_with_target(X, _check_y(y, X.shape[0], "CorrelationFilter(keep='target')")) \
            if self.keep == "target" else None
        R = abs_corr_matrix(X)
        i, j = np.triu_indices(n_features, k=1)
        r = R[i, j]
        hit = r > self.threshold
        i, j, r = i[hit], j[hit], r[hit]
        order = np.lexsort((j, i, -r))            # most correlated first; ties by column position
        keep = np.ones(n_features, dtype=bool)
        removed = []
        for a, b, rab in zip(i[order], j[order], r[order]):
            if not (keep[a] and keep[b]):
                continue                           # one member already removed: pair resolved
            # a < b: on equal target correlation the earlier column is kept
            drop, kept = (b, a) if ry is None or ry[a] >= ry[b] else (a, b)
            keep[drop] = False
            removed.append((int(kept), int(drop), float(rab)))
        self.support_ = keep
        self.removed_ = removed
        self.abs_corr_target_ = ry
        return self

    def _get_support_mask(self) -> np.ndarray:
        check_is_fitted(self, "support_")
        return self.support_

    def removed_pairs(self) -> list[dict]:
        """Resolved pairs as {"kept", "removed", "abs_r"} with column names (if fitted on a DataFrame)."""
        check_is_fitted(self, "support_")
        names = _input_names(self, self.n_features_in_)
        return [{"kept": names[k], "removed": names[d], "abs_r": r} for k, d, r in self.removed_]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = self.keep == "target"
        return tags


class TargetCorrelationFilter(SelectorMixin, BaseEstimator):
    """
    Keep the columns whose |Pearson r| with the training target is at least ``min_abs_r``
    (0 <= min_abs_r < 1). Raises if no column passes.

    Fitted attributes: support_, abs_corr_target_, n_features_in_, feature_names_in_.
    """

    def __init__(self, min_abs_r: float = 0.05):
        self.min_abs_r = min_abs_r

    def fit(self, X, y=None):
        if not (isinstance(self.min_abs_r, (int, float)) and 0 <= float(self.min_abs_r) < 1):
            raise ValueError(f"TargetCorrelationFilter: min_abs_r must be in [0, 1), got {self.min_abs_r!r}")
        X = validate_data(self, X, dtype=np.float64, ensure_min_samples=3)
        ry = abs_corr_with_target(X, _check_y(y, X.shape[0], "TargetCorrelationFilter"))
        support = ry >= self.min_abs_r
        if not support.any():
            raise ValueError(f"TargetCorrelationFilter: no column has |r| >= {self.min_abs_r} with the "
                             "target in the training rows")
        self.support_ = support
        self.abs_corr_target_ = ry
        return self

    def _get_support_mask(self) -> np.ndarray:
        check_is_fitted(self, "support_")
        return self.support_

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        return tags
