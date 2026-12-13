"""
Ward diagnostics: out-of-fold linear contributions of the final model (ridge) and the rule-based
"material deficit" report that replaces the earlier draft's "main area of lack".

Contributions
  For a fitted StandardScaler + Ridge pipeline the prediction of a ward is exactly

      prediction = intercept + sum_j coef_j * (x_j - mean_j) / scale_j

  so contrib_j = coef_j * (x_j - mean_j) / scale_j is an exact, deterministic additive attribution
  (no sampling, no explainer). mean_j and scale_j are the training wards' mean and SD, so a
  contribution is the model's predicted difference from an average training ward that is
  associated with feature j. ``oof_contributions`` computes them out of fold over the repeated
  5-fold CV: in every repeat a ward is explained only by the fold model that did not see it, and
  that fold model's coefficients are recorded with the contributions.

Groups (they partition every contribution, so base + the sum of all groups = prediction)
  * Service domains: the dictionary domains that contain service indicators (direction != 0),
    each summed over its service indicators only (household water access, household sanitation
    and drainage, energy = lighting, public infrastructure = roads, streetlights per road-km,
    parks, playgrounds, buses, solid waste = collection vehicles). In each repeat a service
    indicator's contribution counts in its domain only if the coefficient of the fold model that
    explained the ward has the sign of the reviewed direction.
  * ``NOT_INTERPRETED_GROUP``: the contributions of service indicators whose fold-model coefficient
    has the opposite sign to the reviewed direction (correlated inputs, or one influential ward).
    They are reported for transparency, are never a deficit and never offset one.
  * ``CONTEXT_GROUP``: every direction-0 feature (household composition, tenure, assets, cooking
    fuel, demographics, ward area, ...). These are not service measures; their summed
    contribution is reported for transparency and is NEVER a deficit.

Rules (TAU, STABILITY and TAU_INDICATOR in wardq.config)
  * A service domain is a MATERIAL DEFICIT of a ward iff its signed out-of-fold contribution sum is
    <= -TAU (0.10 WQS points) in at least STABILITY (80%) of the CV repeats.
  * The ward's main deficit domain is its material domain with the most negative mean
    contribution; wards without one get NO_DEFICIT ("No material deficit identified").
  * Within the ward's material domains, a feature is listed as an indicator to examine only if
      (i)   its direction in the feature dictionary is not 0 (context features are never listed);
      (ii)  its out-of-fold contribution is negative in >= STABILITY of the repeats (and negative
            on average over the repeats);
      (iii) the ward's value is on the undesirable side of the city median (below it for
            direction +1, above it for direction -1);
      (iv)  the coefficient of the fold model that explained the ward has the sign of the
            direction in >= STABILITY of the repeats (otherwise the contribution is an artefact of
            correlated inputs and is not interpreted). Only models that never saw the ward are
            used, so a ward's own official score cannot change its own list;
      (v)   its mean out-of-fold contribution is <= -TAU_INDICATOR (0.01 WQS points), so that
            negligible indicators are not presented as findings (added after review).
  Nothing in a ward's report depends on its own official score: contributions, coefficients and
  group sums all come from fold models that did not see it, and the city medians are target-free.

Interpretation
  Contributions are associations learned by a model that explains about a third of the variance.
  Listed indicators are "associated with a lower predicted score; examine in a field audit". They
  are not causes, and the report does not say what would change a ward's score.
"""
from __future__ import annotations

import json
import math
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import models as M
from .config import STABILITY, TAU, TAU_INDICATOR, TARGET
from .validation import Split, check_splits, repeated_kfold

CONTEXT_GROUP = "Context (not a service measure)"
NOT_INTERPRETED_GROUP = "Not interpreted (coefficient against the reviewed direction)"
GROUP_KINDS = {"service": "service", NOT_INTERPRETED_GROUP: "not_interpreted", CONTEXT_GROUP: "context"}
NO_DEFICIT_TEXT = "No material deficit identified"
# Value of main_deficit_domain for a ward without a material deficit. It is not one of pandas' default
# missing-value markers (such as 'None'), so the CSV reads back the same with plain pd.read_csv.
NO_DEFICIT = NO_DEFICIT_TEXT
INDICATOR_PHRASE = "Indicators associated with a lower predicted score; examine in a field audit"
N_SUMMARY_INDICATORS = 3            # indicator labels quoted in the one-line summary (all are in the JSON)
JSON_DIGITS = 6

DIAGNOSTICS_COLUMNS = ["ward_no", "domain", "kind", "n_features", "contrib_mean", "contrib_sd",
                       "n_repeats", "n_repeats_le_minus_tau", "share_repeats_le_minus_tau", "material"]
DEFICITS_COLUMNS = ["ward_no", "ward_name", "main_deficit_domain", "main_deficit_contrib_mean", "n_material",
                    "material_domains", "n_indicators", "indicators", "summary"]
INDICATOR_KEYS = ("feature", "label", "domain", "value", "unit", "city_median", "contrib_mean",
                  "share_repeats_negative", "share_repeats_coef_agrees")


# --------------------------------------------------------------------------------------------------
# Exact linear contributions
# --------------------------------------------------------------------------------------------------
def _check_linear_pipeline(pipe) -> tuple[StandardScaler, object]:
    if not isinstance(pipe, Pipeline) or "scale" not in pipe.named_steps or "model" not in pipe.named_steps:
        raise TypeError("linear_contributions needs a fitted Pipeline([('scale', StandardScaler), "
                        "('model', Ridge/RidgeCV)]) as returned by wardq.models.make_model('ridge')")
    scaler, model = pipe.named_steps["scale"], pipe.named_steps["model"]
    if not isinstance(scaler, StandardScaler) or not isinstance(model, (Ridge, RidgeCV)):
        raise TypeError(f"linear_contributions: expected StandardScaler + Ridge/RidgeCV, got "
                        f"{type(scaler).__name__} + {type(model).__name__}")
    if not hasattr(model, "coef_") or not hasattr(scaler, "scale_"):
        raise ValueError("linear_contributions: the pipeline is not fitted")
    if np.ndim(model.coef_) != 1:
        raise ValueError("linear_contributions: only single-output ridge models are supported")
    if not getattr(scaler, "with_mean", True) or not getattr(scaler, "with_std", True):
        raise ValueError("linear_contributions: the scaler must centre and scale")
    return scaler, model


def linear_contributions(fitted_pipeline, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """
    Exact additive contributions of a fitted StandardScaler + Ridge pipeline for the rows of X:
    contrib[i, j] = coef_j * (x_ij - mean_j) / scale_j and base = intercept, so that every row of
    contrib sums to prediction - base (asserted). Returns (contrib with X's index and the pipeline's
    feature order, base).
    """
    scaler, model = _check_linear_pipeline(fitted_pipeline)
    names = list(getattr(scaler, "feature_names_in_", []))
    if not names:
        raise ValueError("linear_contributions: fit the pipeline on a DataFrame so the feature names are known")
    missing = [c for c in names if c not in X.columns]
    if missing:
        raise ValueError(f"linear_contributions: X is missing features {missing}")
    Xf = X[names]
    Z = (Xf.to_numpy(dtype=float) - scaler.mean_) / scaler.scale_
    contrib = Z * np.asarray(model.coef_, float)
    base = float(model.intercept_)
    pred = np.ravel(fitted_pipeline.predict(Xf))
    if not np.allclose(base + contrib.sum(axis=1), pred, rtol=0.0, atol=1e-9):
        raise RuntimeError("linear contributions do not add up to the pipeline's predictions")
    return pd.DataFrame(contrib, index=X.index, columns=names), base


# --------------------------------------------------------------------------------------------------
# Out-of-fold contributions over repeated K-fold
# --------------------------------------------------------------------------------------------------
class OOFContributions(NamedTuple):
    per_repeat: np.ndarray        # (R, n, p) contribution of feature j to ward i in repeat r
    coef: np.ndarray              # (R, n, p) standardised coefficient of feature j in the fold model that
                                  #           explained ward i in repeat r (a model that never saw ward i)
    base: np.ndarray              # (R, n) intercept of the fold model that explained ward i in repeat r
    pred: np.ndarray              # (R, n) out-of-fold prediction = base + per_repeat.sum(axis=2)
    mean: pd.DataFrame            # wards x features, mean over repeats
    sd: pd.DataFrame              # wards x features, SD over repeats (ddof=1; NaN with one repeat)
    alphas: pd.DataFrame          # repeat, fold, alpha selected by the fold model's RidgeCV
    wards: np.ndarray             # ward_no, row order of X
    features: list[str]           # feature order of X


def oof_contributions(X: pd.DataFrame, y, splits: list[Split] | None = None,
                      model_name: str = M.FINAL_MODEL) -> OOFContributions:
    """
    Out-of-fold linear contributions of ``model_name`` (a StandardScaler + RidgeCV pipeline of
    wardq.models) over ``splits`` (default: the benchmark's repeated 5-fold x 10, seed 2026). Each
    fold model is fitted on its training wards only (alpha tuned inside, as in the benchmark) and
    explains only its test wards, so no ward is explained by a model that saw it. Fully
    deterministic: no sampling anywhere.
    """
    from threadpoolctl import threadpool_limits
    y = np.asarray(y, dtype=float)
    if len(y) != len(X):
        raise ValueError("X and y must have the same number of rows")
    if not np.isfinite(y).all():
        raise ValueError("y contains NaN or inf")
    if splits is None:
        splits = repeated_kfold(len(y))
    check_splits(splits, len(y))
    repeats = sorted({r for r, _, _, _ in splits})
    if repeats != list(range(len(repeats))):
        raise ValueError(f"split repeats must be numbered 0..R-1, got {repeats}")
    R, (n, p) = len(repeats), X.shape
    C = np.full((R, n, p), np.nan)
    K = np.full((R, n, p), np.nan)
    B = np.full((R, n), np.nan)
    alphas = []
    with threadpool_limits(limits=1):
        for r, f, tr, te in splits:
            pipe = M.make_model(model_name).fit(X.iloc[tr], y[tr])
            contrib, base = linear_contributions(pipe, X.iloc[te])
            C[r, te] = contrib[list(X.columns)].to_numpy()
            K[r, te] = np.asarray(pipe.named_steps["model"].coef_, float)[None, :]
            B[r, te] = base
            alphas.append({"repeat": int(r), "fold": int(f),
                           "alpha": float(pipe.named_steps["model"].alpha_)})
    if np.isnan(B).any() or np.isnan(C).any() or np.isnan(K).any():
        raise ValueError("every ward must be explained exactly once in every repeat (incomplete splits)")
    idx = pd.Index(X.index, name=X.index.name or "ward_no")
    mean = pd.DataFrame(C.mean(axis=0), index=idx, columns=X.columns)
    sd = pd.DataFrame(C.std(axis=0, ddof=1) if R > 1 else np.full((n, p), np.nan), index=idx, columns=X.columns)
    return OOFContributions(C, K, B, B + C.sum(axis=2), mean, sd, pd.DataFrame(alphas),
                            X.index.to_numpy(), list(X.columns))


# --------------------------------------------------------------------------------------------------
# Groups (service domains + context) and signed sums
# --------------------------------------------------------------------------------------------------
def diagnostic_groups(dictionary: pd.DataFrame, features: list[str]) -> dict[str, list[str]]:
    """
    Ordered {group: [features]} partition of ``features``: one group per dictionary domain that has
    service indicators (direction != 0), holding those indicators only, in dictionary order; then
    CONTEXT_GROUP with every direction-0 feature.
    """
    d = dictionary.set_index("feature")
    unknown = [c for c in features if c not in d.index]
    if unknown:
        raise ValueError(f"features missing from the feature dictionary: {unknown}")
    groups: dict[str, list[str]] = {}
    for c in features:
        if int(d.at[c, "direction"]) != 0:
            groups.setdefault(str(d.at[c, "domain"]), []).append(c)
    reserved = {CONTEXT_GROUP, NOT_INTERPRETED_GROUP} & set(groups)
    if reserved:
        raise ValueError(f"dictionary domains {sorted(reserved)} use a reserved group name")
    context = [c for c in features if int(d.at[c, "direction"]) == 0]
    if context:
        groups[CONTEXT_GROUP] = context
    return groups


def domain_sums(contrib, groups: dict[str, list[str]], features: list[str] | None = None):
    """
    Signed sums of contributions within each group (positive and negative contributions cancel).

    contrib: DataFrame (wards x features) -> DataFrame (wards x groups); or an array whose last
    axis is ``features`` (e.g. the (R, n, p) per-repeat array) -> array (..., n_groups).
    """
    if isinstance(contrib, pd.DataFrame):
        missing = [c for g in groups.values() for c in g if c not in contrib.columns]
        if missing:
            raise ValueError(f"domain_sums: contributions lack features {missing}")
        return pd.DataFrame({g: contrib[cols].sum(axis=1) for g, cols in groups.items()}, index=contrib.index)
    if features is None:
        raise ValueError("domain_sums: pass the feature names of the array's last axis")
    arr = np.asarray(contrib, float)
    pos = {c: j for j, c in enumerate(features)}
    return np.stack([arr[..., [pos[c] for c in cols]].sum(axis=-1) for cols in groups.values()], axis=-1)


def coefficient_agrees(oof: OOFContributions, direction: np.ndarray) -> np.ndarray:
    """(R, n, p) bool: feature j has a direction and the fold model that explained ward i in repeat r
    has a coefficient of that sign (the contribution can be read as a service measure)."""
    direction = np.asarray(direction, int)
    return (direction != 0)[None, None, :] & (np.sign(oof.coef) == direction[None, None, :])


def group_contributions(oof: OOFContributions, groups: dict[str, list[str]], direction: np.ndarray):
    """
    (names, kinds, S): S[r, i, k] = contribution of group k to ward i in repeat r, for the service
    domains of ``groups`` (counting a service indicator only in repeats where its fold coefficient
    agrees with its direction), then NOT_INTERPRETED_GROUP (the other service-indicator
    contributions), then CONTEXT_GROUP. The groups partition every contribution, so
    base + S.sum(axis=2) = prediction.
    """
    agree = coefficient_agrees(oof, direction)
    service_part = np.where(agree, oof.per_repeat, 0.0)
    service = [g for g in groups if g != CONTEXT_GROUP]
    names = service + [NOT_INTERPRETED_GROUP] + ([CONTEXT_GROUP] if CONTEXT_GROUP in groups else [])
    pos = {c: j for j, c in enumerate(oof.features)}
    parts = [service_part[..., [pos[c] for c in groups[g]]].sum(axis=-1) for g in service]
    directional = np.asarray(direction) != 0
    parts.append(np.where(directional[None, None, :] & ~agree, oof.per_repeat, 0.0).sum(axis=-1))
    if CONTEXT_GROUP in groups:
        parts.append(oof.per_repeat[..., [pos[c] for c in groups[CONTEXT_GROUP]]].sum(axis=-1))
    kinds = [GROUP_KINDS.get(g, "service") for g in names]
    return names, kinds, np.stack(parts, axis=-1)


# --------------------------------------------------------------------------------------------------
# Material deficits and indicators to examine
# --------------------------------------------------------------------------------------------------
class WardDiagnostics(NamedTuple):
    diagnostics: pd.DataFrame     # results/ward_diagnostics.csv (ward x group)
    deficits: pd.DataFrame        # results/ward_deficits.csv (one row per ward)
    feature_rules: pd.DataFrame   # ward x feature evaluation of rules (i)-(v) (long format)
    groups: dict[str, list[str]]  # static partition: service domains (direction != 0) + context


def min_repeats(n_repeats: int, stability: float = STABILITY) -> int:
    """Smallest number of repeats that is at least ``stability`` of ``n_repeats`` (8 of 10)."""
    if not 0 < stability <= 1:
        raise ValueError("stability must be in (0, 1]")
    return max(1, math.ceil(stability * n_repeats - 1e-9))


def _undesirable_side(values: np.ndarray, medians: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """True where a value is strictly on the undesirable side of the median for its direction."""
    return np.where(direction > 0, values < medians, np.where(direction < 0, values > medians, False))


def _r(x: float) -> float:
    return round(float(x), JSON_DIGITS)


def _decimals(x: float) -> int:
    ax = abs(x)
    return 0 if ax >= 100 else 1 if ax >= 10 else 2 if ax >= 0.01 else 3


def _describe(ind: dict) -> str:
    """'<label>: <value> <unit> (city median <median> <unit>)' for the one-line summary; value and
    median with the same number of decimals (two for shares, whose medians can have two), the unit
    on both ('%' for shares)."""
    unit = ind["unit"]
    nd = 2 if unit.startswith("%") else max(_decimals(ind["value"]), _decimals(ind["city_median"]))
    if unit.startswith("%"):
        return (f"{ind['label']}: {ind['value']:.{nd}f}{unit} "
                f"(city median {ind['city_median']:.{nd}f}%)")
    return f"{ind['label']}: {ind['value']:.{nd}f} {unit} (city median {ind['city_median']:.{nd}f} {unit})"


def final_coefficients(final_pipeline, features: list[str]) -> pd.Series:
    """Standardised ridge coefficients of the final pipeline, indexed by feature (checked order)."""
    scaler, model = _check_linear_pipeline(final_pipeline)
    names = list(getattr(scaler, "feature_names_in_", []))
    if names != list(features):
        raise ValueError("the final pipeline was fitted on different features (or a different order)")
    return pd.Series(np.asarray(model.coef_, float), index=features)


def ward_deficits(oof: OOFContributions, X: pd.DataFrame, wards: pd.DataFrame, dictionary: pd.DataFrame,
                  tau: float = TAU, stability: float = STABILITY,
                  tau_indicator: float = TAU_INDICATOR) -> WardDiagnostics:
    """
    Apply the deficit rules (module docstring) to out-of-fold contributions and coefficients.

    oof: from ``oof_contributions`` on X; X: feature matrix in its own units (index ward_no; the
    city median is taken over its rows, target-free); wards: ward table with ward_no and
    ward_name, row-aligned with X; dictionary: ``features.load_feature_dictionary()``.
    No model fitted on all wards is used: every input of a ward's report is out of fold.
    """
    if list(X.columns) != oof.features or not np.array_equal(X.index.to_numpy(), oof.wards):
        raise ValueError("X does not match the wards/features of the out-of-fold contributions")
    if not np.array_equal(wards["ward_no"].to_numpy(), X.index.to_numpy()):
        raise ValueError("wards and X must list the same wards in the same order")
    if tau <= 0 or tau_indicator <= 0:
        raise ValueError("tau and tau_indicator must be positive (a deficit is a contribution <= -tau)")
    feats = oof.features
    R, n, p = oof.per_repeat.shape
    k_min = min_repeats(R, stability)
    groups = diagnostic_groups(dictionary, feats)                  # fails clearly on unknown features
    d = dictionary.set_index("feature").loc[feats]
    direction = d["direction"].to_numpy(dtype=int)

    # ---- group level ------------------------------------------------------------------------------
    group_names, kinds, S = group_contributions(oof, groups, direction)     # (R, n, G)
    n_le = (S <= -tau).sum(axis=0)                                 # (n, G)
    is_service = np.array([k == "service" for k in kinds])
    material = (n_le >= k_min) & is_service[None, :]
    s_mean = S.mean(axis=0)
    s_sd = S.std(axis=0, ddof=1) if R > 1 else np.full_like(s_mean, np.nan)
    n_feat = [len(groups[g]) if g in groups else int((direction != 0).sum()) for g in group_names]
    diag = pd.DataFrame({
        "ward_no": np.repeat(oof.wards.astype(int), len(group_names)),
        "domain": np.tile(group_names, n),
        "kind": np.tile(kinds, n),
        "n_features": np.tile(n_feat, n),
        "contrib_mean": s_mean.ravel(),
        "contrib_sd": s_sd.ravel(),
        "n_repeats": R,
        "n_repeats_le_minus_tau": n_le.ravel().astype(int),
        "share_repeats_le_minus_tau": (n_le / R).ravel(),
        "material": material.ravel(),
    })[DIAGNOSTICS_COLUMNS]

    # ---- feature level: rules (i)-(v) ---------------------------------------------------------------
    values = X.to_numpy(dtype=float)
    medians = X.median(axis=0).to_numpy(dtype=float)
    n_neg = (oof.per_repeat < 0).sum(axis=0)                       # (n, p)
    n_agree = coefficient_agrees(oof, direction).sum(axis=0)       # (n, p)
    c_mean = oof.per_repeat.mean(axis=0)
    rule_i = np.broadcast_to(direction != 0, (n, p))
    rule_ii = (n_neg >= k_min) & (c_mean < 0)
    rule_iii = _undesirable_side(values, medians[None, :], direction[None, :])
    rule_iv = rule_i & (n_agree >= k_min)
    rule_v = c_mean <= -tau_indicator
    gpos = {g: k for k, g in enumerate(group_names)}
    feat_group = [next(g for g in groups if c in groups[g]) for c in feats]
    in_material = np.column_stack([material[:, gpos[g]] for g in feat_group])
    listed = rule_i & rule_ii & rule_iii & rule_iv & rule_v & in_material
    rules = pd.DataFrame({
        "ward_no": np.repeat(oof.wards.astype(int), p), "feature": np.tile(feats, n),
        "label": np.tile(d["label"].astype(str).to_numpy(), n), "group": np.tile(feat_group, n),
        "direction": np.tile(direction, n),
        "value": values.ravel(), "city_median": np.tile(medians, n),
        "contrib_mean": c_mean.ravel(), "n_repeats_negative": n_neg.ravel().astype(int),
        "n_repeats_coef_agrees": n_agree.ravel().astype(int),
        "rule_i_direction": rule_i.ravel(), "rule_ii_stable_negative": rule_ii.ravel(),
        "rule_iii_undesirable_side": rule_iii.ravel(), "rule_iv_coef_agrees": rule_iv.ravel(),
        "rule_v_material_size": rule_v.ravel(),
        "in_material_domain": in_material.ravel(), "listed": listed.ravel(),
    })

    # ---- one row per ward ---------------------------------------------------------------------------
    rows = []
    names = wards["ward_name"].astype(str).to_numpy()
    service = [g for g, k in zip(group_names, kinds) if k == "service"]
    for i, ward in enumerate(oof.wards.astype(int)):
        mat_idx = [gpos[g] for g in service if material[i, gpos[g]]]
        mat_idx.sort(key=lambda k: (s_mean[i, k], group_names[k]))
        mat_names = [group_names[k] for k in mat_idx]
        js = list(np.flatnonzero(listed[i]))
        js.sort(key=lambda j: (c_mean[i, j], feats[j]))
        indicators = [{
            "feature": feats[j], "label": str(d["label"].iat[j]), "domain": feat_group[j],
            "value": _r(values[i, j]), "unit": str(d["unit"].iat[j]), "city_median": _r(medians[j]),
            "contrib_mean": _r(c_mean[i, j]), "share_repeats_negative": _r(n_neg[i, j] / R),
            "share_repeats_coef_agrees": _r(n_agree[i, j] / R),
        } for j in js]
        if mat_names:
            main = mat_names[0]
            parts = ", ".join(f"{g} ({s_mean[i, gpos[g]]:+.2f} WQS points)" for g in mat_names)
            text = (f"Material deficit{'s' if len(mat_names) > 1 else ''} (out-of-fold contribution to the "
                    f"predicted score): {parts}.")
            if indicators:
                quoted = "; ".join(_describe(ind) for ind in indicators[:N_SUMMARY_INDICATORS])
                more = len(indicators) - N_SUMMARY_INDICATORS
                text += f" {INDICATOR_PHRASE}: {quoted}" + (f" (+{more} more)." if more > 0 else ".")
            else:
                text += " No single indicator meets the reporting rules."
        else:
            main, text = NO_DEFICIT, NO_DEFICIT_TEXT
        rows.append({
            "ward_no": int(ward), "ward_name": names[i], "main_deficit_domain": main,
            "main_deficit_contrib_mean": float(s_mean[i, gpos[main]]) if mat_names else np.nan,
            "n_material": len(mat_names),
            "material_domains": json.dumps(mat_names, ensure_ascii=False),
            "n_indicators": len(indicators),
            "indicators": json.dumps(indicators, ensure_ascii=False),
            "summary": text,
        })
    deficits = pd.DataFrame(rows)[DEFICITS_COLUMNS]
    return WardDiagnostics(diag, deficits, rules, groups)


def run_ward_diagnostics(wards: pd.DataFrame, X: pd.DataFrame, dictionary: pd.DataFrame,
                         splits: list[Split] | None = None) -> tuple[OOFContributions, WardDiagnostics]:
    """Out-of-fold contributions of the final model specification on the benchmark's repeated
    5-fold splits (default), then the deficit rules. The target is wards[TARGET] (official WQS 2013)."""
    if not np.array_equal(wards["ward_no"].to_numpy(), X.index.to_numpy()):
        raise ValueError("wards and X must list the same wards in the same order")
    y = wards[TARGET].to_numpy(dtype=float)
    oof = oof_contributions(X, y, splits)
    return oof, ward_deficits(oof, X, wards, dictionary)


def to_csv_text(df: pd.DataFrame) -> str:
    """The exact text written to results/ward_*.csv (full float precision, '\\n' line ends); used by
    scripts/06 and by the reproducibility test."""
    return df.to_csv(index=False, lineterminator="\n")


# --------------------------------------------------------------------------------------------------
# Summary (for the console, results/ward_diagnostics_summary.json and the README)
# --------------------------------------------------------------------------------------------------
def summarise(result: WardDiagnostics, wards: pd.DataFrame, top: int = 5) -> dict:
    """Counts of flagged wards, main deficit domains, most frequent indicators, core/outer and
    observed-quintile break-downs, and how much the domain sums vary between CV repeats."""
    dfc = result.deficits.merge(wards[["ward_no", "outer_zone", TARGET]], on="ward_no", how="left",
                                validate="one_to_one")
    flagged = dfc["main_deficit_domain"] != NO_DEFICIT
    n = len(dfc)
    k = int(round(0.2 * n))
    order = dfc[TARGET].rank(method="first")
    bottom, top_q = order <= k, order > n - k
    diag = result.diagnostics
    service = list(dict.fromkeys(diag.loc[diag["kind"] == "service", "domain"]))
    material_counts = diag[diag["material"]].groupby("domain").size()
    listed = result.feature_rules[result.feature_rules["listed"]]
    freq = sorted(listed.groupby(["feature", "label"]).size().items(), key=lambda kv: (-kv[1], kv[0]))
    sd = diag.loc[diag["kind"] == "service", "contrib_sd"]
    ni = diag[diag["kind"] == "not_interpreted"]["contrib_mean"]
    return {
        "n_wards": n,
        "n_wards_with_material_deficit": int(flagged.sum()),
        "share_wards_with_material_deficit": float(flagged.mean()),
        "main_deficit_domain_counts": {g: int((dfc["main_deficit_domain"] == g).sum()) for g in service}
                                      | {NO_DEFICIT: int((~flagged).sum())},
        "material_domain_counts": {g: int(material_counts.get(g, 0)) for g in service},
        "n_material_domains_distribution": {str(m): int((dfc["n_material"] == m).sum())
                                            for m in range(0, len(service) + 1)
                                            if (dfc["n_material"] == m).any()},
        "indicators_per_flagged_ward": {
            "median": float(dfc.loc[flagged, "n_indicators"].median()) if flagged.any() else 0.0,
            "min": int(dfc.loc[flagged, "n_indicators"].min()) if flagged.any() else 0,
            "max": int(dfc.loc[flagged, "n_indicators"].max()) if flagged.any() else 0},
        "n_listed_indicators": int(len(listed)),
        "smallest_listed_indicator_abs_contrib": float(listed["contrib_mean"].abs().min()) if len(listed) else 0.0,
        "flagged_wards_without_listed_indicator": int((flagged & (dfc["n_indicators"] == 0)).sum()),
        f"top_{top}_indicators": [{"feature": f, "label": lab, "n_wards": int(c)} for (f, lab), c in freq[:top]],
        "flagged_by_area": {"core": int((flagged & (dfc["outer_zone"] == 0)).sum()),
                            "outer": int((flagged & (dfc["outer_zone"] == 1)).sum())},
        "flagged_in_observed_bottom_quintile": f"{int((flagged & bottom).sum())} of {int(bottom.sum())}",
        "flagged_in_observed_top_quintile": f"{int((flagged & top_q).sum())} of {int(top_q.sum())}",
        "repeat_variation_service_domains": {
            "note": "SD over the CV repeats of a ward's service-domain sum: the stability rule removes this "
                    "fold-assignment noise; it does not measure the statistical uncertainty of the coefficients",
            "median_sd": float(sd.median()), "p90_sd": float(sd.quantile(0.9))},
        "not_interpreted_contrib": {"median_abs": float(ni.abs().median()), "max_abs": float(ni.abs().max())},
    }
