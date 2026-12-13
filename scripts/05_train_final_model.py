"""
05 -- Train the final model on all 198 wards and write its model card.

The final model is the benchmarked specification, unchanged: wardq.models.make_model('ridge')
(standardise + RidgeCV). Its cross-validated performance is the one in results/metrics.json
(written by 02_benchmark.py, which must run first); nothing is re-estimated differently here.

Outputs:
  models/final_model.joblib   dict: pipeline (fitted on all wards), features, alpha, cvplus (fitted
                              CV+ for 80% intervals of new inputs), bootstrap_coefs (B = 500 ward-
                              bootstrap refits at the fixed alpha, standardised units, column 0 =
                              intercept), bootstrap_columns, bootstrap_level (level of the what-if
                              range), train_ranges {feature: [min, max]}, medians {feature: city
                              median}, seed, n_wards
  models/model_card.json      versions, SHA-256 of the data and of the model file, fingerprint of
                              the code, seed, CV metrics (copied from metrics.json), features,
                              intended use and limitations
  results/final_model_coefficients.csv
                              standardised and per-unit coefficients, bootstrap 90% range, sign
                              stability, agreement with the dictionary's direction

wardq.models.load_final_model() refuses to load the pickle if the installed package versions, the
processed data or the model file's checksum differ from the model card, and tells the user to run
this script.

Run:  python scripts/05_train_final_model.py
"""
import sys, pathlib  # noqa: E401
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import json  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from wardq import models as M  # noqa: E402
from wardq.config import (DATABOOK, FINAL_MODEL_PATH, METRICS_PATH, MODEL_CARD_PATH, MODELS, PI_LEVEL,  # noqa: E402
                          RAW_DATASET, RESULTS, SEED, TARGET, WARD_FEATURES, ensure_dir, fingerprint,
                          limit_threads, rel, wardq_sources)
from wardq.data import load_wards  # noqa: E402
from wardq.features import (FEATURE_DICTIONARY_PATH, build_features, load_feature_dictionary,  # noqa: E402
                            load_ward_features)
from wardq.uncertainty import CVPlus  # noqa: E402

N_BOOT_COEF = 500
CHANGE_LEVEL = 0.90          # level of the bootstrap range shown for what-if changes
FINGERPRINT_FILES = (wardq_sources("data", "features", "models", "uncertainty")
                     + [ROOT / "scripts" / "05_train_final_model.py"])


def rounded(obj, nd: int = 6):
    if isinstance(obj, dict):
        return {k: rounded(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), nd)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def bootstrap_coefficients(Z: np.ndarray, y: np.ndarray, alpha: float, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, 1 + p): intercept and coefficients of Ridge(alpha) refitted on ward-bootstrap samples of
    the standardised matrix Z (standardised with the final pipeline's scaler)."""
    rng = np.random.RandomState(seed)
    n = len(y)
    out = np.empty((n_boot, 1 + Z.shape[1]))
    for b in range(n_boot):
        idx = rng.randint(0, n, n)
        r = Ridge(alpha=alpha).fit(Z[idx], y[idx])
        out[b, 0] = r.intercept_
        out[b, 1:] = r.coef_
    return out


def coefficient_table(pipe, X: pd.DataFrame, boot: np.ndarray) -> pd.DataFrame:
    d = load_feature_dictionary().set_index("feature")
    scaler, ridge = pipe.named_steps["scale"], pipe.named_steps["model"]
    coef = ridge.coef_
    q = (1 - CHANGE_LEVEL) / 2
    lo, hi = np.quantile(boot[:, 1:], [q, 1 - q], axis=0)
    t = pd.DataFrame({
        "feature": X.columns, "label": d.loc[X.columns, "label"].to_numpy(),
        "domain": d.loc[X.columns, "domain"].to_numpy(), "unit": d.loc[X.columns, "unit"].to_numpy(),
        "direction": d.loc[X.columns, "direction"].to_numpy(),
        "coef_std": coef, "coef_per_unit": coef / scaler.scale_, "mean": scaler.mean_, "scale": scaler.scale_,
        "boot90_lo_std": lo, "boot90_hi_std": hi,
        "boot_sign_agreement": (np.sign(boot[:, 1:]) == np.sign(coef)).mean(axis=0),
    })
    t["coef_agrees_with_direction"] = np.where(t["direction"] == 0, "context",
                                               np.where(np.sign(t["coef_std"]) == t["direction"], "yes", "no"))
    return t


def coverage_limitation(intervals: dict) -> str:
    """One sentence on how unevenly the 80% intervals cover different kinds of ward (metrics.json)."""
    cc = intervals["conditional_coverage"]
    q, z = cc["by_observed_quintile"], cc["by_zone"]
    zlo, zhi = min(z, key=z.get), max(z, key=z.get)
    return (f"Prediction intervals have {intervals['level']:.0%} coverage on average over wards, not for every "
            f"ward: their width is nearly constant, so in nested cross-validation they covered "
            f"{q['Q1_lowest']:.0%} of the 40 lowest-scoring wards and {q['Q5_highest']:.0%} of the 40 "
            f"highest-scoring wards (middle quintile {q['Q3']:.0%}), and by zone from {z[zlo]:.0%} ({zlo}) to "
            f"{z[zhi]:.0%} ({zhi}).")


def model_card(pipe, X, alpha, metrics) -> dict:
    keep = ("random_cv", "lozo", "baselines", "intervals", "cv", "within_group")
    files = [RAW_DATASET, WARD_FEATURES, FEATURE_DICTIONARY_PATH, DATABOOK]
    return {
        "model": M.FINAL_MODEL,
        "label": M.MODEL_LABELS[M.FINAL_MODEL],
        "specification": "Pipeline(StandardScaler, RidgeCV(alphas=logspace(-2, 5, 60), efficient "
                         "leave-one-out)) = wardq.models.make_model('ridge'), fitted on all wards",
        "alpha": float(alpha),
        "n_wards": int(len(X)),
        "n_features": int(X.shape[1]),
        "features": list(X.columns),
        "target": f"{TARGET}: official Janaagraha Ward Quality Score 2013 (Databook), 0-10 scale",
        "seed": SEED,
        "versions": M.installed_versions(),
        "data_sha256": {rel(p): M.sha256_file(p) for p in files},
        "fingerprint": fingerprint(FINGERPRINT_FILES),
        "cv_metrics": {k: metrics[k] for k in keep},
        "cv_metrics_source": "results/metrics.json (scripts/02_benchmark.py)",
        "uncertainty": {"prediction_intervals": f"CV+ (inner 5-fold) at level {PI_LEVEL}, marginal coverage",
                        "what_if_range": f"{int(CHANGE_LEVEL * 100)}% range of {N_BOOT_COEF} ward-bootstrap "
                                         "refits at the fixed alpha"},
        "intended_use": (
            "Research and screening: an out-of-sample estimate of the 2013 Ward Quality Score of the 198 "
            "BBMP wards (2009-2022 delimitation) from Census 2011 and municipal indicators, with 80% "
            "prediction intervals, to help choose wards for field audits and to describe which indicators "
            "are associated with lower scores."),
        "not_intended_for": [
            "Ranking or funding decisions about individual wards without a field audit. A band (one of "
            "five groups of 20% of the wards, counted from the lowest score up) and a model-based what-if "
            "may be used for screening and description, but not as a decision rule: a band is not a rank, "
            "and within the core the model cannot separate wards.",
            "Causal or prescriptive statements: coefficients and what-if changes are associations.",
            "Wards of the 2022 (243-ward) or later delimitations, other cities or other years.",
        ],
        "limitations": [
            f"Explains about a third of the variance (random-CV R2 {metrics['random_cv']['r2_mean']:.2f}, "
            f"95% CI {metrics['random_cv']['r2_ci95'][0]:.2f}-{metrics['random_cv']['r2_ci95'][1]:.2f}); "
            "individual predictions are uncertain (see the 80% intervals).",
            "Inputs are not contemporaneous with the 2013 target: Census houselisting 2010 and population "
            "2011; BBMP inventories undated (after 2013); solid-waste tables January 2019.",
            "Many inputs (mostly census shares, also road density) are strongly correlated with each other; "
            "individual coefficients are not separately identifiable and are not causal effects.",
            coverage_limitation(metrics["intervals"]),
            "Scheduled Caste/Tribe shares are excluded by design (ethics).",
            "Only 198 wards: the model must not be extrapolated far beyond the observed input ranges "
            "(train_ranges in the model file).",
        ],
        "artefact": rel(FINAL_MODEL_PATH),
        "retrain": "python scripts/05_train_final_model.py",
    }


def main() -> None:
    limit_threads()
    ensure_dir(MODELS)
    if not METRICS_PATH.exists():
        raise SystemExit(f"{rel(METRICS_PATH)} not found: run python scripts/02_benchmark.py first")
    with open(METRICS_PATH, encoding="utf-8") as fh:
        metrics = json.load(fh)
    wards = load_wards()
    X = build_features(wards)
    if not load_ward_features().equals(X):
        raise SystemExit("data/processed/ward_features.csv is stale: run python scripts/01_build_dataset.py")
    if metrics["final_model"] != M.FINAL_MODEL or metrics["n_features"] != X.shape[1]:
        raise SystemExit("results/metrics.json does not describe this model/feature set: re-run 02_benchmark.py")
    y = wards[TARGET].to_numpy(float)

    pipe = M.make_model(M.FINAL_MODEL).fit(X, y)
    alpha = float(pipe.named_steps["model"].alpha_)
    if np.isclose(alpha, M.RIDGE_ALPHAS.min()) or np.isclose(alpha, M.RIDGE_ALPHAS.max()):
        raise SystemExit(f"ridge alpha {alpha} is at the end of the grid: widen RIDGE_ALPHAS")
    cvplus = CVPlus(M.FINAL_MODEL, n_splits=5, seed=SEED).fit(X, y)
    Z = pipe.named_steps["scale"].transform(X)
    boot = bootstrap_coefficients(Z, y, alpha, N_BOOT_COEF, SEED)

    final = {
        "pipeline": pipe,
        "features": list(X.columns),
        "alpha": alpha,
        "cvplus": cvplus,
        "bootstrap_coefs": boot,
        "bootstrap_columns": ["intercept"] + list(X.columns),
        "bootstrap_level": CHANGE_LEVEL,
        "train_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in X.columns},
        "medians": {c: float(X[c].median()) for c in X.columns},
        "seed": SEED,
        "n_wards": int(len(X)),
    }
    joblib.dump(final, FINAL_MODEL_PATH)
    card = model_card(pipe, X, alpha, metrics)
    card["model_sha256"] = M.sha256_file(FINAL_MODEL_PATH)
    with open(MODEL_CARD_PATH, "w", encoding="utf-8") as fh:
        json.dump(rounded(card), fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    coefs = coefficient_table(pipe, X, boot)
    coefs.to_csv(RESULTS / "final_model_coefficients.csv", index=False, lineterminator="\n")

    # Round trip: the saved model loads (version check) and reproduces the in-memory predictions.
    loaded = M.load_final_model()
    if not np.array_equal(loaded["pipeline"].predict(X), pipe.predict(X)):
        raise RuntimeError("saved final model does not reproduce the fitted predictions")
    p, lo, hi = cvplus.predict_interval(X.iloc[:3], PI_LEVEL)
    print(f"final model: ridge, alpha = {alpha:.2f}, {X.shape[1]} features, {len(X)} wards")
    print(f"in-sample R2 (not a performance estimate) = "
          f"{1 - np.sum((y - pipe.predict(X)) ** 2) / np.sum((y - y.mean()) ** 2):.3f}; "
          f"cross-validated R2 (metrics.json) = {metrics['random_cv']['r2_mean']:.3f}")
    print(f"coefficients disagreeing with the dictionary direction: "
          f"{int((coefs['coef_agrees_with_direction'] == 'no').sum())} of "
          f"{int((coefs['direction'] != 0).sum())} directional features")
    print(f"example CV+ {int(PI_LEVEL * 100)}% interval, ward {X.index[0]}: {p[0]:.2f} [{lo[0]:.2f}, {hi[0]:.2f}]")
    print(f"wrote {rel(FINAL_MODEL_PATH)}, {rel(MODEL_CARD_PATH)}, results/final_model_coefficients.csv")


if __name__ == "__main__":
    main()
