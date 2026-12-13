"""
02 -- Honest benchmark of all models; the single source of the headline numbers.

* Random CV: repeated 5-fold x 10 (seed 2026) for every model in wardq.models.MODEL_NAMES.
* Spatial CV: leave-one-zone-out (8 BBMP zones) for null, growth_ols, core_outer, ridge, et.
* Hyper-parameters are tuned INSIDE every training fold (nested); the values selected in every
  outer fold are saved. No augmentation; the test wards of a fold never reach its fit.
* The final model (ridge) was chosen before this benchmark (on the paper's earlier benchmark of the
  same wards, for its exact explanations), not on these results; other models are compared with it
  by Nadeau-Bengio corrected resampled t-tests on identical folds (Holm-adjusted).
* CV+ 80% prediction intervals for the final model, nested in the same outer splits; their coverage
  is also broken down by observed-score quintile, zone and core/outer area.
* Besides the ward-bootstrap CIs, cluster-bootstrap CIs (whole assembly constituencies for random
  CV, whole zones for leave-one-zone-out) and the skill within the core and the outer wards.

Outputs (results/):
  metrics.json             headline numbers (final model, random CV, LOZO, baselines, intervals,
                           within-group skill, fingerprint of the code and data used)
  benchmark.csv            model x scheme metrics (mean, SD over repeats, 95% ward-bootstrap CI)
  benchmark_tests.csv      corrected resampled t-tests vs the final model (random CV)
  oof_predictions.csv      ward_no, model, scheme, repeat, fold, y_true, y_pred
  hyperparameters.csv      selected hyper-parameters of every outer fold (JSON)
  hyperparameters_summary.json  distribution of the selected values, share at the grid ends
  lozo_per_zone.csv        leave-one-zone-out errors per held-out zone
  cvplus_intervals.csv     nested CV+ intervals of every (repeat, fold, ward)
  ward_table.csv           per ward: official scores and ranks, OOF prediction (mean over repeats),
                           80% interval (nested CV+ bounds averaged over repeats), residual

CV results are cached in results/cache/cv/ (keyed by a hash of model, data, splits, model code and
package versions); --recompute ignores the cache. A full run without cache takes about 30-40 min on
3 cores (most of it for random forest, extra trees and gradient boosting); a cached re-run takes
under a minute.

Run:  python scripts/02_benchmark.py [--recompute]
"""
import sys, pathlib  # noqa: E401
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from wardq import models as M  # noqa: E402
from wardq import validation as V  # noqa: E402
from wardq.config import (CACHE, COMPONENTS, DATA_PROCESSED, METRICS_PATH, N_REPEATS, N_SPLITS, PI_LEVEL,  # noqa: E402
                          RESULTS, SEED, TARGET, WARD_FEATURES, ensure_dir, fingerprint, limit_threads,
                          wardq_sources)
from wardq.data import load_wards  # noqa: E402
from wardq.features import build_features, load_ward_features  # noqa: E402
from wardq.uncertainty import nested_cvplus_intervals  # noqa: E402

LOZO_MODELS = ("null", "growth_ols", "core_outer", "ridge", "et")
SCHEMES = ("random", "lozo")
# Paper (same 198 wards, same 10 x 5 splits, Scheduled Caste/Tribe shares still included):
PAPER_RIDGE_R2_WITH_SC_ST = 0.3414
PAPER_RIDGE_LOZO_R2_WITH_SC_ST = 0.336
FINAL_MODEL_DECLARED = ("chosen before this benchmark, for its exact explanations, on the basis of the paper's "
                        "earlier benchmark of the same wards (where it was not the most accurate learner); "
                        "not selected on these results")
QUINTILE_LABELS = ["Q1_lowest", "Q2", "Q3", "Q4", "Q5_highest"]
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def rounded(obj, nd: int = 6):
    """Round floats for the JSON outputs (stable, readable; full precision stays in the CSVs)."""
    if isinstance(obj, dict):
        return {k: rounded(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        if not np.isfinite(obj):
            raise ValueError("non-finite number in JSON output")
        return round(float(obj), nd)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def write_json(obj, path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rounded(obj), fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def write_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(RESULTS / name, index=False, lineterminator="\n")


# --------------------------------------------------------------------------------------------------
def load_inputs():
    wards = load_wards()
    X = build_features(wards)
    on_disk = load_ward_features()
    if not on_disk.equals(X):
        raise RuntimeError("data/processed/ward_features.csv is stale: run python scripts/01_build_dataset.py")
    y = wards[TARGET].to_numpy(float)
    return wards, X, y


def run_all(wards, X, y, use_cache: bool) -> dict:
    cache = ensure_dir(CACHE / "cv") if use_cache else None
    splits = {"random": V.repeated_kfold(len(y), N_SPLITS, N_REPEATS, SEED), "lozo": V.zone_folds(wards)}
    oof = {}
    for name in M.MODEL_NAMES:
        for scheme in SCHEMES:
            if scheme == "lozo" and name not in LOZO_MODELS:
                continue
            t = time.time()
            oof[(name, scheme)] = V.run_cv(name, X, y, splits[scheme], meta=wards, cache_dir=cache)
            log(f"{name:10s} {scheme:6s} {len(splits[scheme]):3d} folds  {time.time() - t:6.1f} s")
    return oof


def summarise(oof: dict) -> tuple[pd.DataFrame, dict]:
    rows, summaries = [], {}
    keys = ["r2", "rmse", "mae", "spearman", "bottom20_precision"]
    for scheme in SCHEMES:
        for name in M.MODEL_NAMES:
            if (name, scheme) not in oof:
                continue
            s = V.pooled_summary(oof[(name, scheme)])
            summaries[(name, scheme)] = s
            row = {"model": name, "label": M.MODEL_LABELS[name], "scheme": scheme, "n_repeats": s["n_repeats"],
                   "final_model": name == M.FINAL_MODEL, "baseline": name in M.BASELINES,
                   "r2_mean": s["r2_mean"], "r2_sd": s["r2_sd"], "r2_ci95_lo": s["r2_ci95"][0],
                   "r2_ci95_hi": s["r2_ci95"][1]}
            for k in keys[1:]:
                row[k] = s[k]
                row[f"{k}_sd"] = s[f"{k}_sd"]
            rows.append(row)
    return pd.DataFrame(rows), summaries


def comparison_tests(oof: dict) -> pd.DataFrame:
    ref = oof[(M.FINAL_MODEL, "random")]
    rows = []
    for name in M.MODEL_NAMES:
        if name == M.FINAL_MODEL:
            continue
        res = V.paired_comparison(oof[(name, "random")], ref)
        rows.append({"model": name, "versus": M.FINAL_MODEL, "scheme": "random", **res})
    df = pd.DataFrame(rows)
    df["p_holm"] = multipletests(df["p"].to_numpy(), method="holm")[1]
    df["significant_5pct_holm"] = df["p_holm"] < 0.05
    return df


def hyperparameter_tables(oof: dict, n_features: int) -> tuple[pd.DataFrame, dict]:
    rows, summary = [], {}
    for (name, scheme), o in oof.items():
        hp = V.fold_hyperparameters(o)
        hp.insert(0, "scheme", scheme)
        hp.insert(0, "model", name)
        rows.append(hp)
        if scheme != "random":
            continue
        parsed = [json.loads(h) for h in hp["hyperparams"]]
        keys = sorted({k for p in parsed for k in p})
        s = {}
        for k in keys:
            vals = [p[k] for p in parsed if k in p]
            numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
            if numeric and len(set(vals)) > 8:
                a = np.asarray(vals, float)
                s[k] = {"median": float(np.median(a)), "q25": float(np.percentile(a, 25)),
                        "q75": float(np.percentile(a, 75)), "min": float(a.min()), "max": float(a.max())}
            else:
                s[k] = {str(v): int(c) for v, c in sorted(Counter(vals).items(), key=lambda kv: str(kv[0]))}
        grid = {g.replace("model__", ""): list(v) for g, v in M.GRIDS.get(name, {}).items()}
        if name == "ridge":
            grid = {"alpha": list(M.RIDGE_ALPHAS)}
        if name == "enet":
            grid = {"l1_ratio": list(M.ENET_L1_RATIOS)}
        boundary = {}
        for k, values in grid.items():
            vals = [p[k] for p in parsed if k in p]
            lo, hi = min(values), max(values)
            boundary[k] = {"grid": [float(v) for v in values] if k != "alpha" else [float(lo), float(hi)],
                           "share_at_lower_end": float(np.mean([np.isclose(v, lo) for v in vals])),
                           "share_at_upper_end": float(np.mean([np.isclose(v, hi) for v in vals])),
                           "lower_end_is_smallest_possible_value": M.is_natural_lower_limit(k, lo, n_features),
                           "upper_end_is_largest_possible_value": M.is_natural_upper_limit(k, hi)}
            if name == "enet" and k == "l1_ratio":
                boundary[k]["note"] = ("l1_ratio -> 0 is ridge regression, which is benchmarked separately; an "
                                       "optimum at the lower end means elastic net prefers an almost pure ridge penalty")
        if "alpha_path_position" in s:
            boundary["alpha_path"] = {"note": "alpha chosen on the estimator's own path (LassoCV/ElasticNetCV)",
                                      **{f"share_at_{k}": float(v) / len(parsed)
                                         for k, v in s["alpha_path_position"].items()}}
        summary[name] = {"selected": s, "grid_boundary": boundary} if boundary else {"selected": s}
    return pd.concat(rows, ignore_index=True), summary


def lozo_per_zone(oof: dict, wards: pd.DataFrame) -> pd.DataFrame:
    zone = wards.set_index("ward_no")["zone"]
    rows = []
    for name in LOZO_MODELS:
        o = oof[(name, "lozo")].copy()
        o["zone"] = o["ward_no"].map(zone)
        for z, g in o.groupby("zone"):
            e = g["y_pred"] - g["y_true"]
            rows.append({"model": name, "zone": z, "n_wards": int(len(g)), "mean_error": float(e.mean()),
                         "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e)))})
    return pd.DataFrame(rows)


def ward_table(wards: pd.DataFrame, oof_ridge: pd.DataFrame, ward_mean: pd.DataFrame) -> pd.DataFrame:
    """Per ward: official scores and ranks, the out-of-fold prediction (mean over the repeats) and the
    80% interval whose nested CV+ bounds are averaged over the same repeats (so it is centred on the
    prediction shown next to it)."""
    _, _, P = V.oof_matrix(oof_ridge)
    pred = pd.DataFrame({"ward_no": np.sort(oof_ridge["ward_no"].unique()), "pred_oof": P.mean(axis=0),
                         "pred_oof_sd": P.std(axis=0, ddof=1)})
    wm = ward_mean.set_index("ward_no").loc[pred["ward_no"]]
    if not np.allclose(wm["y_pred"].to_numpy(), pred["pred_oof"].to_numpy(), rtol=0, atol=1e-10):
        raise RuntimeError("ward_table: the CV+ predictions differ from the benchmark's out-of-fold predictions")
    cols = ["ward_no", "ward_name", "zone", "outer_zone", "constituency", TARGET, "rank_2013", "rank_2013_databook",
            *COMPONENTS]
    iv = ward_mean[["ward_no", "pi_lo", "pi_hi"]].rename(columns={"pi_lo": "pi80_lo", "pi_hi": "pi80_hi"})
    t = wards[cols].merge(pred, on="ward_no", how="left").merge(iv, on="ward_no", how="left")
    t["residual"] = t[TARGET] - t["pred_oof"]
    if t.isna().any().any() or len(t) != len(wards):
        raise RuntimeError("ward_table: missing values after merging predictions and intervals")
    return t


def coverage_breakdown(all_repeats: pd.DataFrame, wards: pd.DataFrame) -> dict:
    """Coverage of the nested CV+ intervals (all ward-repeats) by observed-score quintile (40 wards each;
    Q1 = lowest official WQS), by zone and by core/outer area. Marginal coverage can hide large
    differences between kinds of ward when the intervals have nearly constant width."""
    t = wards[["ward_no", "zone", "outer_zone", TARGET]].copy()
    t["quintile"] = pd.qcut(t[TARGET].rank(method="first"), 5, labels=QUINTILE_LABELS).astype(str)
    a = all_repeats.merge(t, on="ward_no", validate="many_to_one")
    width = a["pi_hi"] - a["pi_lo"]
    return {
        "unit": "ward-repeats of the nested CV+ (every ward in every repeat)",
        "width_range": [float(width.min()), float(width.max())],
        "by_observed_quintile": {q: float(a.loc[a["quintile"] == q, "covered"].mean()) for q in QUINTILE_LABELS},
        "by_zone": {z: float(g["covered"].mean()) for z, g in a.groupby("zone")},
        "by_area": {"core": float(a.loc[a["outer_zone"] == 0, "covered"].mean()),
                    "outer": float(a.loc[a["outer_zone"] == 1, "covered"].mean())},
        "below_interval_share": float((a[TARGET] < a["pi_lo"]).mean()),
        "above_interval_share": float((a[TARGET] > a["pi_hi"]).mean()),
    }


FINGERPRINT_FILES = (wardq_sources("data", "features", "models", "validation", "uncertainty")
                     + [ROOT / "scripts" / "02_benchmark.py", WARD_FEATURES, DATA_PROCESSED / "wards.csv"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--recompute", action="store_true", help="ignore cached CV results")
    args = ap.parse_args()
    limit_threads()
    ensure_dir(RESULTS)
    wards, X, y = load_inputs()
    log(f"{len(y)} wards, {X.shape[1]} features")

    oof = run_all(wards, X, y, use_cache=not args.recompute)
    bench, summ = summarise(oof)
    tests = comparison_tests(oof)
    hp_rows, hp_summary = hyperparameter_tables(oof, X.shape[1])
    log("CV+ intervals (nested) ...")
    cvp = nested_cvplus_intervals(X, y, wards, model=M.FINAL_MODEL, level=PI_LEVEL)
    # The CV+ point predictions are the outer-fold refits: identical to the benchmark's ridge OOF.
    ridge_oof = oof[(M.FINAL_MODEL, "random")]
    chk = ridge_oof.merge(cvp.all_repeats, on=["ward_no", "repeat", "fold"], suffixes=("", "_cvp"))
    if len(chk) != len(ridge_oof) or not np.allclose(chk["y_pred"], chk["y_pred_cvp"], atol=1e-10):
        raise RuntimeError("CV+ point predictions differ from the benchmark's out-of-fold predictions")

    # ---- write tables ---------------------------------------------------------------------------
    write_csv(bench, "benchmark.csv")
    write_csv(tests, "benchmark_tests.csv")
    oof_long = pd.concat([o.drop(columns="hyperparams").assign(model=name, scheme=scheme)
                          for (name, scheme), o in oof.items()], ignore_index=True)
    oof_long = oof_long[["ward_no", "model", "scheme", "repeat", "fold", "y_true", "y_pred"]]
    write_csv(oof_long, "oof_predictions.csv")
    write_csv(hp_rows, "hyperparameters.csv")
    write_json(hp_summary, RESULTS / "hyperparameters_summary.json")
    write_csv(lozo_per_zone(oof, wards), "lozo_per_zone.csv")
    write_csv(cvp.all_repeats, "cvplus_intervals.csv")
    write_csv(ward_table(wards, ridge_oof, cvp.ward_mean), "ward_table.csv")

    # ---- headline numbers -----------------------------------------------------------------------
    def block(name, scheme):
        s = summ[(name, scheme)]
        keys = ["n_repeats", "r2_mean", "r2_sd", "r2_ci95", "rmse", "rmse_sd", "mae", "mae_sd", "spearman",
                "spearman_sd", "bottom20_precision", "bottom20_precision_sd"]
        return {k: s[k] for k in keys}

    final_random = block(M.FINAL_MODEL, "random")
    final_lozo = block(M.FINAL_MODEL, "lozo")
    ward_index = wards.set_index("ward_no")
    final_random["r2_ci95_cluster"] = V.cluster_bootstrap_ci(ridge_oof, ward_index["constituency"],
                                                             "assembly constituency")
    final_lozo["r2_ci95_cluster"] = V.cluster_bootstrap_ci(oof[(M.FINAL_MODEL, "lozo")], ward_index["zone"], "zone")
    area = ward_index["outer_zone"].map({0: "core", 1: "outer"})
    within = V.within_group_skill(ridge_oof, area)
    within["definition"] = ("per repeat: R^2 around the group's own observed mean (1 - SSE/SS, raw out-of-fold "
                            "predictions, so a bias of the group counts as error) and Spearman correlation within "
                            "the group; mean over the repeats")
    best = max((m for m in M.MODEL_NAMES), key=lambda m: summ[(m, "random")]["r2_mean"])
    metrics = {
        "final_model": M.FINAL_MODEL,
        "final_model_label": M.MODEL_LABELS[M.FINAL_MODEL],
        "final_model_declared": FINAL_MODEL_DECLARED,
        "n_wards": int(len(y)),
        "n_features": int(X.shape[1]),
        "target": "Official Janaagraha Ward Quality Score 2013 (Databook), 0-10 scale",
        "cv": f"repeated {N_SPLITS}-fold x {N_REPEATS} (seed {SEED}); hyper-parameters tuned inside every "
              "training fold (nested); no augmentation. Spatial: leave-one-zone-out (8 BBMP zones).",
        "random_cv": final_random,
        "lozo": final_lozo,
        "baselines": {b: summ[(b, "random")]["r2_mean"] for b in M.BASELINES},
        "baselines_lozo": {b: summ[(b, "lozo")]["r2_mean"] for b in M.BASELINES},
        "models_random_cv_r2": {m: {"r2_mean": summ[(m, "random")]["r2_mean"],
                                    "r2_ci95": summ[(m, "random")]["r2_ci95"]} for m in M.MODEL_NAMES},
        "highest_random_cv_r2": {"model": best, "r2_mean": summ[(best, "random")]["r2_mean"],
                                 "note": "for information only; the final model is not chosen on this"},
        "tests_vs_final_model": {r.model: {"mean_diff_mse": r.mean_diff_mse, "p": r.p, "p_holm": r.p_holm}
                                 for r in tests.itertuples()},
        "within_group": within,
        "intervals": {"level": cvp.summary["level"], "coverage": cvp.summary["coverage"],
                      "mean_width": cvp.summary["mean_width"],
                      "coverage_sd_over_repeats": cvp.summary["coverage_sd_over_repeats"],
                      "coverage_repeat0": cvp.summary["coverage_repeat0"],
                      "coverage_shown_intervals": cvp.summary["coverage_ward_mean_bounds"],
                      "shown_intervals": "results/ward_table.csv and the dashboard: nested CV+ bounds averaged "
                                         "over the repeats, centred on the repeat-averaged prediction",
                      "conditional_coverage": coverage_breakdown(cvp.all_repeats, wards),
                      "guarantee": "CV+ guarantees coverage of at least about 1 - 2 x (1 - level) in finite "
                                   "samples for exchangeable wards; close to the nominal level is typical, "
                                   "and the figures here are empirical",
                      "method": cvp.summary["method"]},
        "comparison_with_paper": {
            "paper_ridge_random_r2_with_sc_st": PAPER_RIDGE_R2_WITH_SC_ST,
            "paper_ridge_lozo_r2_with_sc_st": PAPER_RIDGE_LOZO_R2_WITH_SC_ST,
            "difference_random": final_random["r2_mean"] - PAPER_RIDGE_R2_WITH_SC_ST,
            "difference_lozo": final_lozo["r2_mean"] - PAPER_RIDGE_LOZO_R2_WITH_SC_ST,
            "note": "Same wards, same target, same splits and features; the only change is the exclusion "
                    "of the Scheduled Caste/Tribe shares (the paper reports -0.0006 for that removal).",
        },
        "software": M.installed_versions(),
        "fingerprint": fingerprint(FINGERPRINT_FILES),
        "generated_by": "scripts/02_benchmark.py (wardq.validation.run_cv, pooled_summary; "
                        "wardq.uncertainty.nested_cvplus_intervals)",
    }
    write_json(metrics, METRICS_PATH)

    log(f"final model {M.FINAL_MODEL}: random-CV R2 {final_random['r2_mean']:.3f} "
        f"(SD {final_random['r2_sd']:.3f}, 95% CI {final_random['r2_ci95'][0]:.2f}-{final_random['r2_ci95'][1]:.2f}); "
        f"LOZO R2 {final_lozo['r2_mean']:.3f}; CV+ 80% coverage {cvp.summary['coverage']:.3f}, "
        f"mean width {cvp.summary['mean_width']:.2f}")
    print(bench[["model", "scheme", "r2_mean", "r2_sd", "r2_ci95_lo", "r2_ci95_hi", "rmse"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
