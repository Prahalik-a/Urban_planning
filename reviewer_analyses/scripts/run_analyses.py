"""Reviewer-response analyses for the Bengaluru Ward Quality Score paper.

Fits new models (ridge only) and computes every number requested in parts A and B of the reviewer
response. Reads existing data and results only; writes to reviewer_analyses/results/ and
reviewer_analyses/summary.json. Does not touch any existing repo file, model or the app.

Run:  python reviewer_analyses/scripts/run_analyses.py
"""
from __future__ import annotations

import json
import math
import sys
import time
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.model_selection import KFold, LeaveOneGroupOut  # noqa: E402
from shapely.geometry import shape  # noqa: E402
from shapely.strtree import STRtree  # noqa: E402

from wardq import config as C  # noqa: E402
from wardq import explain as E  # noqa: E402
from wardq import models as M  # noqa: E402
from wardq import uncertainty as U  # noqa: E402
from wardq import validation as V  # noqa: E402
from wardq.data import load_wards  # noqa: E402
from wardq.features import build_features, load_feature_dictionary  # noqa: E402

OUT = ROOT / "reviewer_analyses"
RES = OUT / "results"
RES.mkdir(parents=True, exist_ok=True)
SEED = C.SEED
N_BOOT = 2000
TAU = C.TAU
PI_LEVEL = C.PI_LEVEL
MARGINS = (0.02, 0.05, 0.10)
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def clean(o):
    """JSON-safe copy: numpy scalars to Python, non-finite floats to None, floats rounded to 6dp."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return None if not math.isfinite(v) else round(v, 6)
    return o


def write_json(obj, path):
    path.write_text(json.dumps(clean(obj), indent=1, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(df, name):
    df.to_csv(RES / name, index=False, lineterminator="\n")


def r2(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def spear(y, p):
    return float(stats.spearmanr(y, p).statistic)


# --------------------------------------------------------------------------------------------------
# Data and shared helpers
# --------------------------------------------------------------------------------------------------
def load_all():
    wards = load_wards()
    X = build_features(wards)
    y = wards[C.TARGET].to_numpy(dtype=float)
    wt = V.read_result_csv(RES.parents[1] / "results" / "ward_table.csv").sort_values("ward_no").reset_index(drop=True)
    oof_all = V.read_result_csv(RES.parents[1] / "results" / "oof_predictions.csv")
    splits = V.repeated_kfold(len(wards), C.N_SPLITS, C.N_REPEATS, SEED)
    return wards, X, y, wt, oof_all, splits


def ridge_oof_from_file(oof_all):
    d = oof_all[(oof_all["model"] == "ridge") & (oof_all["scheme"] == "random")].copy()
    d = d.sort_values(["repeat", "fold", "ward_no"]).reset_index(drop=True)
    if "hyperparams" not in d.columns:
        d["hyperparams"] = "{}"
    return d[V.OOF_COLUMNS]


def oof_from_preds(template: pd.DataFrame, ward_of_row: np.ndarray, P: np.ndarray) -> pd.DataFrame:
    """Build an OOF frame like ``template`` (repeat, fold, ward_no) with y_pred from P[r, ward]."""
    out = template.copy()
    pos = {int(w): j for j, w in enumerate(ward_of_row)}
    vals = np.empty(len(out))
    for i, (rep, w) in enumerate(zip(out["repeat"].to_numpy(), out["ward_no"].to_numpy())):
        vals[i] = P[int(rep), pos[int(w)]]
    out["y_pred"] = vals
    return out


def paired_stats(oof_a: pd.DataFrame, oof_b: pd.DataFrame, y: np.ndarray, cluster_of_ward: pd.Series,
                 n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired Delta R^2 = R^2(a) - R^2(b) on identical repeated 5-fold folds, with a corrected
    resampled t interval (Nadeau & Bengio 2003), a cluster-bootstrap interval (assembly
    constituency, whole clusters resampled) and TOST equivalence tests on the same corrected SE."""
    fa, fb = V.fold_scores(oof_a), V.fold_scores(oof_b)
    m = fa.merge(fb, on=["repeat", "fold"], suffixes=("_a", "_b"), validate="one_to_one")
    if len(m) != len(fa) or len(m) != len(fb):
        raise ValueError("paired_stats: different folds")
    for (r, f), ga in oof_a.groupby(["repeat", "fold"]):
        gb = oof_b[(oof_b["repeat"] == r) & (oof_b["fold"] == f)]
        if set(ga["ward_no"]) != set(gb["ward_no"]):
            raise ValueError("paired_stats: the two CV runs do not use identical folds")
    wa, ya, Pa = V.oof_matrix(oof_a)
    wb, yb, Pb = V.oof_matrix(oof_b)
    if not np.array_equal(wa, wb):
        raise ValueError("paired_stats: different ward order")
    R, n = Pa.shape
    K = len(m) // R
    n_test = float(m["n_test_a"].mean())
    n_train = n - n_test
    sst = float(np.sum((y - y.mean()) ** 2))
    d = -K * ((m["mse_a"] * m["n_test_a"]).to_numpy() - (m["mse_b"] * m["n_test_b"]).to_numpy()) / sst
    rep_delta = np.array([r2(ya, Pa[i]) - r2(ya, Pb[i]) for i in range(R)])
    delta = float(rep_delta.mean())
    if abs(d.mean() - delta) > 1e-8:
        raise ValueError(f"paired_stats: fold contributions {d.mean():.6f} != {delta:.6f}")
    J = len(d)
    var = float(d.var(ddof=1))
    se = float(np.sqrt((1.0 / J + n_test / n_train) * var)) if var > 0 else 0.0
    if se > 0:
        t = float(d.mean() / se)
        p = float(2 * stats.t.sf(abs(t), J - 1))
        tcrit = float(stats.t.ppf(0.975, J - 1))
        ci_t = [float(d.mean() - tcrit * se), float(d.mean() + tcrit * se)]
    else:
        t, p, ci_t = (0.0, 1.0, [delta, delta]) if delta == 0 else (float(np.sign(delta) * np.inf), 0.0,
                                                                   [float(d.mean()), float(d.mean())])
    # cluster bootstrap of the paired mean Delta R^2
    labels = pd.Series(cluster_of_ward).reindex(wa)
    if labels.isna().any():
        raise ValueError("paired_stats: missing cluster label")
    cl = np.array(sorted(labels.unique(), key=str))
    mem = [np.flatnonzero(labels.to_numpy() == c) for c in cl]
    rng = np.random.RandomState(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([mem[k] for k in rng.randint(0, len(cl), len(cl))])
        boot[b] = np.mean([r2(ya[idx], Pa[i, idx]) - r2(ya[idx], Pb[i, idx]) for i in range(R)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    tost = {}
    if se > 0:
        for mg in MARGINS:
            p_low = float(stats.t.sf((delta + mg) / se, J - 1))       # H0: delta <= -mg
            p_up = float(stats.t.cdf((delta - mg) / se, J - 1))       # H0: delta >= +mg
            pt = max(p_low, p_up)
            tost[f"{mg:.2f}"] = {"p_tost": float(pt), "equivalent_5pct": bool(pt < 0.05)}
    else:
        for mg in MARGINS:
            tost[f"{mg:.2f}"] = {"p_tost": 0.0 if abs(delta) < mg else 1.0,
                                 "equivalent_5pct": bool(abs(delta) < mg)}
    return {
        "delta_r2": delta, "share_repeats_better": float(np.mean(rep_delta > 0)),
        "ci95_corrected_t": ci_t, "ci95_cluster_bootstrap": [float(lo), float(hi)],
        "se_corrected": se, "t_corrected": t, "p_corrected": p, "n_folds": int(J),
        "n_test_per_fold": n_test, "n_train_per_fold": n_train, "n_clusters": int(len(cl)),
        "tost": tost,
    }


def summarise_oof(oof: pd.DataFrame, y: np.ndarray) -> dict:
    s = V.pooled_summary(oof)
    return {"r2": s["r2_mean"], "r2_sd": s["r2_sd"], "r2_ci95": s["r2_ci95"], "rmse": s["rmse"],
            "mae": s["mae"], "spearman": s["spearman"], "spearman_sd": s["spearman_sd"]}


# --------------------------------------------------------------------------------------------------
# Spatial weights (queen contiguity from BBMP_oldWards.geojson)
# --------------------------------------------------------------------------------------------------
def build_weights(ward_ids):
    g = json.loads((C.GEOJSON).read_text(encoding="utf-8"))
    feats = g["features"]
    geos = [shape(f["geometry"]) for f in feats]
    ids = [int(f["properties"]["WARD_NO"]) for f in feats]
    tree = STRtree(geos)
    adj = {w: set() for w in ids}
    for k, (i, g1) in enumerate(zip(ids, geos)):
        for j in tree.query(g1):
            j = int(j)
            if j == k:
                continue
            g2 = geos[j]
            if g1.intersects(g2) and (g1.touches(g2) or g1.overlaps(g2)):
                adj[i].add(ids[j])
    if set(ward_ids) != set(ids):
        raise ValueError("geojson ward numbers do not match the ward table")
    W = np.zeros((len(ward_ids), len(ward_ids)))
    pos = {int(w): i for i, w in enumerate(ward_ids)}
    for w in ward_ids:
        nb = sorted(adj[int(w)])
        if not nb:
            raise ValueError(f"ward {w} has no queen neighbour")
        for v in nb:
            W[pos[int(w)], pos[int(v)]] = 1.0 / len(nb)
    n_nb = np.array([len(adj[int(w)]) for w in ward_ids])
    info = {"type": "queen contiguity, row-standardised", "n_wards": int(len(ward_ids)),
            "n_links_directed": int(W.astype(bool).sum()),
            "neighbours_min": int(n_nb.min()), "neighbours_max": int(n_nb.max()),
            "neighbours_mean": float(n_nb.mean()), "rows_sum_to_one": bool(np.allclose(W.sum(1), 1))}
    return W, info


def morans_i(x: np.ndarray, W: np.ndarray, n_perm: int = 999, seed: int = SEED) -> dict:
    x = np.asarray(x, float)
    z = x - x.mean()
    I = float(z @ (W @ z) / (z @ z))
    rng = np.random.RandomState(seed)
    perm = np.empty(n_perm)
    for b in range(n_perm):
        zp = rng.permutation(z)
        perm[b] = zp @ (W @ zp) / (zp @ zp)
    p_two = float((1 + np.sum(np.abs(perm) >= abs(I))) / (n_perm + 1))
    return {"moran_i": I, "p_perm_two_sided": p_two, "n_perm": n_perm,
            "mean_perm": float(perm.mean()), "sd_perm": float(perm.std(ddof=1))}


def lisa(x: np.ndarray, W: np.ndarray, n_perm: int = 999, seed: int = SEED) -> pd.DataFrame:
    x = np.asarray(x, float)
    z = x - x.mean()
    lag = W @ z
    local = z * lag
    n = len(z)
    p = np.empty(n)
    rng = np.random.RandomState(seed)
    for i in range(n):
        nb = np.flatnonzero(W[i] > 0)
        if len(nb) == 0:
            p[i] = 1.0
            continue
        zz = z[nb]
        # permutation of the ward's neighbour values (conditional permutation)
        order = np.argsort(rng.rand(n_perm, len(zz)), axis=1)
        lag_perm = zz[order].mean(axis=1)  # row-standardised equal weights
        ip = z[i] * lag_perm
        p[i] = (1 + np.sum(np.abs(ip) >= abs(local[i]))) / (n_perm + 1)
    typ = np.where((z > 0) & (lag > 0), "HH", np.where((z < 0) & (lag < 0), "LL",
                   np.where((z > 0) & (lag < 0), "HL", "LH")))
    out = pd.DataFrame({"z": z, "spatial_lag": lag, "local_i": local, "p": p, "type": typ})
    out["q_bh"] = multipletests(p, method="fdr_bh")[1]
    return out


# --------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------
def main() -> None:
    C.limit_threads()
    wards, X, y, wt, oof_all, splits = load_all()
    ward_ids = X.index.to_numpy().astype(int)
    cluster = wt.set_index("ward_no")["constituency"]
    out_zone = wt.set_index("ward_no")["outer_zone"]
    ridge_oof = ridge_oof_from_file(oof_all)
    S = {"generated_by": "reviewer_analyses/scripts/run_analyses.py",
         "head": "7166792", "inputs": {
             "n_wards": int(len(wards)), "n_features": int(X.shape[1]),
             "splits": "repeated 5-fold x 10, seed 2026 (same as results/oof_predictions.csv)",
             "target": "wqs_2013 (official 2013 Databook WQS, 0-10)"}}
    log("loaded")

    # ==============================================================================================
    # A1. Per-group target spread
    # ==============================================================================================
    tot_ss = float(np.sum((y - y.mean()) ** 2))
    rows = []
    for g, name in ((0, "core"), (1, "outer")):
        m = out_zone.reindex(ward_ids).to_numpy() == g
        yy = y[m]
        ss_within = float(np.sum((yy - yy.mean()) ** 2))
        res = wt.loc[wt["outer_zone"] == g, "residual"].to_numpy()
        rows.append({"group": name, "n": int(m.sum()), "mean_wqs": float(yy.mean()),
                     "sd_wqs": float(yy.std(ddof=1)), "var_wqs": float(yy.var(ddof=1)),
                     "within_group_ss": ss_within, "share_of_total_ss": ss_within / tot_ss,
                     "residual_mean": float(res.mean()), "residual_sd": float(res.std(ddof=1)),
                     "residual_rmse": float(np.sqrt(np.mean(res ** 2)))})
    a1 = pd.DataFrame(rows)
    within_ss = float(a1["within_group_ss"].sum())
    a1_summary = {
        "overall_mean_wqs": float(y.mean()), "overall_sd_wqs": float(y.std(ddof=1)),
        "total_ss": tot_ss, "within_ss": within_ss, "between_ss": tot_ss - within_ss,
        "within_group_variance_share": within_ss / tot_ss,
        "between_group_variance_share": 1.0 - within_ss / tot_ss,
        "groups": rows,
        "headline_within_group_skill": {
            "core": {"r2_around_group_mean": V.within_group_skill(ridge_oof, out_zone)["0"]["r2_around_group_mean"],
                     "spearman": V.within_group_skill(ridge_oof, out_zone)["0"]["spearman"]},
            "outer": {"r2_around_group_mean": V.within_group_skill(ridge_oof, out_zone)["1"]["r2_around_group_mean"],
                      "spearman": V.within_group_skill(ridge_oof, out_zone)["1"]["spearman"]}},
    }
    write_csv(a1, "a1_group_spread.csv")
    S["A1_group_spread"] = a1_summary
    log("A1 done")

    # ==============================================================================================
    # A2. Coverage of the 80% CV+ intervals by predicted-score bin and by leverage
    # ==============================================================================================
    cv = V.read_result_csv(RES.parents[1] / "results" / "cvplus_intervals.csv")
    wt = wt.copy()
    wt["covered_shown"] = ((wt["wqs_2013"] >= wt["pi80_lo"]) & (wt["wqs_2013"] <= wt["pi80_hi"])).astype(int)
    wt["width_shown"] = wt["pi80_hi"] - wt["pi80_lo"]
    wt["pred_q5"] = pd.qcut(wt["pred_oof"], 5, labels=[f"P{k}" for k in range(1, 6)])
    wt["pred_q10"] = pd.qcut(wt["pred_oof"], 10, labels=[f"D{k}" for k in range(1, 11)])
    cv = cv.merge(wt[["ward_no", "pred_q5", "pred_q10", "outer_zone"]], on="ward_no", how="left", validate="many_to_one")

    def cov_table(col):
        r = []
        for b, g in wt.groupby(col, observed=True):
            c = cv[cv[col] == b]
            r.append({"pred_bin": str(b), "n_wards": int(len(g)),
                      "pred_min": float(g["pred_oof"].min()), "pred_max": float(g["pred_oof"].max()),
                      "coverage_shown_intervals": float(g["covered_shown"].mean()),
                      "mean_width_shown": float(g["width_shown"].mean()),
                      "n_ward_repeats": int(len(c)),
                      "coverage_all_repeats": float(c["covered"].mean()),
                      "mean_width_all_repeats": float(c["width"].mean())})
        return pd.DataFrame(r)

    a2q = cov_table("pred_q5")
    a2d = cov_table("pred_q10")
    write_csv(a2q, "a2_coverage_by_predicted_quintile.csv")
    write_csv(a2d, "a2_coverage_by_predicted_decile.csv")

    # leverage of the ridge fit (hat diagonal with the final alpha) and distance from feature mean
    Xz = (X - X.mean()) / X.std(ddof=0)
    Z = Xz.to_numpy(float)
    alpha = float(json.loads((ROOT / "models" / "model_card.json").read_text(encoding="utf-8"))["alpha"])
    inv = np.linalg.inv(Z.T @ Z + alpha * np.eye(Z.shape[1]))
    lev = np.einsum("ij,jk,ik->i", Z, inv, Z)
    dist = np.sqrt(np.mean(Z ** 2, axis=1))
    wt["leverage"] = lev
    wt["dist_from_mean"] = dist
    wt["lev_q4"] = pd.qcut(wt["leverage"], 4, labels=["L1_lowest", "L2", "L3", "L4_highest"])
    wt["dist_q4"] = pd.qcut(wt["dist_from_mean"], 4, labels=["T1_lowest", "T2", "T3", "T4_highest"])
    for b in ("lev_q4", "dist_q4"):
        cv = cv.merge(wt[["ward_no", b]], on="ward_no", how="left", validate="many_to_one")

    def lev_table(col):
        r = []
        for b, g in wt.groupby(col, observed=True):
            c = cv[cv[col] == b]
            r.append({"bin": str(b), "n_wards": int(len(g)),
                      "leverage_min": float(g["leverage"].min()), "leverage_max": float(g["leverage"].max()),
                      "distance_min": float(g["dist_from_mean"].min()), "distance_max": float(g["dist_from_mean"].max()),
                      "coverage_shown_intervals": float(g["covered_shown"].mean()),
                      "mean_width_shown": float(g["width_shown"].mean()),
                      "coverage_all_repeats": float(c["covered"].mean()),
                      "mean_width_all_repeats": float(c["width"].mean())})
        return pd.DataFrame(r)

    a2lev = lev_table("lev_q4")
    a2dist = lev_table("dist_q4")
    write_csv(a2lev, "a2_coverage_by_leverage_quartile.csv")
    write_csv(a2dist, "a2_coverage_by_distance_quartile.csv")
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    S["A2_coverage_by_prediction"] = {
        "note": "shown intervals = ward_table.csv pi80_lo/hi (CV+ bounds averaged over repeats); all-repeat = the 10 x 5 nested CV+ rows of results/cvplus_intervals.csv",
        "overall_shown_coverage": float(wt["covered_shown"].mean()),
        "overall_shown_width": float(wt["width_shown"].mean()),
        "overall_all_repeat_coverage": float(cv["covered"].mean()),
        "overall_all_repeat_width": float(cv["width"].mean()),
        "by_predicted_quintile": a2q.to_dict(orient="records"),
        "by_predicted_decile": a2d.to_dict(orient="records"),
        "by_outcome_quintile_existing": metrics["intervals"]["conditional_coverage"]["by_observed_quintile"],
        "by_leverage_quartile": a2lev.to_dict(orient="records"),
        "by_distance_quartile": a2dist.to_dict(orient="records"),
        "leverage_definition": f"hat diagonal of the final ridge fit (alpha {alpha:.6f}) on standardised features; distance = root mean square of standardised feature values",
        "spearman_leverage_vs_distance": float(stats.spearmanr(lev, dist).statistic),
        "spearman_leverage_vs_pred_oof": float(stats.spearmanr(lev, wt["pred_oof"]).statistic),
        "spearman_leverage_vs_abs_residual": float(stats.spearmanr(lev, np.abs(wt["residual"])).statistic),
        "spearman_leverage_vs_covered_shown": float(stats.spearmanr(lev, wt["covered_shown"]).statistic),
        "leverage_range": [float(lev.min()), float(lev.max())],
    }
    write_csv(wt, "a2_ward_bins_leverage.csv")
    log("A2 done")

    # ==============================================================================================
    # A3. Validate abstention (material deficit) flags against observed component scores
    # ==============================================================================================
    diag = V.read_result_csv(RES.parents[1] / "results" / "ward_diagnostics.csv")
    mat = diag["material"].astype(str).str.lower() == "true"
    diag = diag.assign(material=mat)
    deficits = V.read_result_csv(RES.parents[1] / "results" / "ward_deficits.csv")
    no_def = str(deficits["main_deficit_domain"].iloc[0]) if False else "No material deficit identified"
    a3rows = []
    for dom_name, comp in (("Household water access", "water_2013"),
                           ("Household sanitation and drainage", "sanitation_2013")):
        flagged = set(diag.loc[(diag["domain"] == dom_name) & diag["material"], "ward_no"].astype(int))
        obs = wt.set_index("ward_no")[comp]
        f = obs.loc[sorted(flagged)]
        r = obs.loc[sorted(set(obs.index) - flagged)]
        q20 = float(obs.quantile(0.20))
        truth = set(obs.index[obs <= q20])
        tp = len(flagged & truth)
        precision = tp / len(flagged) if flagged else float("nan")
        recall = tp / len(truth) if truth else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else float("nan")
        med = float(obs.median())
        mat_half = set(obs.index[obs <= med - 0.5])
        a3rows.append({
            "domain": dom_name, "observed_component": comp, "n_wards": int(len(obs)),
            "n_flagged": int(len(flagged)), "share_flagged": len(flagged) / len(obs),
            "flagged_mean": float(f.mean()), "flagged_sd": float(f.std(ddof=1)),
            "flagged_median": float(f.median()),
            "rest_mean": float(r.mean()), "rest_sd": float(r.std(ddof=1)),
            "mean_difference_flagged_minus_rest": float(f.mean() - r.mean()),
            "mannwhitney_p": float(stats.mannwhitneyu(f, r, alternative="two-sided").pvalue),
            "city_median": med, "bottom_quintile_threshold": q20,
            "n_bottom_quintile": int(len(truth)), "tp": int(tp),
            "precision_bottom_quintile_rule": float(precision), "recall_bottom_quintile_rule": float(recall),
            "f1_bottom_quintile_rule": float(f1),
            "flagged_in_bottom_quintile": int(tp),
            "flagged_below_city_median": int((f < med).sum()),
            "flagged_material_observed_deficit_0.5_below_median": int(len(flagged & mat_half)),
            "n_observed_0.5_below_median": int(len(mat_half)),
        })
    a3 = pd.DataFrame(a3rows)
    write_csv(a3, "a3_abstention_validation.csv")
    n_any = int((deficits["n_material"].astype(int) > 0).sum()) if "n_material" in deficits.columns else None
    S["A3_abstention_validation"] = {
        "flag_rule": "ward_diagnostics.csv material = True for the domain (out-of-fold contribution sum <= -0.10 WQS points in >= 8 of 10 repeats); stability 0.80, tau 0.10",
        "observed_deficit_rule": "observed component score in the bottom quintile of that component (lowest 20%, n=40)",
        "material_observed_deficit_rule": "observed component score at least 0.50 points below the city median of that component",
        "domains": a3.to_dict(orient="records"),
        "n_wards_with_any_material_deficit": n_any,
        "n_wards_without_material_deficit": int(len(deficits) - n_any) if n_any is not None else None,
        "material_domain_counts_in_shipped_file": {k: int(v) for k, v in diag.loc[diag["material"]].groupby("domain").size().items()},
    }
    log("A3 done")

    # ==============================================================================================
    # A4. Component models: ridge on the same 105 features and folds for each component
    # ==============================================================================================
    comps = list(C.COMPONENTS)
    notes = {"water_2013": "Household water access", "environment_2013": "Living environment",
             "sanitation_2013": "Household sanitation and drainage", "mobility_2013": "Mobility",
             "amenities_2013": "Amenities"}
    rows = []
    comp_P = {}
    for comp in comps:
        yc = wt.set_index("ward_no").loc[ward_ids, comp].to_numpy(float)
        oof_c = V.run_cv("ridge", X, yc, splits, n_jobs=C.N_JOBS, seed=SEED)
        s = summarise_oof(oof_c, yc)
        rows.append({"component": comp, "label": notes[comp], "r2": s["r2"], "r2_sd": s["r2_sd"],
                     "r2_ci95_lo": s["r2_ci95"][0], "r2_ci95_hi": s["r2_ci95"][1], "rmse": s["rmse"],
                     "spearman": s["spearman"], "spearman_sd": s["spearman_sd"]})
        wc, yc2, Pc = V.oof_matrix(oof_c)
        assert np.array_equal(wc, ward_ids)
        comp_P[comp] = Pc
        log(f"A4 component {comp} r2={s['r2']:.3f}")
    a4 = pd.DataFrame(rows)
    write_csv(a4, "a4_component_models.csv")
    Pmean = np.mean(np.stack([comp_P[c] for c in comps], axis=0), axis=0)  # (R, n)
    oof_compmean = oof_from_preds(ridge_oof, ward_ids, Pmean)
    sc = summarise_oof(oof_compmean, y)
    comp_corr_with_direct = float(stats.spearmanr(Pmean.mean(axis=0), wt.set_index("ward_no").loc[ward_ids, "pred_oof"]).statistic)
    a4_pair = paired_stats(oof_compmean, ridge_oof, y, cluster)
    a4_pair["model"] = "mean_of_five_component_predictions"
    a4_pair["r2_compmean"] = sc["r2"]
    a4_pair["rmse_compmean"] = sc["rmse"]
    a4_pair["spearman_compmean"] = sc["spearman"]
    a4_pair["spearman_of_repeat_averaged_preds_with_direct_ridge"] = comp_corr_with_direct
    write_csv(pd.DataFrame([{k: v for k, v in a4_pair.items() if not isinstance(v, dict)}]),
              "a4_component_mean_vs_direct.csv")
    S["A4_component_models"] = {
        "design": "ridge (StandardScaler + RidgeCV on the same 60 alphas, tuned in each training fold) on the same 105 features and the same repeated 5-fold x 10 splits (seed 2026)",
        "components": a4.to_dict(orient="records"),
        "mean_of_five_predictions": {
            "r2": sc["r2"], "rmse": sc["rmse"], "spearman": sc["spearman"],
            "comparison_vs_direct_ridge": a4_pair,
            "delta_definition": "delta R^2 = R^2(mean of five component predictions) - R^2(direct composite ridge)",
        },
        "note_components_sum": "the official WQS is (to rounding) the equal-weight mean of the five component scores; the difference between the row mean of the five components and wqs_2013 is at most 0.006 points",
    }
    log("A4 done")

    # ==============================================================================================
    # A5. Paired Delta R^2 + TOST: ridge vs growth_ols and top learners
    # ==============================================================================================
    comparators = ["growth_ols", "et", "rf", "avg", "pls", "stack"]
    rows = []
    bench = V.read_result_csv(RES.parents[1] / "results" / "benchmark.csv")
    bench_r = bench[bench["scheme"] == "random"].set_index("model")
    for name in comparators:
        o = oof_all[(oof_all["model"] == name) & (oof_all["scheme"] == "random")].copy()
        o = o.sort_values(["repeat", "fold", "ward_no"]).reset_index(drop=True)
        if "hyperparams" not in o.columns:
            o["hyperparams"] = "{}"
        o = o[V.OOF_COLUMNS]
        ps = paired_stats(ridge_oof, o, y, cluster)   # positive = ridge better
        row = {"comparator": name, "label": M.MODEL_LABELS[name],
               "r2_ridge": float(bench_r.loc["ridge", "r2_mean"]),
               "r2_comparator": float(bench_r.loc[name, "r2_mean"]),
               "delta_r2_ridge_minus_comparator": ps["delta_r2"],
               "delta_ci95_corrected_t_lo": ps["ci95_corrected_t"][0],
               "delta_ci95_corrected_t_hi": ps["ci95_corrected_t"][1],
               "delta_ci95_cluster_lo": ps["ci95_cluster_bootstrap"][0],
               "delta_ci95_cluster_hi": ps["ci95_cluster_bootstrap"][1],
               "p_corrected": ps["p_corrected"], "n_folds": ps["n_folds"]}
        for mg in MARGINS:
            row[f"tost_p_margin_{mg:.2f}"] = ps["tost"][f"{mg:.2f}"]["p_tost"]
            row[f"equivalent_at_{mg:.2f}"] = ps["tost"][f"{mg:.2f}"]["equivalent_5pct"]
        rows.append(row)
        log(f"A5 {name} delta={ps['delta_r2']:+.3f}")
    a5 = pd.DataFrame(rows)
    write_csv(a5, "a5_paired_delta_tost.csv")
    S["A5_paired_delta_tost"] = {
        "delta_definition": "delta R^2 = R^2(ridge) - R^2(comparator); positive = ridge higher",
        "pre_chosen_margin": "none: the repository states no pre-registered equivalence margin; all three margins (0.02, 0.05, 0.10 R^2) are reported. 0.05 is the smallest margin that can be called a small but practically irrelevant difference when declared in advance; do not describe any margin as pre-registered",
        "tost_method": "two one-sided tests on the paired difference of pooled R^2 using the Nadeau-Bengio corrected standard error of the per-fold contributions (same SE as the corrected resampled t-test), df = 49",
        "ci_method": "95% interval: normal-t interval with the corrected SE; cluster-bootstrap interval resamples whole assembly constituencies (28 clusters, 2000 draws) with predictions held fixed",
        "comparisons": a5.to_dict(orient="records"),
    }
    log("A5 done")

    # ==============================================================================================
    # A6. Within-group CIs: bootstrap for core and outer R^2 and Spearman
    # ==============================================================================================
    rows = []
    _, _, P_ridge = V.oof_matrix(ridge_oof)
    for g, name in ((0, "core"), (1, "outer")):
        m = out_zone.reindex(ward_ids).to_numpy() == g
        idx = np.flatnonzero(m)
        yg, Pg = y[idx], P_ridge[:, idx]
        R = Pg.shape[0]

        def stat(sub_idx):
            yb = y[idx][sub_idx]
            Pb = Pg[:, sub_idx]
            r2v = np.mean([1 - np.sum((yb - Pb[r]) ** 2) / np.sum((yb - yb.mean()) ** 2) for r in range(R)])
            rh = [spear(yb, Pb[r]) for r in range(R)]
            return float(r2v), float(np.nanmean(rh))

        point_r2, point_rho = stat(np.arange(len(idx)))
        rng = np.random.RandomState(SEED)
        br = np.empty(N_BOOT); bs = np.empty(N_BOOT)
        for b in range(N_BOOT):
            pick = rng.randint(0, len(idx), len(idx))
            br[b], bs[b] = stat(pick)
        cl = cluster.reindex(ward_ids[idx])
        cl_names = np.array(sorted(cl.unique(), key=str))
        members = [np.flatnonzero(cl.to_numpy() == c) for c in cl_names]
        cr = np.empty(N_BOOT); cs = np.empty(N_BOOT)
        for b in range(N_BOOT):
            pick = np.concatenate([members[k] for k in rng.randint(0, len(members), len(members))])
            cr[b], cs[b] = stat(pick)
        rows.append({"group": name, "n": int(len(idx)), "r2_around_group_mean": point_r2,
                     "r2_ward_boot_lo": float(np.percentile(br, 2.5)), "r2_ward_boot_hi": float(np.percentile(br, 97.5)),
                     "r2_cluster_boot_lo": float(np.percentile(cr, 2.5)), "r2_cluster_boot_hi": float(np.percentile(cr, 97.5)),
                     "spearman": point_rho,
                     "spearman_ward_boot_lo": float(np.nanpercentile(bs, 2.5)), "spearman_ward_boot_hi": float(np.nanpercentile(bs, 97.5)),
                     "spearman_cluster_boot_lo": float(np.nanpercentile(cs, 2.5)), "spearman_cluster_boot_hi": float(np.nanpercentile(cs, 97.5))})
    a6 = pd.DataFrame(rows)
    write_csv(a6, "a6_within_group_ci.csv")
    S["A6_within_group_ci"] = {
        "definition": "per repeat R^2 = 1 - SSE / SS around the group's own observed mean (raw out-of-fold predictions); Spearman within the group; averaged over the 10 repeats; 2000 bootstrap resamples",
        "ward_bootstrap": "resamples wards within the group with replacement",
        "cluster_bootstrap": "resamples assembly constituencies that have wards in the group, whole clusters",
        "groups": a6.to_dict(orient="records"),
    }
    log("A6 done")

    # ==============================================================================================
    # A7. Spatial residual diagnostics: Moran's I and LISA
    # ==============================================================================================
    W, W_info = build_weights(ward_ids)
    wt_ord = wt.set_index("ward_no").loc[ward_ids]
    resid = wt_ord["residual"].to_numpy(float)
    pred = wt_ord["pred_oof"].to_numpy(float)
    I_res = morans_i(resid, W)
    I_y = morans_i(y, W)
    I_pred = morans_i(pred, W)
    lisa_res = lisa(resid, W)
    lisa_res.insert(0, "ward_no", ward_ids)
    lisa_res["ward_name"] = wt_ord["ward_name"].to_numpy()
    write_csv(lisa_res, "a7_lisa_residuals.csv")
    sig = lisa_res["p"] < 0.05
    sigq = lisa_res["q_bh"] < 0.05
    counts = {t: int(((lisa_res["type"] == t) & sig).sum()) for t in ("HH", "LL", "HL", "LH")}
    countsq = {t: int(((lisa_res["type"] == t) & sigq).sum()) for t in ("HH", "LL", "HL", "LH")}
    a7 = pd.DataFrame([
        {"variable": "out_of_fold_residual", **I_res, "mean": float(resid.mean()), "sd": float(resid.std(ddof=1))},
        {"variable": "target_wqs_2013", **I_y, "mean": float(y.mean()), "sd": float(y.std(ddof=1))},
        {"variable": "prediction_pred_oof", **I_pred, "mean": float(pred.mean()), "sd": float(pred.std(ddof=1))},
    ])
    write_csv(a7, "a7_moran.csv")
    S["A7_spatial_residuals"] = {
        "weights": W_info,
        "morans_i": a7.to_dict(orient="records"),
        "moran_method": "row-standardised queen contiguity; I = z'Wz / z'z with z = x - mean; two-sided permutation p over 999 permutations of the values",
        "lisa": {
            "definition": "local Moran I_i = z_i * sum_j w_ij z_j; cluster type from the signs of z_i and its spatial lag; p from 999 conditional permutations of each ward's neighbour values (two-sided); 0.05 level",
            "counts_p_lt_0.05": counts, "total_significant_p_lt_0.05": int(sig.sum()),
            "counts_q_bh_lt_0.05": countsq, "total_significant_q_bh_lt_0.05": int(sigq.sum()),
            "all_type_counts": {t: int((lisa_res["type"] == t).sum()) for t in ("HH", "LL", "HL", "LH")},
            "hh_wards": lisa_res.loc[sig & (lisa_res["type"] == "HH"), "ward_no"].tolist(),
            "ll_wards": lisa_res.loc[sig & (lisa_res["type"] == "LL"), "ward_no"].tolist(),
        },
        "residual_definition": "wqs_2013 - pred_oof from results/ward_table.csv (repeat-averaged out-of-fold ridge prediction)",
    }
    log("A7 done")

    # ==============================================================================================
    # A8. Leakage experiment: effect sizes, overlapping seeds, best-of-twelve vs disjoint remainder
    # ==============================================================================================
    lk = json.loads((ROOT / "results" / "leakage_demo.json").read_text(encoding="utf-8"))
    hold = V.read_result_csv(RES.parents[1] / "results" / "leakage_demo_holdouts.csv")

    def fmt_p(p):
        p = float(p)
        return "< 1e-15" if p < 1e-15 else f"{p:.3g}"

    rows = []
    for model in ("et_draft", "ridge"):
        for a, b in (("earlier_design", "none"), ("in_fold", "none"), ("earlier_design", "in_fold")):
            d = lk["a_holdouts"]["paired"][model][f"{a}_minus_{b}"]
            rows.append({"model": model, "comparison": f"{a} minus {b}", "n_seeds": d["n"],
                         "mean_diff_r2": d["mean"], "median_diff_r2": d["median"],
                         "q25": d["q25"], "q75": d["q75"], "frac_seeds_positive": d["frac_seeds_positive"],
                         "wilcoxon_p_reported": fmt_p(d["wilcoxon_p"]),
                         "wilcoxon_p_numeric": float(d["wilcoxon_p"])})
    a8eff = pd.DataFrame(rows)
    write_csv(a8eff, "a8_leakage_effects.csv")
    # condition distributions for the figure / table
    cond_tab = []
    for model in ("et_draft", "ridge"):
        for cond in ("earlier_design", "in_fold", "none"):
            s = hold[(hold["seed"] == hold["seed"]) & (hold["model"] == model) & (hold["condition"] == cond)]["test_r2"]
            t = lk["a_holdouts"]["test_r2"][model][cond]
            cond_tab.append({"model": model, "condition": cond, "n_seeds": len(s),
                             "mean_test_r2": float(s.mean()), "sd_test_r2": float(s.std(ddof=1)),
                             "median_test_r2": float(s.median()), "q25": float(s.quantile(0.25)),
                             "q75": float(s.quantile(0.75)), "p05": float(s.quantile(0.05)),
                             "p95": float(s.quantile(0.95)), "json_median": t["median"]})
    a8cond = pd.DataFrame(cond_tab)
    write_csv(a8cond, "a8_leakage_conditions.csv")

    # best-of-twelve: each of the 50 CV folds is one reported split
    rand = oof_all[oof_all["scheme"] == "random"].copy()
    models = list(M.MODEL_NAMES)
    # per model pooled repeated-CV R^2 and mean fold R^2 (recomputed from results/oof_predictions.csv)
    pooled_cv, mean_fold = {}, {}
    for name in models:
        o = rand[rand["model"] == name]
        w, yy, Pm = V.oof_matrix(o)
        pooled_cv[name] = float(np.mean([r2(yy, Pm[i]) for i in range(Pm.shape[0])]))
        fs = V.fold_scores(o)
        mean_fold[name] = float(fs["r2"].mean())
    fold_rows = []
    widx = {int(w): j for j, w in enumerate(ward_ids)}
    for r in sorted(rand["repeat"].unique()):
        rr = rand[rand["repeat"] == r]
        for f in sorted(rr["fold"].unique()):
            ff = rr[rr["fold"] == f]
            test_rows = ff[ff["model"] == "ridge"]
            test_wards = set(test_rows["ward_no"].astype(int))
            score = {}
            for name in models:
                g = ff[ff["model"] == name]
                score[name] = r2(g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float))
            winner = max(score, key=score.get)
            # disjoint remainder: wards of the same repeat that are not in this test fold
            rem_rows = rr[(rr["model"] == winner) & (~rr["ward_no"].astype(int).isin(test_wards))]
            rem_r2 = r2(rem_rows["y_true"].to_numpy(float), rem_rows["y_pred"].to_numpy(float))
            rem_ridge = rr[(rr["model"] == "ridge") & (~rr["ward_no"].astype(int).isin(test_wards))]
            fold_rows.append({"repeat": int(r), "fold": int(f), "n_test": int(len(test_wards)),
                              "n_remainder": int(len(rem_rows)), "winner": winner,
                              "best_r2_on_split": float(score[winner]),
                              "winner_mean_fold_r2": mean_fold[winner],
                              "winner_pooled_cv_r2": pooled_cv[winner],
                              "winner_r2_disjoint_remainder": float(rem_r2),
                              "optimism_vs_mean_fold": float(score[winner] - mean_fold[winner]),
                              "optimism_vs_pooled_cv": float(score[winner] - pooled_cv[winner]),
                              "best_minus_remainder": float(score[winner] - rem_r2),
                              "remainder_minus_mean_fold": float(rem_r2 - mean_fold[winner]),
                              "ridge_r2_on_split": float(score["ridge"]),
                              "ridge_r2_disjoint_remainder": float(r2(rem_ridge["y_true"], rem_ridge["y_pred"])),
                              "best_minus_ridge_same_split": float(score[winner] - score["ridge"])})
    a8best = pd.DataFrame(fold_rows)
    write_csv(a8best, "a8_best_of_twelve_splits.csv")

    def desc(v):
        v = np.asarray(v, float)
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "median": float(np.median(v)),
                "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)),
                "min": float(v.min()), "max": float(v.max()),
                "frac_positive": float((v > 0).mean())}

    S["A8_leakage"] = {
        "effect_sizes_holdout": a8eff.to_dict(orient="records"),
        "condition_distributions_100_seeds": a8cond.to_dict(orient="records"),
        "seed_overlap": {
            "statement": "each of the 100 hold-outs holds out 33 of the 198 wards with a different shuffle seed; the held-out sets overlap heavily, so the 100 scores are not independent and the Wilcoxon p-values below the 1e-15 floor must be read as descriptive only",
            "n_wards": 198, "n_held_out_per_seed": 33, "n_seeds": 100,
            "expected_ward_appearances_among_100_holdouts_each": float(100 * 33 / 198),
            "p_reported_as": "values below 1e-15 are reported as '< 1e-15'",
        },
        "best_of_twelve": {
            "design": "each of the 50 folds of the 10 x 5 repeated CV is treated as one single reported train/test split (~158 train / ~40 test wards); the best of 12 models on that split is the number one would report after choosing the model on that split",
            "definition": "optimism = best fold R^2 on the split minus (a) the winner's own repeated-CV value (mean fold R^2 over all 50 folds; and pooled repeated-CV R^2) and (b) the winner's R^2 on the disjoint remainder of the same repeat (the other ~158 wards, each predicted out-of-fold in the other four folds of the repeat)",
            "n_splits": int(len(a8best)),
            "best_r2_on_split": desc(a8best["best_r2_on_split"]),
            "winner_r2_disjoint_remainder": desc(a8best["winner_r2_disjoint_remainder"]),
            "optimism_vs_winner_mean_fold_r2": desc(a8best["optimism_vs_mean_fold"]),
            "optimism_vs_winner_pooled_cv_r2": desc(a8best["optimism_vs_pooled_cv"]),
            "best_minus_remainder": desc(a8best["best_minus_remainder"]),
            "remainder_minus_winner_mean_fold": desc(a8best["remainder_minus_mean_fold"]),
            "winner_counts": {k: int(v) for k, v in a8best["winner"].value_counts().sort_index().items()},
            "best_minus_final_model_same_split": desc(a8best["best_minus_ridge_same_split"]),
            "mean_fold_r2_by_model": mean_fold, "pooled_cv_r2_by_model": pooled_cv,
        },
        "validation_split_leak": lk["a_holdouts"].get("validation_split_leak", {}),
    }
    log("A8 done")

    # ==============================================================================================
    # B1. Core/outer dummy + ridge; separate core-only and outer-only ridge models
    # ==============================================================================================
    Xco = X.copy()
    Xco["outer_zone"] = out_zone.reindex(ward_ids).to_numpy(float)
    oof_co = V.run_cv("ridge", Xco, y, splits, n_jobs=C.N_JOBS, seed=SEED)
    b1_pair = paired_stats(oof_co, ridge_oof, y, cluster)
    b1_pair_s = summarise_oof(oof_co, y)
    rows = []
    for g, name in ((0, "core"), (1, "outer")):
        m = out_zone.reindex(ward_ids).to_numpy() == g
        idx = np.flatnonzero(m)
        splits_g = V.repeated_kfold(len(idx), C.N_SPLITS, C.N_REPEATS, SEED)
        oof_g = V.run_cv("ridge", X.iloc[idx], y[idx], splits_g, n_jobs=C.N_JOBS, seed=SEED)
        s = summarise_oof(oof_g, y[idx])
        rows.append({"group": name, "n": int(len(idx)), "r2": s["r2"], "r2_sd": s["r2_sd"],
                     "r2_ci95_lo": s["r2_ci95"][0], "r2_ci95_hi": s["r2_ci95"][1],
                     "rmse": s["rmse"], "mae": s["mae"], "spearman": s["spearman"],
                     "spearman_sd": s["spearman_sd"]})
    b1_sep = pd.DataFrame(rows)
    write_csv(b1_sep, "b1_separate_group_models.csv")
    S["B1_core_outer"] = {
        "ridge_plus_outer_dummy": {
            "r2": b1_pair_s["r2"], "rmse": b1_pair_s["rmse"], "spearman": b1_pair_s["spearman"],
            "comparison_vs_105_feature_ridge": b1_pair,
            "delta_definition": "delta R^2 = R^2(ridge + outer_zone dummy) - R^2(ridge, 105 features)",
        },
        "separate_models": {
            "design": "ridge on the same 105 features, fitted and evaluated by repeated 5-fold x 10 CV (seed 2026) within core wards only (n=132) and within outer wards only (n=66)",
            "groups": b1_sep.to_dict(orient="records"),
        },
    }
    log("B1 done")

    # ==============================================================================================
    # B2. Spatial comparators
    # ==============================================================================================
    nbr_cols = {f"nbr_{c}": W @ X[c].to_numpy(float) for c in X.columns}
    Xnbr = pd.concat([X, pd.DataFrame(nbr_cols, index=X.index)], axis=1)
    oof_nbr = V.run_cv("ridge", Xnbr, y, splits, n_jobs=C.N_JOBS, seed=SEED)
    b2_nbr = paired_stats(oof_nbr, ridge_oof, y, cluster)
    b2_nbr_s = summarise_oof(oof_nbr, y)
    # leave-one-constituency-out
    cons = wt.set_index("ward_no").loc[ward_ids, "constituency"]
    groups_c = cons.to_numpy()
    splits_lco = [(0, j, tr, te) for j, (tr, te) in enumerate(
        LeaveOneGroupOut().split(np.arange(len(y)), groups=groups_c))]
    oof_lco = V.run_cv("ridge", X, y, splits_lco, n_jobs=C.N_JOBS, seed=SEED)
    b2_lco = summarise_oof(oof_lco, y)
    b2_lco["n_folds"] = int(len(splits_lco))
    b2_lco["n_constituencies"] = int(cons.nunique())
    lozo = metrics["lozo"]
    S["B2_spatial"] = {
        "neighbour_features": {
            "design": "ridge on the 105 features plus their row-standardised queen-contiguity neighbour averages (105 extra columns, 210 total); same folds",
            "r2": b2_nbr_s["r2"], "r2_sd": b2_nbr_s["r2_sd"], "r2_ci95": b2_nbr_s["r2_ci95"],
            "rmse": b2_nbr_s["rmse"], "spearman": b2_nbr_s["spearman"],
            "comparison_vs_ridge": b2_nbr,
            "delta_definition": "delta R^2 = R^2(ridge + neighbour features) - R^2(ridge, 105 features)",
        },
        "spatial_lag_or_error_model": {
            "done": False,
            "reason": "no spatial econometrics package is installed in the pinned environment (libpysal, esda, spreg and geopandas are absent); adding a dependency was out of scope. The neighbour-feature ridge above is a reduced-form spatial comparator; a spatial lag or error model remains open.",
        },
        "leave_constituency_out": {
            **b2_lco,
            "lozo_ridge_r2": lozo["r2_mean"], "lozo_ridge_ci95": lozo["r2_ci95"],
            "lozo_rmse": lozo["rmse"], "lozo_spearman": lozo["spearman"],
            "note": "leave-one-constituency-out has 28 folds (one per assembly constituency); LOZO has 8 folds (one per BBMP zone)",
        },
    }
    write_csv(pd.DataFrame([{"scheme": "random_cv_ridge", "r2": float(bench_r.loc["ridge", "r2_mean"]),
                             "r2_lo": float(bench_r.loc["ridge", "r2_ci95_lo"]), "r2_hi": float(bench_r.loc["ridge", "r2_ci95_hi"]),
                             "rmse": float(bench_r.loc["ridge", "rmse"]), "spearman": float(bench_r.loc["ridge", "spearman"]),
                             "n_folds": 50},
                            {"scheme": "neighbour_features_ridge", "r2": b2_nbr_s["r2"], "r2_lo": b2_nbr_s["r2_ci95"][0],
                             "r2_hi": b2_nbr_s["r2_ci95"][1], "rmse": b2_nbr_s["rmse"], "spearman": b2_nbr_s["spearman"], "n_folds": 50},
                            {"scheme": "lozo_ridge", "r2": lozo["r2_mean"], "r2_lo": lozo["r2_ci95"][0],
                             "r2_hi": lozo["r2_ci95"][1], "rmse": lozo["rmse"], "spearman": lozo["spearman"], "n_folds": 8},
                            {"scheme": "leave_constituency_out_ridge", "r2": b2_lco["r2"], "r2_lo": b2_lco["r2_ci95"][0],
                             "r2_hi": b2_lco["r2_ci95"][1], "rmse": b2_lco["rmse"], "spearman": b2_lco["spearman"], "n_folds": 28}]),
              "b2_spatial_cv.csv")
    log("B2 done")

    # ==============================================================================================
    # B3. Post-2013 predictors
    # ==============================================================================================
    fd = load_feature_dictionary()
    post_mask = fd["source"].str.contains("BBMP inventory", regex=False) | fd["source"].str.contains("BBMP SWM 2019", regex=False)
    post = fd.loc[post_mask, ["feature", "label", "source", "period", "domain"]].copy()
    post["reason"] = np.where(post["source"].str.contains("BBMP SWM 2019", regex=False),
                              "solid-waste table dated 1 January 2019",
                              "undated BBMP inventory, after 2013")
    write_csv(post, "b3_post_2013_features.csv")
    post_cols = post["feature"].tolist()
    Xpre = X.drop(columns=post_cols)
    oof_pre = V.run_cv("ridge", Xpre, y, splits, n_jobs=C.N_JOBS, seed=SEED)
    b3 = paired_stats(oof_pre, ridge_oof, y, cluster)
    b3_s = summarise_oof(oof_pre, y)
    S["B3_post_2013"] = {
        "rule": "features whose dictionary source is 'BBMP inventory' (undated, after 2013) or 'BBMP SWM 2019' (1 January 2019); includes Census-based rates whose numerator or denominator uses those inventories (e.g. log_density uses ward area)",
        "n_post_2013_features": int(len(post_cols)),
        "features": post.to_dict(orient="records"),
        "n_remaining_features": int(Xpre.shape[1]),
        "census_only_ridge": {"r2": b3_s["r2"], "r2_sd": b3_s["r2_sd"], "r2_ci95": b3_s["r2_ci95"],
                              "rmse": b3_s["rmse"], "spearman": b3_s["spearman"]},
        "comparison_vs_full_ridge": b3,
        "delta_definition": "delta R^2 = R^2(ridge without post-2013 features) - R^2(ridge, all 105 features)",
    }
    write_csv(pd.DataFrame([{"model": "ridge_105_features", "r2_mean": float(bench_r.loc["ridge", "r2_mean"]),
                             "r2_lo": float(bench_r.loc["ridge", "r2_ci95_lo"]), "r2_hi": float(bench_r.loc["ridge", "r2_ci95_hi"]),
                             "rmse": float(bench_r.loc["ridge", "rmse"]), "n_features": 105},
                            {"model": "ridge_without_post_2013", "r2_mean": b3_s["r2"], "r2_lo": b3_s["r2_ci95"][0],
                             "r2_hi": b3_s["r2_ci95"][1], "rmse": b3_s["rmse"], "n_features": int(Xpre.shape[1])}]),
              "b3_post_2013_result.csv")
    log("B3 done")

    # ==============================================================================================
    # B4. Baseline selection: how growth_ols was chosen; in-fold selection
    # ==============================================================================================
    r_all = np.array([float(np.corrcoef(X[c].to_numpy(float), y)[0, 1]) for c in X.columns])
    r2_all = r_all ** 2
    order = np.argsort(-r2_all)
    top = [{"feature": X.columns[j], "pearson_r": float(r_all[j]), "r2_single_feature_all_wards": float(r2_all[j])}
           for j in order[:5]]
    gpos = list(X.columns).index("log_pop_growth")
    b4_rank = {"feature": "log_pop_growth", "pearson_r": float(r_all[gpos]),
               "r2_single_feature_all_wards": float(r2_all[gpos]),
               "rank_among_105_single_feature_models": int(np.where(order == gpos)[0][0]) + 1}
    # in-fold selection: pick the single feature with the largest |corr| on the training wards only
    rows = []
    for r, f, tr, te in splits:
        Xtr = X.iloc[tr].to_numpy(float)
        ytr = y[tr]
        corr = np.array([float(np.corrcoef(Xtr[:, j], ytr)[0, 1]) for j in range(Xtr.shape[1])])
        j = int(np.nanargmax(np.abs(corr)))
        feat = X.columns[j]
        m = M.make_model("growth_ols")  # placeholder for type; fit plain OLS manually
        beta = np.polyfit(Xtr[:, j], ytr, 1)
        pred = beta[0] * X.iloc[te, j].to_numpy(float) + beta[1]
        for wno, yt, yp in zip(X.index[te].to_numpy(int), y[te], pred):
            rows.append({"ward_no": int(wno), "repeat": int(r), "fold": int(f), "y_true": float(yt),
                         "y_pred": float(yp), "hyperparams": json.dumps({"selected_feature": feat})})
    oof_sel = pd.DataFrame(rows)[V.OOF_COLUMNS].sort_values(["repeat", "fold", "ward_no"]).reset_index(drop=True)
    b4_sel_s = summarise_oof(oof_sel, y)
    picks = pd.Series([json.loads(h)["selected_feature"] for h in oof_sel.groupby(["repeat", "fold"])["hyperparams"].first()])
    pick_counts = {k: int(v) for k, v in picks.value_counts().head(10).items()}
    S["B4_baseline_selection"] = {
        "how_growth_ols_was_chosen": "growth_ols is ColumnOLS('log_pop_growth'): OLS on one named column, log population growth 2001-2011. It is pre-declared in src/wardq/models.py (MODEL_NAMES and BASELINES) together with the null and core/outer baselines; the code and docs describe no search over candidate variables on the 198 wards.",
        "was_log_pop_growth_the_best_single_predictor_on_all_198_wards": False,
        "single_feature_ranking_all_wards": {"top5": top, "log_pop_growth": b4_rank,
                                             "note": "R^2 of a one-feature OLS with intercept on all 198 wards equals the squared Pearson correlation; this ranking is in-sample and only shows whether growth was the strongest univariate choice"},
        "in_fold_selection": {
            "design": "inside each of the 50 training folds, pick the single feature with the largest |Pearson r| with the training target only, fit OLS on it, predict the test wards",
            "corrected_baseline_r2": b4_sel_s["r2"], "r2_sd": b4_sel_s["r2_sd"],
            "r2_ci95": b4_sel_s["r2_ci95"], "rmse": b4_sel_s["rmse"],
            "spearman": b4_sel_s["spearman"],
            "n_folds_log_pop_growth_selected": int((picks == "log_pop_growth").sum()),
            "n_folds": int(len(picks)),
            "top_selected_features": pick_counts,
            "fixed_growth_ols_r2": float(bench_r.loc["growth_ols", "r2_mean"]),
        },
    }
    log("B4 done")

    # ==============================================================================================
    # B5. Abstention sensitivity: vary tau and the stability rule
    # ==============================================================================================
    dict_df = load_feature_dictionary()
    oofc = E.oof_contributions(X, y, splits)
    groups = E.diagnostic_groups(dict_df, oofc.features)
    ddir = dict_df.set_index("feature").loc[oofc.features]
    direction = ddir["direction"].to_numpy(int)
    gnames, gkinds, Sarr = E.group_contributions(oofc, groups, direction)  # (R, n, G)
    service = np.array([k == "service" for k in gkinds])
    R = Sarr.shape[0]
    base_material = ((Sarr <= -TAU).sum(axis=0) >= E.min_repeats(R, C.STABILITY)) & service[None, :]
    diag_check = diag[diag["kind"] == "service"].pivot(index="ward_no", columns="domain", values="material")
    # compare with the shipped material flags on service domains
    shipped = np.zeros_like(base_material)
    for k, g in enumerate(gnames):
        if g in diag_check.columns:
            shipped[:, k] = diag_check.reindex(ward_ids)[g].astype(bool).to_numpy()
    match_shipped = bool(np.array_equal(base_material[:, service], shipped[:, service]))
    rows = []
    taus = (0.05, 0.10, 0.15, 0.20)
    kmins = (5, 6, 7, 8, 9, 10)
    svc_g = [g for g, k in zip(gnames, gkinds) if k == "service"]

    def counts_for(mat):
        n_mat = mat.sum(axis=1)
        return {"flagged_wards": int((n_mat > 0).sum()), "abstain_wards": int((n_mat == 0).sum()),
                "total_ward_domain_flags": int(mat.sum()),
                "mean_material_domains_per_ward": float(n_mat.mean()),
                "water_flags": int(mat[:, svc_g.index("Household water access")].sum())
                if "Household water access" in svc_g else None,
                "sanitation_flags": int(mat[:, svc_g.index("Household sanitation and drainage")].sum())
                if "Household sanitation and drainage" in svc_g else None}

    for tau in taus:
        for kmin in kmins:
            mat = ((Sarr <= -tau).sum(axis=0) >= kmin) & service[None, :]
            c = counts_for(mat)
            c.update({"tau": tau, "k_min_of_10": kmin, "stability": kmin / R,
                      "ward_flag_status_changed_vs_base": int(((mat.sum(1) > 0) != (base_material.sum(1) > 0)).sum()),
                      "ward_domain_cells_changed_vs_base": int(np.sum(mat != base_material)),
                      "is_shipped_rule": bool(tau == TAU and kmin == E.min_repeats(R, C.STABILITY))})
            rows.append(c)
    b5 = pd.DataFrame(rows)
    write_csv(b5, "b5_abstention_sensitivity.csv")
    S["B5_abstention_sensitivity"] = {
        "rule": "service domain is a material deficit when its signed out-of-fold contribution sum is <= -tau in >= k_min of the 10 CV repeats; shipped rule is tau=0.10, k_min=8 (stability 0.80)",
        "recomputed_shipped_material_flags_match_shipped_file": match_shipped,
        "n_wards": int(len(ward_ids)),
        "rows": b5.to_dict(orient="records"),
    }
    log("B5 done")

    # ==============================================================================================
    # B6. Interval comparators: split conformal and Normal +/- 1.28 RMSE (nested, same outer folds)
    # ==============================================================================================
    def interval_fold(split, Xdf, yv, seed_base):
        r, f, tr, te = split
        Xtr, ytr = Xdf.iloc[tr], yv[tr]
        Xte, yte = Xdf.iloc[te], yv[te]
        # split conformal: 80% proper training, 20% calibration, fixed seed per fold
        rng = np.random.RandomState(seed_base + 100 * r + f)
        perm = rng.permutation(len(tr))
        n_cal = int(round(0.20 * len(tr)))
        cal = tr[perm[:n_cal]]
        prop = tr[perm[n_cal:]]
        est = M.make_model("ridge", seed=SEED).fit(Xdf.iloc[prop], yv[prop])
        res = np.abs(yv[cal] - np.ravel(est.predict(Xdf.iloc[cal])))
        k = int(math.ceil(PI_LEVEL * (len(cal) + 1)))  # ceil(0.8 x 33) = 27
        q = float(np.sort(res)[k - 1]) if k <= len(cal) else float("inf")
        pred_sc = np.ravel(est.predict(Xte))
        # Normal +/- z_{0.9} * RMSE: RMSE from an inner 5-fold CV inside the outer training wards
        inner = KFold(n_splits=5, shuffle=True, random_state=seed_base + 5000 + 100 * r + f)
        res_in = []
        for itr, ite in inner.split(np.arange(len(tr))):
            m = M.make_model("ridge", seed=SEED).fit(Xtr.iloc[itr], ytr[itr])
            res_in.append(ytr[ite] - np.ravel(m.predict(Xtr.iloc[ite])))
        rmse = float(np.sqrt(np.mean(np.concatenate(res_in) ** 2)))
        est_full = M.make_model("ridge", seed=SEED).fit(Xtr, ytr)
        pred_n = np.ravel(est_full.predict(Xte))
        z = float(stats.norm.ppf(1 - (1 - PI_LEVEL) / 2))  # 1.28155 for 80%
        return pd.DataFrame({
            "ward_no": Xdf.index[te].to_numpy(int), "repeat": r, "fold": f, "y_true": yte,
            "pred_conformal": pred_sc, "lo_conformal": pred_sc - q, "hi_conformal": pred_sc + q,
            "pred_normal": pred_n, "rmse_inner": rmse,
            "lo_normal": pred_n - z * rmse, "hi_normal": pred_n + z * rmse})

    parts = Parallel(n_jobs=C.N_JOBS)(delayed(interval_fold)(s, X, y, SEED + 90000) for s in splits)
    ints = pd.concat(parts, ignore_index=True)
    for meth in ("conformal", "normal"):
        ints[f"covered_{meth}"] = ((ints["y_true"] >= ints[f"lo_{meth}"]) & (ints["y_true"] <= ints[f"hi_{meth}"])).astype(int)
        ints[f"width_{meth}"] = ints[f"hi_{meth}"] - ints[f"lo_{meth}"]
    outcome_q = pd.qcut(wt.set_index("ward_no").loc[ward_ids, "wqs_2013"], 5,
                        labels=[f"Q{k}" for k in range(1, 6)])
    ints["outcome_q"] = pd.Series(ints["ward_no"].map(outcome_q).to_numpy(), index=ints.index)
    ints = ints.merge(wt[["ward_no", "pred_q5"]], on="ward_no", how="left")
    rows = []
    cvp = cv.copy()
    rows.append({"method": "CV+ (nested, all ward-repeats)", "coverage": float(cvp["covered"].mean()),
                 "mean_width": float(cvp["width"].mean()),
                 "coverage_Q1_lowest_outcome": float(cvp.loc[cvp["ward_no"].isin(outcome_q[outcome_q == "Q1"].index), "covered"].mean()),
                 "coverage_Q5_highest_outcome": float(cvp.loc[cvp["ward_no"].isin(outcome_q[outcome_q == "Q5"].index), "covered"].mean()),
                 "note": "results/cvplus_intervals.csv; 1980 ward-repeats"})
    rows.append({"method": "CV+ (shown in ward_table, bounds averaged over repeats)",
                 "coverage": float(wt["covered_shown"].mean()), "mean_width": float(wt["width_shown"].mean()),
                 "coverage_Q1_lowest_outcome": float(wt.loc[wt["wqs_2013"] <= wt["wqs_2013"].quantile(0.2), "covered_shown"].mean()),
                 "coverage_Q5_highest_outcome": float(wt.loc[wt["wqs_2013"] > wt["wqs_2013"].quantile(0.8), "covered_shown"].mean()),
                 "note": "198 wards"})
    for meth, label in (("conformal", "Split conformal (80/20 split of each outer training set)"),
                        ("normal", "Normal: prediction +/- 1.2816 x inner-CV RMSE")):
        rows.append({"method": label, "coverage": float(ints[f"covered_{meth}"].mean()),
                     "mean_width": float(ints[f"width_{meth}"].mean()),
                     "coverage_Q1_lowest_outcome": float(ints.loc[ints["outcome_q"] == "Q1", f"covered_{meth}"].mean()),
                     "coverage_Q5_highest_outcome": float(ints.loc[ints["outcome_q"] == "Q5", f"covered_{meth}"].mean()),
                     "note": "1980 ward-repeats over the same 50 outer folds; nested and honest"})
    b6 = pd.DataFrame(rows)
    write_csv(b6, "b6_interval_comparators.csv")
    write_csv(ints, "b6_interval_rows.csv")
    S["B6_intervals"] = {
        "level": PI_LEVEL,
        "methods": b6.to_dict(orient="records"),
        "conformal_design": "inside each outer training set (158 wards), 20% (32 wards) are held out as a calibration set by a fixed seed; ridge is fitted on the other 126 wards; the interval half-width is the ceil(0.8 x 33)=27th smallest absolute calibration residual; that model predicts the outer test wards",
        "normal_design": "inside each outer training set, RMSE comes from an inner 5-fold CV; ridge is then fitted on all 158 training wards; the interval is prediction +/- 1.2816 x RMSE (the 90th percentile of a normal distribution, giving 80% central coverage)",
        "cvplus_guarantee_note": "CV+ guarantee is worst case about 1 - 2*alpha; for a nominal 80% interval (alpha=0.20) that is about 60%, so coverage near 80% is typical but not guaranteed. Exact citation: Barber, R. F., Candes, E. J., Ramdas, A., & Tibshirani, R. J. (2021). Predictive inference with the jackknife+. The Annals of Statistics, 49(1), 486-507. https://doi.org/10.1214/20-AOS1965 (CV+ is proposed in Section 4 of that paper).",
    }
    log("B6 done")

    # ==============================================================================================
    # B7. Non-ridge grids actually used
    # ==============================================================================================
    hps = json.loads((ROOT / "results" / "hyperparameters_summary.json").read_text(encoding="utf-8"))
    grid_rows = [
        {"model": "ridge", "tuning": "RidgeCV, efficient leave-one-out inside the training fold",
         "grid": "alpha: 60 values on np.logspace(-2, 5, 60)",
         "grid_size": "60 alphas",
         "selected_from_file": f"alpha median {hps['ridge']['selected']['alpha'] if False else ''}"},
    ]
    grid_rows[0]["selected_from_file"] = ("alpha: " + ", ".join(
        f"{k} ({v}/50 folds)" for k, v in hps["ridge"]["selected"]["alpha"].items()))
    grid_rows += [
        {"model": "lasso", "tuning": "LassoCV, inner 5-fold, alpha chosen on the estimator's own path (60 alphas)",
         "grid": "alpha path: 60 values chosen by LassoCV from the data (not a fixed list)",
         "grid_size": "60 along path",
         "selected_from_file": f"alpha median {hps['lasso']['selected']['alpha']['median']}; nonzero coefficients median {hps['lasso']['selected']['n_nonzero']['median']}"},
        {"model": "enet", "tuning": "ElasticNetCV, inner 5-fold, alpha chosen on the estimator's own path (40 alphas per l1_ratio)",
         "grid": f"l1_ratio: {M.ENET_L1_RATIOS}; alpha path: 40 values chosen from the data",
         "grid_size": "8 l1_ratios x up to 40 alphas",
         "selected_from_file": "l1_ratio counts " + ", ".join(f"{k}: {v}" for k, v in hps["enet"]["selected"]["l1_ratio"].items())},
        {"model": "pls", "tuning": "GridSearchCV, inner 5-fold",
         "grid": f"n_components: {M.GRIDS['pls']['model__n_components']}", "grid_size": "6 combinations",
         "selected_from_file": "n_components counts " + ", ".join(f"{k}: {v}" for k, v in hps["pls"]["selected"]["n_components"].items())},
        {"model": "rf", "tuning": "GridSearchCV, inner 5-fold; 300 trees",
         "grid": f"max_features: {M.GRIDS['rf']['max_features']}; min_samples_leaf: {M.GRIDS['rf']['min_samples_leaf']}",
         "grid_size": "30 combinations",
         "selected_from_file": "max_features " + ", ".join(f"{k}: {v}" for k, v in hps["rf"]["selected"]["max_features"].items())
                               + "; min_samples_leaf " + ", ".join(f"{k}: {v}" for k, v in hps["rf"]["selected"]["min_samples_leaf"].items())},
        {"model": "et", "tuning": "GridSearchCV, inner 5-fold; 300 trees",
         "grid": f"max_features: {M.GRIDS['et']['max_features']}; min_samples_leaf: {M.GRIDS['et']['min_samples_leaf']}",
         "grid_size": "30 combinations",
         "selected_from_file": "max_features " + ", ".join(f"{k}: {v}" for k, v in hps["et"]["selected"]["max_features"].items())
                               + "; min_samples_leaf " + ", ".join(f"{k}: {v}" for k, v in hps["et"]["selected"]["min_samples_leaf"].items())},
        {"model": "gbr", "tuning": "GridSearchCV, inner 5-fold; 300 trees, subsample 0.8",
         "grid": f"learning_rate: {M.GRIDS['gbr']['learning_rate']}; max_depth: {M.GRIDS['gbr']['max_depth']}",
         "grid_size": "9 combinations",
         "selected_from_file": "learning_rate " + ", ".join(f"{k}: {v}" for k, v in hps["gbr"]["selected"]["learning_rate"].items())
                               + "; max_depth " + ", ".join(f"{k}: {v}" for k, v in hps["gbr"]["selected"]["max_depth"].items())},
        {"model": "stack", "tuning": "StackingRegressor with internal 5-fold CV; meta-learner non-negative linear; base ridge tuned, PLS tuned, extra trees fixed",
         "grid": "ridge alpha: 60 alphas; PLS n_components: 6 values; extra trees fixed: " + json.dumps(M.FIXED_ET, sort_keys=True),
         "grid_size": "as base learners",
         "selected_from_file": f"weights median: et {hps['stack']['selected']['weight_et']['median']}, pls {hps['stack']['selected']['weight_pls']['median']}; weight_ridge counts " + ", ".join(f"{k}: {v}" for k, v in hps["stack"]["selected"]["weight_ridge"].items())},
        {"model": "avg", "tuning": "VotingRegressor mean of ridge (tuned) and extra trees (fixed)",
         "grid": "ridge alpha: 60 alphas; extra trees fixed: " + json.dumps(M.FIXED_ET, sort_keys=True),
         "grid_size": "as ridge",
         "selected_from_file": "ridge_alpha: " + ", ".join(f"{k} ({v}/50)" for k, v in hps["avg"]["selected"]["ridge_alpha"].items())},
    ]
    b7 = pd.DataFrame(grid_rows)
    write_csv(b7, "b7_hyperparameter_grids.csv")
    S["B7_grids"] = {"rows": b7.to_dict(orient="records"),
                     "source": "src/wardq/models.py (GRIDS, RIDGE_ALPHAS, ENET_L1_RATIOS, FIXED_ET) and results/hyperparameters_summary.json; all tuning is inside every training fold"}
    log("B7 done")

    # ==============================================================================================
    # B8. Leakage experiment design and ridge row
    # ==============================================================================================
    rows = []
    for model, label in (("et_draft", "Extra trees (earlier draft: 200 trees, max depth 10)"), ("ridge", "Ridge (final model)")):
        for cond in ("earlier_design", "in_fold", "none"):
            t = lk["a_holdouts"]["test_r2"][model][cond]
            rows.append({"experiment": "100 hold-outs, 33 held-out wards", "model": model, "model_label": label,
                         "condition": cond, "test_r2_mean": t["mean"], "test_r2_sd": t["sd"],
                         "test_r2_median": t["median"], "test_r2_q25": t["q25"], "test_r2_q75": t["q75"],
                         "n_seeds": t["n"]})
        for cond in ("earlier_design", "in_fold", "in_fold_grouped", "none"):
            if cond in lk["b_repeated_cv"]["pooled"][model]:
                p = lk["b_repeated_cv"]["pooled"][model][cond]
                rows.append({"experiment": "repeated 5-fold x 10 CV (real test wards)", "model": model, "model_label": label,
                             "condition": cond, "test_r2_mean": p["r2_mean"], "test_r2_sd": p["r2_sd"],
                             "test_r2_median": None, "test_r2_q25": None, "test_r2_q75": None, "n_seeds": None})
    b8 = pd.DataFrame(rows)
    write_csv(b8, "b8_leakage_table_with_ridge.csv")
    vleak = lk["a_holdouts"].get("validation_split_leak", {})
    S["B8_leakage_design"] = {
        "validation_split_role": "In the draft's protocol the working set (real + synthetic rows) was split 80%/20% into training and validation rows (random_state 42) after synthetic rows had been made from all wards. The 20% validation split was the model-selection / early-stopping check, so synthetic copies of validation wards sat in training and the validation score measured near-copies, not new wards.",
        "validation_split_numbers": vleak,
        "best_of_twelve_design": "Each of the 50 folds of the project's repeated 5-fold x 10 CV (~158 training / ~40 test wards) was treated as one reported single split. All 12 models were scored on the same test fold; the reported score is the maximum over the 12 (best-of-twelve). The winners were then compared with (a) their own repeated-CV value (mean fold R^2 and pooled R^2) and (b) their R^2 on the disjoint remainder of the same repeat (the ~158 other wards).",
        "leakage_table_with_ridge": b8.to_dict(orient="records"),
        "publications_that_augment_before_splitting": [
            {"citation": "Idrees, M. et al. (2026). SMOTE placement in cross-validation pipelines: Quantifying performance inflation across tabular medical datasets. PLOS ONE.", "doi": "10.1371/journal.pone.0353226",
             "finding": "SMOTE applied before cross-validation raised minority-class F1 by 0.418 (95% CI 0.360-0.476) with Random Forest on real patients; the oversample-then-cross-validate pipeline gave near-perfect results with up to 95% synthetic test cases."},
            {"citation": "Lee, H., Cheon, H., Lee, S., Shim, M. et al. (2023). Risk of data leakage in estimating the diagnostic performance of a deep-learning-based computer-aided system for psychiatric disorders. Scientific Reports.", "doi": "10.1038/s41598-023-43542-8",
             "finding": "Cross-validation that augments trials before splitting puts augmented records from the same participant in training and test, inflating diagnostic performance; the correct protocol splits before augmentation."},
            {"citation": "Apicella, A., Isgro, F., & Prevete, R. (2025). Don't push the button! Exploring data leakage risks in machine learning and transfer learning. Artificial Intelligence Review.", "doi": "10.1007/s10462-025-11326-3",
             "finding": "Reviews synthesis leakage: including evaluation samples in the data used to generate synthetic samples (e.g. SMOTE) inflates test accuracy as the overlap grows."},
        ],
    }
    log("B8 done")

    # ==============================================================================================
    # B9. Numeric comparison table (verified published studies)
    # ==============================================================================================
    b9 = pd.DataFrame([
        {"study": "Arribas-Bel, Patino & Duque (2017)", "doi": "10.1371/journal.pone.0176684",
         "journal": "PLOS ONE 12(5): e0176684", "city": "Liverpool, UK", "spatial_unit": "LSOAs (Lower Layer Super Output Areas)",
         "target": "Living Environment Deprivation index", "features": "satellite image land cover, spectral, texture, structure",
         "validation": "250 repeated random train/test splits (cross-validated median R^2)",
         "reported_r2": "RF 0.54; Gradient Boost 0.50; OLS 0.30; spatial lag 0.43 (not cross-validated)",
         "our_r2_ridge_random_cv": 0.341, "source_check": "PLOS ONE article text: abstract, Results (Model performance) and Conclusions"},
        {"study": "Duque, Patino, Ruiz, Pardo-Pascual et al. (2015)", "doi": "10.1016/j.landurbplan.2014.11.009",
         "journal": "Landscape and Urban Planning 135: 11-21", "city": "Medellin, Colombia",
         "spatial_unit": "urban blocks / analytical regions",
         "target": "Slum Index (intra-urban poverty)", "features": "VHR image land cover and texture metrics",
         "validation": "OLS regression (explanatory, in-sample R^2)",
         "reported_r2": "up to 0.59 (59% of the variation of the Slum Index)",
         "our_r2_ridge_random_cv": 0.341, "source_check": "ScienceDirect highlights and abstract: 'Remote sensing variables explain 59% of the variation of Slum Index'"},
        {"study": "Muneton-Santa & Manrique-Ruiz (2023)", "doi": "10.3390/socsci12050296",
         "journal": "Social Sciences 12(5): 296", "city": "Medellin, Colombia",
         "spatial_unit": "urban street blocks",
         "target": "Multidimensional Poverty Index", "features": "OpenStreetMap and ESA land-cover spatial features",
         "validation": "train/test split, machine-learning models",
         "reported_r2": "not reported for the study's own models (best own metric: Random Forest MAE 0.07504); related-work values only, so no own R^2 for the comparison table",
         "our_r2_ridge_random_cv": 0.341, "source_check": "MDPI article Results and Conclusions; only MAE is reported for own models"},
    ])
    write_csv(b9, "b9_published_r2_comparison.csv")
    S["B9_published_comparison"] = {
        "rows": b9.to_dict(orient="records"),
        "note": "Values were checked against the publisher pages listed in source_check. Arribas-Bel et al. and Duque et al. are the two with reported R^2 for their own models; the third was checked and is listed as a study without its own R^2.",
        "extra_context": "A ward-level quality-of-life study in Gauteng, South Africa (WITS University MSc thesis, 2025, wiredspace.wits.ac.za/items/ab924531-613f-496b-8e67-f5017edc5e9e) reports a negative out-of-sample R^2 at ward level when predicting a multidimensional quality-of-life index from satellite images; it is a thesis, not a peer-reviewed paper.",
    }
    log("B9 done")

    # ==============================================================================================
    # A9. Text note (citation)
    # ==============================================================================================
    S["A9_cvplus_text_note"] = {
        "statement": "The CV+ guarantee is a worst-case bound of about 1 - 2*alpha. For a nominal 80% interval alpha = 0.20, so the guaranteed coverage can be as low as about 60%. Coverage near 80% is typical in practice but is not guaranteed. The guarantee also assumes exchangeable wards, which spatial data may violate.",
        "citation": "Barber, R. F., Candes, E. J., Ramdas, A., & Tibshirani, R. J. (2021). Predictive inference with the jackknife+. The Annals of Statistics, 49(1), 486-507. https://doi.org/10.1214/20-AOS1965",
        "where_to_paste": "Methods / prediction intervals paragraph and the Limitations section",
    }
    log("A9 done")

    # ==============================================================================================
    # Not-done list
    # ==============================================================================================
    S["not_done"] = [
        {"item": "B2 spatial lag or spatial error model",
         "reason": "no spatial econometrics package (libpysal, esda, spreg, geopandas) is in the pinned environment; adding one was out of scope. The neighbour-feature ridge is the reduced-form alternative reported here."},
        {"item": "Figures for the literature comparison",
         "reason": "not requested; only a numeric table was requested."},
    ]
    S["figures"] = ["fig1_observed_vs_predicted.png", "fig2_forest_delta_r2.png",
                    "fig3_coverage_quintiles.png", "fig4_residual_map_moran.png",
                    "fig5_leakage_distributions.png"]
    write_json(S, OUT / "summary.json")
    log("summary.json written")


if __name__ == "__main__":
    main()
