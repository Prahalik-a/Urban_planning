"""Figures for the reviewer-response analyses (PNG and PDF).

Reads reviewer_analyses/summary.json and the CSV outputs of run_analyses.py, plus the shipped
results and boundary data. Writes PDF and PNG to reviewer_analyses/figures/.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from shapely.geometry import shape  # noqa: E402

from wardq import config as C  # noqa: E402
from wardq import validation as V  # noqa: E402

OUT = ROOT / "reviewer_analyses"
RES = OUT / "results"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
S = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
INK = "#1f2933"
BLUE = "#2a78d6"
ORANGE = "#d97706"
GREY = "#6b7280"


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK)
    ax.grid(alpha=0.25, linewidth=0.6)


wt = V.read_result_csv(ROOT / "results" / "ward_table.csv").sort_values("ward_no").reset_index(drop=True)
cv = V.read_result_csv(ROOT / "results" / "cvplus_intervals.csv")

# --------------------------------------------------------------------------------------------------
# Figure 1: observed vs out-of-fold predicted, coloured by core/outer, 80% intervals
# --------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 5.6))
style(ax)
for g, col, lab in ((0, BLUE, "Core (132 wards)"), (1, ORANGE, "Outer (66 wards)")):
    d = wt[wt["outer_zone"] == g]
    yerr = np.vstack([d["pred_oof"] - d["pi80_lo"], d["pi80_hi"] - d["pred_oof"]])
    ax.errorbar(d["wqs_2013"], d["pred_oof"], yerr=yerr, fmt="o", ms=4.2, color=col, ecolor=col,
                elinewidth=0.7, capsize=0, alpha=0.75, label=lab, zorder=3)
lim = [2.0, 6.6]
ax.plot(lim, lim, ls="--", lw=1, color=GREY, label="Perfect prediction")
ax.set_xlim(lim)
ax.set_ylim(2.6, 6.2)
ax.set_xlabel("Observed WQS 2013 (official score)", fontsize=9)
ax.set_ylabel("Out-of-fold ridge prediction (mean over 10 repeats)", fontsize=9)
ax.set_title("Observed vs predicted WQS 2013, with the 80% CV+ interval\n(ridge R² 0.341, RMSE 0.580; 198 wards)", fontsize=10, loc="left")
ax.legend(fontsize=8, frameon=False, loc="upper left")
save(fig, "fig1_observed_vs_predicted")

# --------------------------------------------------------------------------------------------------
# Figure 2: forest plot of Delta R^2 vs the 105-feature ridge, cluster-bootstrap 95% CIs
# --------------------------------------------------------------------------------------------------
a5 = pd.read_csv(RES / "a5_paired_delta_tost.csv")
rows = []
for _, r in a5.iterrows():
    rows.append({"label": f"A5  ridge vs {r['label']}", "delta": r["delta_r2_ridge_minus_comparator"],
                 "lo": r["delta_ci95_cluster_lo"], "hi": r["delta_ci95_cluster_hi"], "family": "Learner"})
rows.append({"label": "B1  ridge + core/outer dummy", "delta": S["B1_core_outer"]["ridge_plus_outer_dummy"]["comparison_vs_105_feature_ridge"]["delta_r2"],
             "lo": S["B1_core_outer"]["ridge_plus_outer_dummy"]["comparison_vs_105_feature_ridge"]["ci95_cluster_bootstrap"][0],
             "hi": S["B1_core_outer"]["ridge_plus_outer_dummy"]["comparison_vs_105_feature_ridge"]["ci95_cluster_bootstrap"][1], "family": "Specification"})
rows.append({"label": "B2  + queen neighbour features", "delta": S["B2_spatial"]["neighbour_features"]["comparison_vs_ridge"]["delta_r2"],
             "lo": S["B2_spatial"]["neighbour_features"]["comparison_vs_ridge"]["ci95_cluster_bootstrap"][0],
             "hi": S["B2_spatial"]["neighbour_features"]["comparison_vs_ridge"]["ci95_cluster_bootstrap"][1], "family": "Specification"})
rows.append({"label": "B3  without 22 post-2013 features", "delta": S["B3_post_2013"]["comparison_vs_full_ridge"]["delta_r2"],
             "lo": S["B3_post_2013"]["comparison_vs_full_ridge"]["ci95_cluster_bootstrap"][0],
             "hi": S["B3_post_2013"]["comparison_vs_full_ridge"]["ci95_cluster_bootstrap"][1], "family": "Specification"})
rows.append({"label": "A4  mean of five component models", "delta": S["A4_component_models"]["mean_of_five_predictions"]["comparison_vs_direct_ridge"]["delta_r2"],
             "lo": S["A4_component_models"]["mean_of_five_predictions"]["comparison_vs_direct_ridge"]["ci95_cluster_bootstrap"][0],
             "hi": S["A4_component_models"]["mean_of_five_predictions"]["comparison_vs_direct_ridge"]["ci95_cluster_bootstrap"][1], "family": "Specification"})
t = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(7.2, 0.38 * len(t) + 1.3))
style(ax)
ypos = np.arange(len(t))[::-1]
for y, (_, r) in zip(ypos, t.iterrows()):
    col = BLUE if r["family"] == "Learner" else ORANGE
    ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=1.6)
    ax.plot(r["delta"], y, "o", ms=6, color=col)
ax.axvline(0, color=INK, lw=0.9)
for mg in (-0.05, 0.05):
    ax.axvline(mg, color=GREY, lw=0.8, ls=":")
ax.set_yticks(ypos)
ax.set_yticklabels(t["label"], fontsize=8)
ax.set_xlabel("ΔR² vs the 105-feature ridge (cluster-bootstrap 95% CI, 28 constituencies)", fontsize=9)
ax.set_title("Change in R² relative to ridge: learners (blue) and specifications (orange)\nTOST equivalence at 0.05 R²: et, rf, avg, stack, outer dummy, no post-2013, component mean; not pls, growth_ols, neighbour features", fontsize=8.5, loc="left")
save(fig, "fig2_forest_delta_r2")

# --------------------------------------------------------------------------------------------------
# Figure 3: coverage by outcome quintile and by predicted-score bin
# --------------------------------------------------------------------------------------------------
ints = pd.read_csv(RES / "b6_interval_rows.csv")
ints["outcome_q"] = pd.qcut(ints["y_true"], 5, labels=[f"Q{k}" for k in range(1, 6)])
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
ax = axes[0]
style(ax)
qs = [f"Q{k}" for k in range(1, 6)]
b6 = pd.read_csv(RES / "b6_interval_comparators.csv")
cov_cv = [b6.loc[0, "coverage"]] * 5
# recompute CV+ per outcome quintile directly from cvplus_intervals.csv
cvq = pd.qcut(wt.set_index("ward_no")["wqs_2013"], 5, labels=qs)
cv2 = cv.merge(pd.DataFrame({"ward_no": cvq.index, "oq": cvq.to_numpy()}), on="ward_no", how="left")
cv_by_q = cv2.groupby("oq", observed=True)["covered"].mean().reindex(qs)
sc_by_q = ints.groupby("outcome_q", observed=True)["covered_conformal"].mean().reindex(qs)
nm_by_q = ints.groupby("outcome_q", observed=True)["covered_normal"].mean().reindex(qs)
x = np.arange(5)
ax.plot(x, cv_by_q.to_numpy(), "o-", color=BLUE, label="CV+ (nested, all repeats)")
ax.plot(x, sc_by_q.to_numpy(), "s--", color=ORANGE, label="Split conformal")
ax.plot(x, nm_by_q.to_numpy(), "^-.", color=GREY, label="Normal ± 1.28·RMSE")
ax.axhline(0.80, color=INK, lw=0.9, ls=":")
ax.set_xticks(x)
ax.set_xticklabels(qs)
ax.set_ylim(0, 1.02)
ax.set_ylabel("Empirical coverage", fontsize=9)
ax.set_xlabel("Outcome quintile of observed WQS 2013 (Q1 = lowest)", fontsize=9)
ax.set_title("A  Coverage by observed-outcome quintile", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="center right")

ax = axes[1]
style(ax)
q = pd.DataFrame(S["A2_coverage_by_prediction"]["by_predicted_quintile"])
x = np.arange(len(q))
ax.bar(x - 0.18, q["coverage_shown_intervals"], width=0.36, color=BLUE, label="Shown intervals (ward table)")
ax.bar(x + 0.18, q["coverage_all_repeats"], width=0.36, color=ORANGE, label="All ward-repeats")
ax.axhline(0.80, color=INK, lw=0.9, ls=":")
ax.set_xticks(x)
ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(q["pred_bin"], q["n_wards"])], fontsize=8)
ax.set_ylim(0, 1.02)
ax.set_ylabel("Empirical coverage", fontsize=9)
ax.set_xlabel("Quintile of predicted score (P1 = lowest prediction)", fontsize=9)
ax.set_ylim(0, 1.22)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_title("B  CV+ coverage by predicted-score quintile", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="none", loc="upper right")
fig.suptitle("80% interval coverage: overall 80.3%, but 60–61% in the lowest outcome quintile and 72–95% across predicted-score bins", fontsize=10, x=0.01, ha="left")
save(fig, "fig3_coverage_quintiles")

# --------------------------------------------------------------------------------------------------
# Figure 4: residual map and Moran scatter
# --------------------------------------------------------------------------------------------------
g = json.loads((C.GEOJSON).read_text(encoding="utf-8"))
polys, vals = [], []
resmap = wt.set_index("ward_no")["residual"].to_dict()
for ft in g["features"]:
    wn = int(ft["properties"]["WARD_NO"])
    geom = shape(ft["geometry"])
    parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    for p in parts:
        polys.append(np.asarray(p.exterior.coords))
        vals.append(resmap[wn])
vals = np.asarray(vals)
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.05, 1]})
fig.subplots_adjust(wspace=0.42)
ax = axes[0]
vmax = float(np.percentile(np.abs(vals), 98))
pc = PolyCollection(polys, array=vals, cmap="RdBu_r", edgecolors="white", linewidths=0.25)
pc.set_clim(-vmax, vmax)
ax.add_collection(pc)
ax.autoscale_view()
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(pc, ax=ax, fraction=0.03, pad=0.01)
cb.set_label("Out-of-fold residual\n(observed − predicted WQS)", fontsize=8)
cb.ax.tick_params(labelsize=7)
ax.set_title("A  Residual map (red = observed higher than predicted)", fontsize=10, loc="left")

# Moran scatter from the LISA file (z and spatial lag are already centred)
lisa = pd.read_csv(RES / "a7_lisa_residuals.csv")
xz, yz = lisa["z"].to_numpy(), lisa["spatial_lag"].to_numpy()
I = S["A7_spatial_residuals"]["morans_i"][0]["moran_i"]
pval = S["A7_spatial_residuals"]["morans_i"][0]["p_perm_two_sided"]
ax = axes[1]
style(ax)
ax.axhline(0, color=INK, lw=0.8)
ax.axvline(0, color=INK, lw=0.8)
ax.scatter(xz, yz, s=16, color=BLUE, alpha=0.7, zorder=3)
b = np.polyfit(xz, yz, 1)
xx = np.linspace(xz.min(), xz.max(), 50)
ax.plot(xx, b[0] * xx + b[1], color=ORANGE, lw=1.3)
ax.set_xlabel("Residual (centred)", fontsize=9)
ax.set_ylabel("Spatial lag of the residual (queen weights)", fontsize=9)
ax.set_title(f"B  Moran scatter: I = {I:.3f}, permutation p = {pval:.3f}", fontsize=10, loc="left")
fig.suptitle("Spatial pattern of out-of-fold residuals: no global clustering (Moran I 0.044, p = 0.314); 20 wards in local clusters at p < 0.05 (5 HH, 8 LL)", fontsize=9.5, x=0.01, ha="left")
save(fig, "fig4_residual_map_moran")

# --------------------------------------------------------------------------------------------------
# Figure 5: leakage distributions across the 100 seeds, three conditions, both models
# --------------------------------------------------------------------------------------------------
hold = V.read_result_csv(ROOT / "results" / "leakage_demo_holdouts.csv")
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=True)
conds = [("earlier_design", "Augment all wards\nbefore splitting"), ("in_fold", "Augment training\nwards only (in-fold)"), ("none", "No augmentation")]
cols = {"earlier_design": "#d97706", "in_fold": "#2a78d6", "none": "#6b7280"}
for ax, model, title in ((axes[0], "et_draft", "A  Extra trees (earlier draft)"), (axes[1], "ridge", "B  Ridge (final model)")):
    style(ax)
    data = [hold[(hold["model"] == model) & (hold["condition"] == c)]["test_r2"].to_numpy() for c, _ in conds]
    bp = ax.boxplot(data, positions=np.arange(3), widths=0.5, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "lw": 1.2})
    for patch, (c, _) in zip(bp["boxes"], conds):
        patch.set_facecolor(cols[c])
        patch.set_alpha(0.35)
        patch.set_edgecolor(cols[c])
    rng = np.random.RandomState(7)
    for k, (c, _) in enumerate(conds):
        yv = data[k]
        ax.scatter(k + rng.uniform(-0.16, 0.16, len(yv)), yv, s=7, color=cols[c], alpha=0.55, zorder=3)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels([c[1] for c in conds], fontsize=8)
    ax.set_title(title, fontsize=10, loc="left")
    if ax is axes[0]:
        ax.set_ylabel("Test R² on 33 held-out wards (100 seeds)", fontsize=9)
    for k, (c, _) in enumerate(conds):
        med = np.median(data[k])
        ax.text(k, ax.get_ylim()[1] - 0.06 * (ax.get_ylim()[1] - ax.get_ylim()[0]), f"median\n{med:.2f}",
                ha="center", va="top", fontsize=7.5, color=INK)
axes[0].set_ylim(-2.9, 1.12)
fig.suptitle("Leakage experiment: 100 overlapping 33-ward hold-outs; augmentation from all wards raises extra-trees median test R² from 0.29 to 0.69", fontsize=9.5, x=0.01, ha="left")
save(fig, "fig5_leakage_distributions")

print("wrote figures:", sorted(p.name for p in FIG.iterdir()))
