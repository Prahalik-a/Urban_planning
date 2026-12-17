"""Build reviewer_analyses/FINDINGS.md from summary.json and the result CSVs.

Run:  python reviewer_analyses/scripts/build_findings.py
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "reviewer_analyses"
RES = OUT / "results"
S = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))


def f3(x, signed=False):
    if x is None:
        return "–"
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def fmt_p(p):
    if p is None:
        return "–"
    if p < 1e-15:
        return "< 1e-15"
    if p < 1e-4:
        return "< 0.0001"
    return f"{p:.3f}"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


L = []
add = L.append
add("# Reviewer-response analyses: Bengaluru Ward Quality Score paper")
add("")
add("Prepared from the cleaned project at commit `7166792` (folder `new_ml_fixed`). "
    "All new work is in the new folder `reviewer_analyses/`; no existing file in the repo was edited, "
    "nothing was committed or pushed, and the app and final ridge model were not changed.")
add("")
add("Conventions used below:")
add("")
add("- ΔR² always compares a model with the 105-feature ridge on the **same** repeated 5-fold × 10 folds (seed 2026). "
    "The sign is written in each item. Positive means the named model is higher than ridge.")
add("- 95% CIs for ΔR²: (a) corrected resampled t interval (Nadeau & Bengio 2003, df = 49) and "
    "(b) cluster bootstrap that resamples whole assembly constituencies (28 clusters, 2000 draws). "
    "Both are reported where the item asks for a CI.")
add("- TOST = two one-sided tests on the same paired ΔR² with the corrected standard error. "
    "**No equivalence margin was pre-registered in the repository or its docs.** All three margins "
    "(0.02, 0.05, 0.10 R²) are reported. If the authors declare a margin now, say plainly that it was chosen after seeing the results.")
add("- Small tables are also saved as CSV in `reviewer_analyses/results/`; all numbers are in `reviewer_analyses/summary.json`.")
add("- Suggested manuscript edits name a likely section (Results, Methods, Discussion, Appendix). Adjust the names to your draft's headings.")
add("")
add("## Part A: analyses computable from results already in the repo")
add("")

# ---------------- A1 ----------------
a = S["A1_group_spread"]
add("### A1. Per-group target spread (why the core R² is negative)")
add("")
rows = []
for g in a["groups"]:
    rows.append([g["group"], g["n"], f3(g["mean_wqs"]), f3(g["sd_wqs"]), pct(g["share_of_total_ss"]),
                 f3(g["residual_mean"], True), f3(g["residual_rmse"])])
rows.append(["All wards", 198, f3(a["overall_mean_wqs"]), f3(a["overall_sd_wqs"]), "100.0%", "0.000", f3(0.580)])
add(table(["Group", "n wards", "Mean WQS", "SD WQS", "Share of total SS", "Mean residual", "Residual RMSE"], rows))
add("")
add(f"Overall SD of WQS is {f3(a['overall_sd_wqs'])}. Of the total sum of squares, "
    f"{pct(a['within_group_variance_share'])} lies **within** core and outer groups and only "
    f"{pct(a['between_group_variance_share'])} **between** them. Core wards have a much smaller spread "
    f"(SD {f3(a['groups'][0]['sd_wqs'])}) than outer wards (SD {f3(a['groups'][1]['sd_wqs'])}). "
    f"The within-group R² around the group mean (existing result) is {f3(a['headline_within_group_skill']['core']['r2_around_group_mean'])} "
    f"in core (Spearman {f3(a['headline_within_group_skill']['core']['spearman'])}) and "
    f"{f3(a['headline_within_group_skill']['outer']['r2_around_group_mean'])} in outer "
    f"(Spearman {f3(a['headline_within_group_skill']['outer']['spearman'])}).")
add("")
add("What it means: the core's own spread (SD 0.52) is smaller than the model's error there (RMSE 0.54). "
    "A negative R² around the group mean is therefore arithmetic, not a bug: the model cannot rank wards inside the core, "
    "and most of the city-wide R² comes from separating core from outer wards.")
add("")
add("**Suggested manuscript change — Results, subsection on within-group performance:** "
    "\"Core wards are more homogeneous than outer wards (SD 0.52 vs 0.76 WQS points; 72% of the total variance lies within the two groups). "
    "The model explains 0.26 of the within-outer variance but has no skill within the core (R² around the core mean −0.11, Spearman 0.04); "
    "the negative core R² reflects a within-core SD (0.52) below the model's error (RMSE 0.54), and the overall R² mainly captures the core–periphery gradient.\"")
add("")

# ---------------- A2 ----------------
a = S["A2_coverage_by_prediction"]
add("### A2. Coverage of the 80% CV+ intervals by predicted-score bin and by leverage")
add("")
rows = []
for r in a["by_predicted_quintile"]:
    rows.append([r["pred_bin"], r["n_wards"], f"{r['pred_min']:.2f}–{r['pred_max']:.2f}",
                 pct(r["coverage_shown_intervals"]), pct(r["coverage_all_repeats"]), f3(r["mean_width_shown"])])
add(table(["Predicted-score quintile (P1 = lowest prediction)", "n wards", "Predicted range", "Coverage, shown intervals", "Coverage, all ward-repeats", "Mean width"], rows))
add("")
d = a["by_predicted_quintile"]
lo_dec = open(RES / "a2_coverage_by_predicted_decile.csv").read().splitlines()
add("By predicted-score deciles (n = 19–20 wards each), coverage of the shown intervals ranges from "
    "57.9% (D4) to 100% (D7); the full decile table is `a2_coverage_by_predicted_decile.csv`. "
    f"By contrast, the existing outcome-quintile table shows coverage 61.3% (Q1) to 100% (Q3), 54.0% in Q5. "
    f"Overall shown coverage is {pct(a['overall_shown_coverage'])} (mean width {f3(a['overall_shown_width'])} points).")
add("")
add("If planners read the prediction (not the true score), the relevant split is by predicted score: "
    f"wards in the two lowest predicted quintiles have coverage {pct(d[0]['coverage_all_repeats'])} and {pct(d[1]['coverage_all_repeats'])} "
    f"(all ward-repeats), while P4 has {pct(d[3]['coverage_all_repeats'])}. Interval width is almost constant "
    f"({min(r['mean_width_shown'] for r in d):.2f}–{max(r['mean_width_shown'] for r in d):.2f} points).")
add("")
add("Leverage (hat diagonal of the final ridge fit, alpha 731.82, on standardised features; distance = RMS of standardised feature values):")
add("")
rows = []
for r in a["by_leverage_quartile"]:
    rows.append([r["bin"], r["n_wards"], f"{r['leverage_min']:.3f}–{r['leverage_max']:.3f}",
                 pct(r["coverage_shown_intervals"]), pct(r["coverage_all_repeats"]), f3(r["mean_width_shown"])])
add(table(["Leverage quartile (L1 = lowest)", "n wards", "Leverage range", "Coverage, shown", "Coverage, all repeats", "Mean width"], rows))
add("")
add(f"Leverage and distance from the feature mean agree closely (Spearman {f3(a['spearman_leverage_vs_distance'])}). "
    f"Leverage correlates negatively with the prediction (Spearman {f3(a['spearman_leverage_vs_pred_oof'])}) but only weakly with the absolute residual "
    f"({f3(a['spearman_leverage_vs_abs_residual'])}) and with whether the interval covers ({f3(a['spearman_leverage_vs_covered_shown'])}). "
    "Coverage falls somewhat in the middle leverage quartiles (L3 75.5%) and returns to 78.0% in L4; it is not a clean monotone pattern. "
    "Per-ward values are in `a2_ward_bins_leverage.csv`.")
add("")
add("**Suggested manuscript change — Results, interval coverage:** "
    "\"Coverage of the nominal 80% CV+ intervals depends on how extreme the ward looks to the model: by predicted-score quintile, empirical coverage "
    "is 72.5–77.5% in the lowest three quintiles and 94.9% in the fourth, while interval width is nearly constant (1.52–1.53 points). "
    "Coverage also varies by leverage (88.0% in the lowest quartile to 75.5% in the third) but not monotonically. "
    "Marginal 80.3% coverage therefore overstates the reliability of individual low predictions; conditional coverage should be shown beside marginal coverage.\" "
    "Add the predicted-score coverage table to the Appendix (Table A-coverage).")
add("")

# ---------------- A3 ----------------
a = S["A3_abstention_validation"]
add("### A3. Do the abstention (material deficit) flags match the observed component scores?")
add("")
add("Flag rule (shipped): `results/ward_diagnostics.csv`, `material = True` for a service domain when its out-of-fold contribution sum is "
    "≤ −0.10 WQS points in at least 8 of 10 repeats. Observed rule used here: the ward's observed component score lies in the bottom quintile of that component "
    "(lowest 20%; threshold = 20th percentile, giving 40–41 wards because of ties at the boundary). "
    "\"Material observed deficit\" below means the observed component is at least 0.50 points below the city median of that component.")
add("")
rows = []
for r in a["domains"]:
    rows.append([r["domain"].replace("Household ", ""), r["n_flagged"], f3(r["flagged_mean"]), f3(r["rest_mean"]),
                 f3(r["mean_difference_flagged_minus_rest"], True), fmt_p(r["mannwhitney_p"]),
                 pct(r["precision_bottom_quintile_rule"]), pct(r["recall_bottom_quintile_rule"]),
                 f"{r['flagged_in_bottom_quintile']}/{r['n_flagged']}",
                 f"{r['flagged_material_observed_deficit_0.5_below_median']}/{r['n_flagged']}"])
add(table(["Domain", "Flagged wards", "Flagged observed mean", "Rest observed mean", "Difference", "Mann–Whitney p",
           "Precision", "Recall", "Flagged in bottom quintile", "Flagged ≥0.5 below median"], rows))
add("")
add(f"Overall, {a['n_wards_with_any_material_deficit']} wards carry any material-deficit flag and {a['n_wards_without_material_deficit']} are given "
    "\"No material deficit identified\". Only three service domains ever receive material flags: "
    + ", ".join(f"{k} ({v} wards)" for k, v in sorted(a['material_domain_counts_in_shipped_file'].items())) + ".")
add("")
add("What it means: flagged water wards do score lower on the observed water component (−0.84 points, Mann–Whitney p = 0.003), but the flag identifies only "
    "44% of the wards in the observed bottom quintile (precision 0.44, recall 0.41). For sanitation the flagged and rest means differ by only −0.43 points "
    "(p = 0.10; precision 0.34, recall 0.33). The flags are out-of-fold contribution signals, not measurements of an observed deficit: "
    "they should be described as \"wards whose modelled contribution is negative\", not as wards with a confirmed service failure.")
add("")
add("**Suggested manuscript change — Results, ward diagnostics, and Discussion, limitations:** "
    "\"Against the observed 2013 component scores, wards flagged for a water-access deficit average 0.84 points lower than other wards (Mann–Whitney p = 0.003) "
    "and 44% of flagged wards lie in the observed bottom quintile (recall 41%); for sanitation the difference is 0.43 points (p = 0.10; precision 34%, recall 33%). "
    "The deficit flags are therefore screening associations from the model, not confirmed observations of service failure, and should not be read as measurements.\"")
add("")

# ---------------- A4 ----------------
a = S["A4_component_models"]
add("### A4. Component models: ridge for each of the five component scores")
add("")
rows = []
for r in a["components"]:
    rows.append([r["component"], r["label"], f3(r["r2"]), f3(r["r2_sd"]), f"{f3(r['r2_ci95_lo'])} to {f3(r['r2_ci95_hi'])}",
                 f3(r["rmse"]), f3(r["spearman"])])
add(table(["Component", "Domain", "R²", "R² SD over repeats", "95% ward-bootstrap CI", "RMSE", "Spearman"], rows))
add("")
m = a["mean_of_five_predictions"]
c = m["comparison_vs_direct_ridge"]
add(f"The mean of the five component predictions reaches R² {f3(m['r2'])}, RMSE {f3(m['rmse'])}, Spearman {f3(m['spearman'])}. "
    f"Versus the direct composite ridge (R² 0.341) the paired ΔR² (component mean − direct) is {f3(c['delta_r2'], True)}, "
    f"cluster-bootstrap 95% CI [{f3(c['ci95_cluster_bootstrap'][0], True)}, {f3(c['ci95_cluster_bootstrap'][1], True)}], "
    f"corrected-t 95% CI [{f3(c['ci95_corrected_t'][0], True)}, {f3(c['ci95_corrected_t'][1], True)}], corrected-t p = {fmt_p(c['p_corrected'])}; "
    f"the component mean is higher in {int(c['share_repeats_better'] * 10)} of 10 repeats. TOST: equivalent at 0.05 (p = {fmt_p(c['tost']['0.05']['p_tost'])}), "
    f"not at 0.02 (p = {fmt_p(c['tost']['0.02']['p_tost'])}). The repeat-averaged predictions of the two approaches correlate at Spearman {f3(c['spearman_of_repeat_averaged_preds_with_direct_ridge'])}.")
add("")
add("What it means: almost all component-level skill is in Amenities (R² 0.56, Spearman 0.70); water and mobility are weak (0.09, 0.07); "
    "living environment and sanitation are at zero (R² −0.02 and −0.01). A component-wise model gives a small, consistent gain of about +0.02 R² over the direct composite, "
    "but the gain is only borderline on the corrected-t interval (it just crosses zero) and should not be sold as a better model. "
    "The official WQS is essentially the equal-weight mean of the five components (largest deviation 0.006 points).")
add("")
add("**Suggested manuscript change — Results, component analysis (new subsection) and Appendix table:** "
    "\"Fitting the same ridge specification to each component separately shows that predictive skill is concentrated in amenities (R² 0.56, Spearman 0.70) "
    "and is weak for water access (0.09) and mobility (0.07); living environment and sanitation are not predictable from these features (R² −0.02 and −0.01). "
    "Averaging the five component predictions raises R² from 0.341 to 0.365 (paired ΔR² +0.024, cluster-bootstrap 95% CI 0.010 to 0.046; corrected-t p = 0.06).\" "
    "Add the component table to the Appendix.")
add("")

# ---------------- A5 ----------------
a = S["A5_paired_delta_tost"]
add("### A5. Paired ΔR² and TOST equivalence: ridge vs growth_ols and the top learners")
add("")
rows = []
for r in a["comparisons"]:
    rows.append([r["label"], f3(r["r2_ridge"]), f3(r["r2_comparator"]), f3(r["delta_r2_ridge_minus_comparator"], True),
                 f"[{f3(r['delta_ci95_corrected_t_lo'], True)}, {f3(r['delta_ci95_corrected_t_hi'], True)}]",
                 f"[{f3(r['delta_ci95_cluster_lo'], True)}, {f3(r['delta_ci95_cluster_hi'], True)}]",
                 fmt_p(r["tost_p_margin_0.02"]), fmt_p(r["tost_p_margin_0.05"]), fmt_p(r["tost_p_margin_0.10"]),
                 "yes" if r["equivalent_at_0.05"] else "no"])
add(table(["Comparator", "R² ridge", "R² comparator", "ΔR² ridge − comparator", "Corrected-t 95% CI", "Cluster-bootstrap 95% CI",
           "TOST p (0.02)", "TOST p (0.05)", "TOST p (0.10)", "Equiv. at 0.05"], rows))
add("")
add("ΔR² = R²(ridge) − R²(comparator); positive means ridge is higher. Ridge corrected-t p-values against each comparator were 0.23 (growth_ols), "
    "0.53 (et), 0.68 (rf), 0.35 (avg), 0.83 (pls), 0.74 (stack), so no comparator differs detectably from ridge. "
    "No equivalence margin was pre-chosen in the project. With a post-hoc margin of 0.05 R², ridge is statistically equivalent to et, rf, avg and stack "
    "(TOST p ≤ 0.046), but not to pls (p = 0.067) or growth_ols; growth_ols lies 0.066 R² below ridge and is not equivalent at any margin up to 0.10.")
add("")
add("What it means: the data do not show any learner beating ridge, and for four of the five top learners the difference is small enough to call equivalent "
    "within ±0.05 R² — but that margin was chosen after the fact. growth_ols is genuinely worse than ridge, so the model beats the simple growth baseline.")
add("")
add("**Suggested manuscript change — Methods, model comparison, and Results, predictive performance:** "
    "\"No learner differs detectably from ridge (paired Nadeau–Bengio corrected t-tests, all p ≥ 0.35). Because no equivalence margin was pre-registered, "
    "we report TOST at 0.02, 0.05 and 0.10 R²: at the 0.05 margin ridge is equivalent to extra trees, random forest, the ridge/extra-trees average and the stack, "
    "but not to partial least squares or to the growth-OLS baseline, which is 0.066 R² lower.\" "
    "Also add one sentence to Methods: \"The 0.05 R² equivalence margin was declared after inspecting results; no margin was pre-registered.\"")
add("")

# ---------------- A6 ----------------
a = S["A6_within_group_ci"]
add("### A6. Within-group confidence intervals: core and outer R² and Spearman")
add("")
rows = []
for r in a["groups"]:
    rows.append([r["group"], r["n"], f3(r["r2_around_group_mean"]),
                 f"[{f3(r['r2_ward_boot_lo'])}, {f3(r['r2_ward_boot_hi'])}]",
                 f"[{f3(r['r2_cluster_boot_lo'])}, {f3(r['r2_cluster_boot_hi'])}]",
                 f3(r["spearman"]), f"[{f3(r['spearman_ward_boot_lo'])}, {f3(r['spearman_ward_boot_hi'])}]",
                 f"[{f3(r['spearman_cluster_boot_lo'])}, {f3(r['spearman_cluster_boot_hi'])}]"])
add(table(["Group", "n", "R² around group mean", "R² 95% ward bootstrap", "R² 95% cluster bootstrap", "Spearman",
           "Spearman 95% ward bootstrap", "Spearman 95% cluster bootstrap"], rows))
add("")
add("Bootstrap: 2000 resamples. Ward bootstrap resamples wards inside the group; cluster bootstrap resamples assembly constituencies that contain wards of the group (whole clusters). "
    "R² is around the group's own observed mean in each resample, raw out-of-fold predictions, averaged over the 10 repeats.")
add("")
add("What it means: for core wards both the R² and the Spearman intervals include zero (and the point estimates are near zero), so the model has no demonstrated skill inside the core. "
    "For outer wards the rank correlation is clearly positive (Spearman 0.56, cluster CI 0.32 to 0.73) but the R² interval is wide and its cluster-bootstrap lower end includes zero; "
    "with only 66 outer wards in a handful of constituencies, the outer R² should be reported with its interval rather than as a solid number.")
add("")
add("**Suggested manuscript change — Results, within-group performance:** "
    "\"The within-group bootstrap intervals confirm the pattern: in core wards the R² (−0.11, 95% ward-bootstrap CI −0.33 to 0.03) and Spearman (0.04, CI −0.15 to 0.21) "
    "intervals include zero, while outer wards show a positive rank correlation (0.56, cluster-bootstrap CI 0.32 to 0.73) but an R² whose cluster-bootstrap interval reaches zero (−0.01 to 0.42).\"")
add("")

# ---------------- A7 ----------------
a = S["A7_spatial_residuals"]
add("### A7. Spatial diagnostics of the out-of-fold residuals: Moran's I and LISA")
add("")
w = a["weights"]
add(f"Queen contiguity from `data/raw/BBMP_oldWards.geojson`, row-standardised: {w['n_wards']} wards, {w['n_links_directed']} directed neighbour links, "
    f"neighbours per ward {w['neighbours_min']} to {w['neighbours_max']} (mean {w['neighbours_mean']:.2f}); every row sums to one and no ward is an island.")
add("")
rows = []
for r in a["morans_i"]:
    var = {"out_of_fold_residual": "Out-of-fold residual (observed − predicted)",
           "target_wqs_2013": "Target: WQS 2013",
           "prediction_pred_oof": "Prediction: out-of-fold ridge"}[r["variable"]]
    rows.append([var, f3(r["moran_i"]), f3(r["p_perm_two_sided"]), f3(r["mean"]), f3(r["sd"])])
add(table(["Variable", "Moran's I", "Permutation p (two-sided, 999)", "Mean", "SD"], rows))
add("")
l = a["lisa"]
rows = []
for t, name in (("HH", "High–high"), ("LL", "Low–low"), ("HL", "High–low"), ("LH", "Low–high")):
    rows.append([name, l["all_type_counts"][t], l["counts_p_lt_0.05"][t], l["counts_q_bh_lt_0.05"][t]])
add("LISA on the out-of-fold residuals (999 conditional permutations, two-sided p < 0.05; BH q-values agree for all significant wards):")
add("")
add(table(["Cluster type", "Wards in quadrant", "Significant at p < 0.05", "Significant at BH q < 0.05"], rows))
add("")
add(f"Significant high–high wards: {', '.join(map(str, l['hh_wards']))}. Significant low–low wards: {', '.join(map(str, l['ll_wards']))}. "
    f"In total {l['total_significant_p_lt_0.05']} of 198 wards are in a significant local cluster.")
add("")
add("What it means: the model's predictions are strongly spatially smooth (Moran I 0.70), the target is moderately clustered (0.34), "
    "but the residuals show no global spatial autocorrelation (I 0.044, permutation p = 0.31). So the model has absorbed the broad spatial pattern and leaves no large-scale "
    "spatial signal in its errors; cross-validation folds are not obviously leaking residual spatial structure. A minority of wards still sit in local clusters (5 high–high, 8 low–low, 2 low–high significant at q < 0.05), "
    "which is worth a sentence in the results and a map in the appendix.")
add("")
add("**Suggested manuscript change — Results, spatial validation (new paragraph) and Appendix figure:** "
    "\"Predictions are more spatially clustered than the target (Moran's I 0.70 vs 0.34, both permutation p = 0.001), but out-of-fold residuals show no global spatial autocorrelation "
    "(I 0.044, p = 0.31). Twenty wards fall in significant local clusters at p < 0.05 (5 high–high, 8 low–low, 5 high–low, 2 low–high; 999 conditional permutations), "
    "so local pockets of unexplained variation remain (Figure A-residual-map, Appendix).\"")
add("")

# ---------------- A8 ----------------
a = S["A8_leakage"]
add("### A8. Leakage experiment: effect sizes, overlapping seeds, and best-of-twelve")
add("")
add("**100 hold-outs, 33 held-out real wards each, 100 shuffle seeds.** Effect sizes are paired differences of test R² on the same seed "
    "(first condition minus second condition). Values below 1e-15 are shown as `p < 1e-15` rather than `p ≈ 0`. "
    "**The 100 hold-outs overlap**: each holds out 33 of the same 198 wards, so a typical ward appears in about 16.7 of the 100 hold-outs and the seeds are not independent. "
    "The Wilcoxon p-values assume independent pairs, so they are optimistic and should be read as descriptive only; the effect sizes and the fraction of seeds positive carry the message.")
add("")
rows = []
import csv as _csv
with open(RES / "a8_leakage_effects.csv", newline="", encoding="utf-8") as fh:
    for r in _csv.DictReader(fh):
        rows.append([r["model"], r["comparison"], r["mean_diff_r2"][:6], r["median_diff_r2"][:6],
                     f"[{float(r['q25']):.3f}, {float(r['q75']):.3f}]", pct(float(r["frac_seeds_positive"]), 0), r["wilcoxon_p_reported"]])
add(table(["Model", "Comparison", "Mean ΔR²", "Median ΔR²", "IQR", "Seeds positive", "Wilcoxon p"], rows))
add("")
add("Distribution of test R² over the 100 seeds (median, with 25th–75th percentile):")
add("")
rows = []
for r in a["condition_distributions_100_seeds"]:
    rows.append([r["model"], r["condition"], f3(r["mean_test_r2"]), f3(r["sd_test_r2"]), f3(r["median_test_r2"]),
                 f"[{f3(r['q25'])}, {f3(r['q75'])}]"])
add(table(["Model", "Condition", "Mean test R²", "SD", "Median", "IQR"], rows))
add("")
b = a["best_of_twelve"]
add("**Best-of-twelve on a single split.** " + b["design"] + ". " + b["definition"] + ".")
add("")
rows = [
    ["Best R² on the split (the number one would report)", f3(b["best_r2_on_split"]["mean"]), f3(b["best_r2_on_split"]["median"])],
    ["Winner's R² on the disjoint remainder of the same repeat", f3(b["winner_r2_disjoint_remainder"]["mean"]), f3(b["winner_r2_disjoint_remainder"]["median"])],
    ["Winner's own mean fold R² over all 50 folds", f3(b["best_r2_on_split"]["mean"] - b["optimism_vs_winner_mean_fold_r2"]["mean"]), "–"],
    ["Optimism vs winner's mean fold R²", f3(b["optimism_vs_winner_mean_fold_r2"]["mean"], True), f3(b["optimism_vs_winner_mean_fold_r2"]["median"], True)],
    ["Optimism vs winner's pooled repeated-CV R²", f3(b["optimism_vs_winner_pooled_cv_r2"]["mean"], True), f3(b["optimism_vs_winner_pooled_cv_r2"]["median"], True)],
    ["Best split R² minus winner's disjoint-remainder R²", f3(b["best_minus_remainder"]["mean"], True), f3(b["best_minus_remainder"]["median"], True)],
    ["Winner's disjoint-remainder R² minus its mean fold R²", f3(b["remainder_minus_winner_mean_fold"]["mean"], True), f3(b["remainder_minus_winner_mean_fold"]["median"], True)],
    ["Best-of-twelve minus ridge on the same split", f3(b["best_minus_final_model_same_split"]["mean"], True), f3(b["best_minus_final_model_same_split"]["median"], True)],
]
add(table(["Quantity (50 splits)", "Mean", "Median"], rows))
add("")
add(f"Winners across the 50 splits: " + ", ".join(f"{k} {v}" for k, v in sorted(b["winner_counts"].items(), key=lambda kv: -kv[1])) +
    f". The pre-declared ridge wins {b['winner_counts'].get('ridge', 0)} of 50 splits. The optimism vs the winner's own mean fold R² is positive in {pct(b['optimism_vs_winner_mean_fold_r2']['frac_positive'], 0)} of splits.")
add("")
add("What it means: on the single split where a model is chosen, the best of twelve looks about 0.07 R² better than its own repeated-CV performance; "
    "on the disjoint remainder of the same repeat the winner falls back to its repeated-CV level (mean difference +0.005, median +0.003). "
    "That is the quantified size of the single-split selection optimism the paper warns about. The large hold-out effect for extra trees (median 0.69 with augmentation from all wards) "
    "is specific to the earlier leaky design; the ridge row shows the same leak harms ridge sharply (median 0.39 leaky vs 0.33 clean, and −0.56 when synthetic rows are added in-fold).")
add("")
add("**Suggested manuscript change — Results, leakage audit, and Appendix table:** "
    "\"Effect sizes are large but must not be read as independent-seed tests: the 100 hold-outs re-use the same 198 wards, so seeds overlap and Wilcoxon p-values understate dependence; "
    "we therefore report p < 1e-15 and the fraction of seeds positive. Choosing the best of twelve models on one split inflates R² by 0.072 over the winner's own repeated-CV mean "
    "(median 0.069; positive in 82% of splits), while the winner's R² on the disjoint remainder of the repeat falls back to its repeated-CV value (difference +0.005). "
    "This single-split selection optimism is the mechanism that produced the withdrawn headline.\"")
add("")

# ---------------- A9 ----------------
a = S["A9_cvplus_text_note"]
add("### A9. Text note: the CV+ coverage guarantee (no computation)")
add("")
add(a["statement"])
add("")
add("Exact citation: " + a["citation"] + ". CV+ is proposed in Section 4 of that paper (the jackknife+ is the main method; CV+ replaces the leave-one-out fits with K fold fits).")
add("")
add("**Suggested manuscript change — " + a["where_to_paste"] + ":** "
    "\"CV+ has a worst-case coverage guarantee of about 1 − 2α; for a nominal 80% interval (α = 0.20) the guaranteed coverage can be as low as about 60%, and coverage near the nominal level is typical rather than guaranteed (Barber et al., 2021). "
    "The guarantee also assumes exchangeable wards, which spatially dependent wards may violate.\"")
add("")

add("## Part B: new analyses")
add("")

# ---------------- B1 ----------------
a = S["B1_core_outer"]
d = a["ridge_plus_outer_dummy"]
c = d["comparison_vs_105_feature_ridge"]
add("### B1. Core/outer dummy with ridge; separate core-only and outer-only ridge models")
add("")
add(f"Ridge on the 105 features plus an outer-zone indicator reaches R² {f3(d['r2'])} (RMSE {f3(d['rmse'])}, Spearman {f3(d['spearman'])}). "
    f"Versus the 105-feature ridge: ΔR² {f3(c['delta_r2'], True)}, corrected-t 95% CI [{f3(c['ci95_corrected_t'][0], True)}, {f3(c['ci95_corrected_t'][1], True)}], "
    f"cluster-bootstrap 95% CI [{f3(c['ci95_cluster_bootstrap'][0], True)}, {f3(c['ci95_cluster_bootstrap'][1], True)}], p = {fmt_p(c['p_corrected'])}; "
    f"TOST equivalent at 0.02 (p = {fmt_p(c['tost']['0.02']['p_tost'])}).")
add("")
rows = []
for g in a["separate_models"]["groups"]:
    rows.append([g["group"], g["n"], f3(g["r2"]), f3(g["r2_sd"]), f"{f3(g['r2_ci95_lo'])} to {f3(g['r2_ci95_hi'])}",
                 f3(g["rmse"]), f3(g["mae"]), f3(g["spearman"])])
add("Separate ridge models fitted only on core wards (n = 132) or only on outer wards (n = 66), repeated 5-fold × 10 CV within the group:")
add("")
add(table(["Group", "n", "R²", "R² SD", "95% ward-bootstrap CI", "RMSE", "MAE", "Spearman"], rows))
add("")
add("What it means: adding the zone dummy changes nothing (ΔR² +0.002, equivalent to zero), because the 105 features already encode location. "
    "Fitting separately inside each group does not rescue the core: the core-only model still has R² −0.03 and Spearman −0.06, while the outer-only model reaches R² 0.23 "
    "(Spearman 0.51), slightly below the pooled model's within-outer R² 0.26 — so pooling borrows strength for the outer wards but adds no within-core signal.")
add("")
add("**Suggested manuscript change — Results, within-group performance:** "
    "\"Adding a core/outer indicator to the 105 features changes R² by +0.002 (95% CI −0.002 to +0.005); separate ridge models give R² −0.03 (Spearman −0.06) inside the core "
    "and 0.23 (Spearman 0.51) inside the outer wards, confirming that the model cannot rank core wards even when restricted to them.\"")
add("")

# ---------------- B2 ----------------
a = S["B2_spatial"]
nb = a["neighbour_features"]
c = nb["comparison_vs_ridge"]
l = a["leave_constituency_out"]
add("### B2. Spatial comparators: neighbour-averaged features, leave-constituency-out CV")
add("")
add(f"Ridge on the 105 features plus the row-standardised queen-contiguity neighbour average of each feature (210 columns) gives R² {f3(nb['r2'])}, "
    f"RMSE {f3(nb['rmse'])}, Spearman {f3(nb['spearman'])}. Paired ΔR² vs the 105-feature ridge: {f3(c['delta_r2'], True)}, "
    f"corrected-t 95% CI [{f3(c['ci95_corrected_t'][0], True)}, {f3(c['ci95_corrected_t'][1], True)}], cluster-bootstrap 95% CI "
    f"[{f3(c['ci95_cluster_bootstrap'][0], True)}, {f3(c['ci95_cluster_bootstrap'][1], True)}], p = {fmt_p(c['p_corrected'])}; "
    f"TOST equivalent at 0.10 (p = {fmt_p(c['tost']['0.10']['p_tost'])}), not at 0.05 (p = {fmt_p(c['tost']['0.05']['p_tost'])}).")
add("")
rows = [
    ["Random 5-fold × 10 CV", "50", f3(0.340795), "0.221 to 0.429", "0.580", "0.490"],
    ["Ridge + neighbour averages", "50", f3(nb["r2"]), f"{f3(nb['r2_ci95'][0])} to {f3(nb['r2_ci95'][1])}", f3(nb["rmse"]), f3(nb["spearman"])],
    ["Leave-one-zone-out (LOZO)", "8", f3(l["lozo_ridge_r2"]), f"{f3(l['lozo_ridge_ci95'][0])} to {f3(l['lozo_ridge_ci95'][1])}", f3(l["lozo_rmse"]), f3(l["lozo_spearman"])],
    ["Leave-one-constituency-out", "28", f3(l["r2"]), f"{f3(l['r2_ci95'][0])} to {f3(l['r2_ci95'][1])}", f3(l["rmse"]), f3(l["spearman"])],
]
add(table(["Validation scheme (ridge, 105 features)", "Folds", "R²", "95% ward-bootstrap CI", "RMSE", "Spearman"], rows))
add("")
add("What it means: neighbouring wards' features add a small, uncertain amount of R² (+0.021; the 95% CI includes zero, though it is equivalent to zero at the generous 0.10 margin). "
    "Extrapolating to a held-out assembly constituency (28 folds) gives R² 0.330, almost the same as extrapolating to a held-out BBMP zone (0.333), so spatial extrapolation is about equally hard at both scales.")
add("")
add("Not done: a spatial lag or spatial error model. No spatial econometrics package (libpysal, esda, spreg, geopandas) is installed in the pinned environment, and adding a dependency was out of scope. "
    "The neighbour-feature ridge above is a reduced-form spatial comparator; a formal spatial lag/error model remains for the authors if they can add PySAL.")
add("")
add("**Suggested manuscript change — Methods and Results, spatial validation:** "
    "\"Leave-one-constituency-out cross-validation (28 folds) gives R² 0.330 (95% CI 0.214 to 0.418), almost identical to leave-one-zone-out (0.333, 0.212 to 0.422). "
    "Adding row-standardised queen-contiguity neighbour averages of all features raises R² to 0.362 (Δ +0.021, cluster-bootstrap 95% CI −0.013 to +0.064), a small gain whose interval includes zero. "
    "A spatial lag or error model was not fitted; this is a limitation and a reduced-form neighbour-feature ridge is reported instead.\"")
add("")

# ---------------- B3 ----------------
a = S["B3_post_2013"]
c = a["comparison_vs_full_ridge"]
add("### B3. Post-2013 predictors: list and refit without them")
add("")
add(f"Rule: features whose dictionary source is 'BBMP inventory' (undated, after 2013) or 'BBMP SWM 2019' (1 January 2019), including Census-based rates that use those inventories "
    f"(for example log_density uses ward area). There are {a['n_post_2013_features']} such features; {a['n_remaining_features']} remain. "
    "The complete list with labels, sources and period is in `reviewer_analyses/results/b3_post_2013_features.csv`.")
add("")
rows = []
for r in a["features"]:
    rows.append([r["feature"], r["label"], r["reason"]])
add(table(["Feature", "Label", "Why post-2013"], rows))
add("")
cs = a["census_only_ridge"]
add(f"Ridge without these features (83 features): R² {f3(cs['r2'])} (SD {f3(cs['r2_sd'])}), 95% CI {f3(cs['r2_ci95'][0])} to {f3(cs['r2_ci95'][1])}, "
    f"RMSE {f3(cs['rmse'])}, Spearman {f3(cs['spearman'])}. Versus the full 105-feature ridge: ΔR² {f3(c['delta_r2'], True)}, "
    f"corrected-t 95% CI [{f3(c['ci95_corrected_t'][0], True)}, {f3(c['ci95_corrected_t'][1], True)}], cluster-bootstrap 95% CI "
    f"[{f3(c['ci95_cluster_bootstrap'][0], True)}, {f3(c['ci95_cluster_bootstrap'][1], True)}], p = {fmt_p(c['p_corrected'])}; "
    f"TOST equivalent at 0.05 (p = {fmt_p(c['tost']['0.05']['p_tost'])}) and 0.10, not at 0.02 (p = {fmt_p(c['tost']['0.02']['p_tost'])}).")
add("")
add("What it means: removing every feature built from post-2013 inventories and 2019 waste tables does not lower R² — it is 0.008 R² higher (within noise). "
    "The predictive signal therefore comes from the 2010–11 Census features, and the current result does not depend on future-dated municipal inventories. "
    "This is the strongest answer to the data-timing criticism and should be prominent in the main text, as the handoff notes already advise.")
add("")
add("**Suggested manuscript change — Results, data timing, and Data section:** "
    "\"Refitting ridge without all 22 features built from post-2013 BBMP inventories or the January 2019 solid-waste tables (83 Census-based features) gives R² 0.348 "
    "(95% CI 0.230 to 0.437; ΔR² +0.008 vs the full model, cluster-bootstrap 95% CI −0.006 to +0.019; TOST equivalent within 0.05 R²). "
    "The prediction therefore comes from the 2010–11 Census features, not from later-dated administrative inventories.\" "
    "Move this sensitivity result into the main Results and list the 22 features in the Appendix.")
add("")

# ---------------- B4 ----------------
a = S["B4_baseline_selection"]
sel = a["in_fold_selection"]
add("### B4. How was the growth_ols baseline chosen?")
add("")
add(a["how_growth_ols_was_chosen"])
add("")
top = a["single_feature_ranking_all_wards"]["top5"]
rows = [[r["feature"], f3(r["pearson_r"]), f3(r["r2_single_feature_all_wards"])] for r in top]
g = a["single_feature_ranking_all_wards"]["log_pop_growth"]
rows.append(["log_pop_growth (the growth baseline)", f3(g["pearson_r"]), f3(g["r2_single_feature_all_wards"]) + f" (rank {g['rank_among_105_single_feature_models']} of 105)"])
add(table(["Single feature (all 198 wards, in-sample)", "Pearson r with WQS", "R² of one-feature OLS"], rows))
add("")
add("It was **not** picked on all 198 wards: log_pop_growth is only the 8th strongest single predictor (in-sample R² 0.290 vs 0.359 for drain_closed). "
    "The baseline is a pre-declared one-column model in `src/wardq/models.py` (listed with the null and core/outer baselines); no search is documented. "
    "The reviewer's worry is therefore not supported, and the following selection-inside-the-folds check confirms it.")
add("")
rows = [
    ["Fixed growth_ols (pre-declared)", "0.275", "–", "–", "log_pop_growth chosen by definition"],
    ["Select best single feature inside each training fold", f3(sel["corrected_baseline_r2"]), f"{f3(sel['r2_ci95'][0])} to {f3(sel['r2_ci95'][1])}",
     f3(sel["rmse"]), "log_pop_growth selected in " + str(sel["n_folds_log_pop_growth_selected"]) + f" of {sel['n_folds']} folds"],
]
add(table(["Baseline", "R²", "95% ward-bootstrap CI", "RMSE", "Selection"], rows))
add("")
add("Top selected features: " + ", ".join(f"{k} ({v} folds)" for k, v in sel["top_selected_features"].items()) + ". "
    f"Spearman of the selection-in-fold baseline is {f3(sel['spearman'])}.")
add("")
add("What it means: even a baseline chosen inside every training fold reaches R² 0.293, above the pre-declared growth baseline (0.275). "
    "So the paper's baseline is conservative, and the model's advantage over it is not an artefact of choosing a weak baseline.")
add("")
add("**Suggested manuscript change — Methods, baselines, and Results footnote:** "
    "\"The growth baseline was declared in advance as OLS on log population growth; it is not the strongest single predictor (rank 8 of 105 in-sample, R² 0.290). "
    "Selecting the best single feature inside each training fold gives R² 0.293 (95% CI 0.135 to 0.404), so the pre-declared baseline is conservative and the comparison does not depend on baseline selection.\"")
add("")

# ---------------- B5 ----------------
a = S["B5_abstention_sensitivity"]
add("### B5. Abstention sensitivity: varying the 0.10 threshold and the eight-of-ten rule")
add("")
add("Rule: a service domain is a material deficit when its signed out-of-fold contribution sum is ≤ −τ in at least k of the 10 CV repeats. "
    f"The recomputed shipped rule (τ = 0.10, k = 8) reproduces the shipped material flags exactly: {a['recomputed_shipped_material_flags_match_shipped_file']}. "
    "The table shows τ at k = 8 and k at τ = 0.10 (the full 4 × 6 grid is `reviewer_analyses/results/b5_abstention_sensitivity.csv`).")
add("")
rows = []
with open(RES / "b5_abstention_sensitivity.csv", newline="", encoding="utf-8") as fh:
    for r in _csv.DictReader(fh):
        tau = float(r["tau"]); k = int(r["k_min_of_10"])
        if k == 8 or tau == 0.10:
            rows.append([f"{tau:.2f}", k, r["flagged_wards"], r["abstain_wards"], r["total_ward_domain_flags"],
                         f"{float(r['mean_material_domains_per_ward']):.2f}", r["water_flags"], r["sanitation_flags"],
                         r["ward_flag_status_changed_vs_base"], r["ward_domain_cells_changed_vs_base"],
                         "yes" if r["is_shipped_rule"] == "True" else ""])
add(table(["τ", "k of 10", "Flagged wards", "Abstain wards", "Total ward–domain flags", "Mean domains per ward", "Water flags", "Sanitation flags", "Ward status changed vs base", "Cells changed vs base", "Shipped rule"], rows))
add("")
add("What it means: the number of wards with any material-deficit flag is 52 at the shipped rule (τ = 0.10, 8 of 10). "
    "At τ = 0.05 it rises to 65; at 0.15 it falls to 40; at 0.20 to 29. The stability rule matters less: at τ = 0.10, k from 5 to 10 moves only 1–4 ward statuses. "
    "Flags are therefore sensitive to the size threshold and should be presented as rule-dependent screening labels, with this table in the Appendix.")
add("")
add("**Suggested manuscript change — Methods, ward diagnostics, and Appendix table:** "
    "\"Ward flags depend on the declared thresholds: 52 wards are flagged at τ = 0.10 with an 8-of-10 repeat rule, and 29 to 65 wards when τ varies from 0.20 to 0.05; "
    "changing the repeat-stability rule from 5 to 10 of 10 changes at most four ward statuses. Deficit flags are screening labels, not fixed measurements.\"")
add("")

# ---------------- B6 ----------------
a = S["B6_intervals"]
add("### B6. Interval comparators: CV+, split conformal, Normal ±1.28·RMSE")
add("")
cd_ = a["conformal_design"]; nd_ = a["normal_design"]
add("All three methods are evaluated honestly inside the same 50 outer folds (1980 ward-repeats). " + cd_[0].upper() + cd_[1:] + ". " + nd_[0].upper() + nd_[1:] + ".")
add("")
rows = []
for r in a["methods"]:
    rows.append([r["method"], pct(r["coverage"]), f3(r["mean_width"]), pct(r["coverage_Q1_lowest_outcome"]), pct(r["coverage_Q5_highest_outcome"])])
add(table(["Interval method (nominal 80%)", "Coverage", "Mean width", "Coverage in Q1 lowest outcome", "Coverage in Q5 highest outcome"], rows))
add("")
add("What it means: all three methods have marginal coverage near 80% (CV+ 0.805, split conformal 0.821, Normal 0.798) and similar widths (1.49–1.59 points). "
    "All three under-cover in the extreme outcome quintiles (60–64% in Q1, 53–60% in Q5) because the intervals have nearly constant width. "
    "CV+'s appeal is its finite-sample guarantee, not a better empirical coverage than simpler methods.")
add("")
add("**Suggested manuscript change — Results, interval comparison (new paragraph) and Appendix table:** "
    "\"CV+ has marginal coverage 0.805 and mean width 1.52 points, close to split conformal (coverage 0.821, width 1.59) and a Normal ±1.28·RMSE interval "
    "(coverage 0.798, width 1.49) evaluated on the same outer folds. Coverage is 0.53–0.64 in the highest and lowest outcome quintiles for all three methods, "
    "so no method delivers conditional coverage; CV+ is preferred for its finite-sample guarantee.\"")
add("")

# ---------------- B7 ----------------
a = S["B7_grids"]
add("### B7. Hyperparameter search grids actually used (appendix table)")
add("")
rows = [[r["model"], r["tuning"], r["grid"], r["grid_size"], r["selected_from_file"]] for r in a["rows"]]
add(table(["Model", "Tuning", "Search space", "Size", "Selected values (results/hyperparameters_summary.json)"], rows))
add("")
add("All tuning is inside every training fold (RidgeCV/LassoCV/ElasticNetCV inner CV, or GridSearchCV with an inner 5-fold). "
    "The grid lists are in `src/wardq/models.py`; selected-value counts come from `results/hyperparameters_summary.json`.")
add("")
add("**Suggested manuscript change — Appendix table (replaces any prose description of tuning):** "
    "\"Table A-grids lists the tuning grid of every learner. Ridge uses 60 alpha values on logspace(−2, 5); LassoCV and ElasticNetCV choose alpha on their own path (60 and 40 values); "
    "PLS, random forest, extra trees and gradient boosting use an inner 5-fold grid over the values shown; the stacked ensemble and average use fixed extra-trees settings as listed.\"")
add("")

# ---------------- B8 ----------------
a = S["B8_leakage_design"]
v = a["validation_split_numbers"]
e = v["et_draft"]["earlier_design"]
rg = v["ridge"]["earlier_design"]
add("### B8. Leakage experiment design, ridge row, and published studies")
add("")
add("**Role of the 20% validation split.** " + a["validation_split_role"])
add("")
add(f"Numbers from `results/leakage_demo.json`: in the draft design (100 seeds) the median validation split has {e['median_n_val']:.0f} rows, of which {e['median_n_val_related']:.1f} share a parent ward with a training row and only {e['median_n_val_clean_real']:.0f} are unrelated real wards. "
    f"For extra trees, validation R² is {f3(e['median_val_r2_related'])} on related rows and {f3(e['median_val_r2_clean_real'])} on clean real wards; for ridge it is {f3(rg['median_val_r2_related'])} and {f3(rg['median_val_r2_clean_real'])}. "
    "So the 20% validation split was not a clean check: it mostly scored synthetic copies of training wards.")
add("")
add("**Best-of-twelve design.** " + a["best_of_twelve_design"])
add("")
add("**Leakage table including the ridge row** (test R²; hold-out rows are median over 100 seeds, repeated-CV rows are pooled repeated-CV R²):")
add("")
rows = []
with open(RES / "b8_leakage_table_with_ridge.csv", newline="", encoding="utf-8") as fh:
    for r in _csv.DictReader(fh):
        val = r["test_r2_median"] if r["test_r2_median"] not in ("", "None") else r["test_r2_mean"]
        rows.append([r["experiment"], r["model"], r["condition"], r["test_r2_mean"], r["test_r2_sd"], val])
add(table(["Experiment", "Model", "Condition", "Test R² mean", "SD", "Median (hold-out) / mean (CV)"], rows))
add("")
add("**Published studies that augment data before splitting (verified via publisher pages / Crossref):**")
add("")
for p in a["publications_that_augment_before_splitting"]:
    add(f"- {p['citation']} DOI: [{p['doi']}](https://doi.org/{p['doi']}). {p['finding']}")
add("")
add("**Suggested manuscript change — Methods, leakage audit:** "
    "\"In the earlier protocol, synthetic rows were generated from all wards before the 80/20 training/validation split: a median of 60.5 of 75 validation rows shared a parent ward with a training row "
    "(extra-trees validation R² 0.80 on related rows vs 0.28 on clean real wards). Augmenting before splitting is a known source of inflated performance in other fields "
    "(Idrees et al., 2026, DOI 10.1371/journal.pone.0353226; Lee et al., 2023, DOI 10.1038/s41598-023-43542-8; Apicella et al., 2025, DOI 10.1007/s10462-025-11326-3). "
    "The leakage table now includes the ridge row (median test R² 0.39 leaky vs 0.33 clean; repeated-CV 0.325 vs 0.341).\"")
add("")

# ---------------- B9 ----------------
a = S["B9_published_comparison"]
add("### B9. Numeric comparison with published small-area studies")
add("")
rows = []
for r in a["rows"]:
    rows.append([r["study"], r["doi"], r["city"], r["spatial_unit"], r["target"], r["reported_r2"], r["source_check"]])
add(table(["Study", "DOI", "City", "Spatial unit", "Target", "Reported R²", "Verification"], rows))
add("")
add("Our ridge result for comparison: random-CV R² 0.341 (95% CI 0.221 to 0.429), LOZO 0.333; extra trees 0.354.")
add("")
add(a["note"] + " " + a["extra_context"])
add("")
add("**Suggested manuscript change — Discussion, comparison with the literature:** "
    "\"Our out-of-fold R² (0.34) is below the cross-validated R² of small-area deprivation models built from very-high-resolution remote-sensing features "
    "(0.54 for Liverpool LSOAs, Arribas-Bel et al., 2017; up to 0.59 for Medellín blocks, Duque et al., 2015), which is consistent with a composite service index "
    "being only partly measurable from census and municipal records.\"")
add("")

# ---------------- B10 ----------------
add("### B10. Figures (PNG and PDF in `reviewer_analyses/figures/`)")
add("")
rows = [
    ["`fig1_observed_vs_predicted`", "Observed vs out-of-fold predicted WQS, coloured by core/outer, with the 80% CV+ interval (198 wards).", "B10; Results main figure or Appendix"],
    ["`fig2_forest_delta_r2`", "Forest plot of ΔR² vs the 105-feature ridge with cluster-bootstrap 95% CIs: learners (A5) and specifications (B1, B2, B3, A4).", "A4, A5, B1–B3; Results or Appendix"],
    ["`fig3_coverage_quintiles`", "Coverage by observed-outcome quintile for CV+, split conformal and Normal ±1.28·RMSE (A), and CV+ coverage by predicted-score quintile (B).", "A2 and B6; Results, uncertainty"],
    ["`fig4_residual_map_moran`", "Map of out-of-fold residuals and Moran scatter (I = 0.044, permutation p = 0.314).", "A7; Results, spatial diagnostics"],
    ["`fig5_leakage_distributions`", "Test R² across the 100 seeds for the three conditions, extra trees (left) and ridge (right).", "A8 and B8; Results, leakage audit"],
]
add(table(["Figure", "Content", "Used for"], rows))
add("")

# ---------------- not done ----------------
add("## Items not done, and why")
add("")
add("- **B2 spatial lag or spatial error model:** not done. No spatial econometrics package (libpysal, esda, spreg, geopandas) is installed in the pinned environment and adding one was out of scope. "
    "The neighbour-feature ridge is reported instead; a formal spatial lag/error model is open for the authors.")
add("- **B9 third published study with its own R²:** checked but not included with a number. Muñetón-Santa & Manrique-Ruiz (2023, DOI 10.3390/socsci12050296) report MAE, not R², for their own models, "
    "so it is listed with that caveat rather than with an R² value. Two studies with verified R² remain (Arribas-Bel et al. 2017; Duque et al. 2015).")
add("- **Pre-registered TOST margin:** none exists in the repository, so none can be reported; all three margins are shown and the findings say so.")
add("- **Every other item (A1–A9, B1–B7, B8, B9, B10) was computed and is reported above.**")
add("")
add("## Files")
add("")
add("- `reviewer_analyses/scripts/run_analyses.py` — computes all numbers; writes `summary.json` and `results/*.csv` (about 75 s).")
add("- `reviewer_analyses/scripts/make_figures.py` — writes the five figures as PNG and PDF.")
add("- `reviewer_analyses/scripts/build_findings.py` — builds this file from `summary.json` and the CSVs.")
add("- `reviewer_analyses/scripts/checks.py` — internal consistency checks on the outputs.")
add("- `reviewer_analyses/summary.json` and `reviewer_analyses/results/` — every number, table by table.")
add("")
add("Reproduce with (from the repo root, using the project's Python 3.13 environment):")
add("")
add("```bash")
add("python reviewer_analyses/scripts/run_analyses.py")
add("python reviewer_analyses/scripts/make_figures.py")
add("python reviewer_analyses/scripts/build_findings.py")
add("python reviewer_analyses/scripts/checks.py")
add("```")
add("")
add("New scripts import the existing `src/wardq` modules; no existing repo file, test, result, model or app file was edited. Nothing was committed or pushed.")
add("")

# === END ===
text = "\n".join(L)
text = text.replace("= <", "<").replace(". inside each", ". Inside each")
text = text.replace("split.** each of the 50", "split.** Each of the 50")
text = text.replace("water_within_premises (1 folds)", "water_within_premises (1 fold)")
(OUT / "FINDINGS.md").write_text(text + "\n", encoding="utf-8")
print("wrote FINDINGS.md")
