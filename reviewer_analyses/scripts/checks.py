"""Internal checks on the reviewer-response outputs (kept inside reviewer_analyses/, not in tests/).

Run:  python reviewer_analyses/scripts/checks.py
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "reviewer_analyses"
RES = OUT / "results"
S = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def close(a, b, tol=1e-4):
    assert abs(a - b) <= tol, (a, b)


# keys
for k in ("A1_group_spread", "A2_coverage_by_prediction", "A3_abstention_validation", "A4_component_models",
          "A5_paired_delta_tost", "A6_within_group_ci", "A7_spatial_residuals", "A8_leakage",
          "A9_cvplus_text_note", "B1_core_outer", "B2_spatial", "B3_post_2013", "B4_baseline_selection",
          "B5_abstention_sensitivity", "B6_intervals", "B7_grids", "B8_leakage_design", "B9_published_comparison"):
    assert k in S, k

# A1
a = S["A1_group_spread"]
assert sum(g["n"] for g in a["groups"]) == 198
close(a["within_group_variance_share"] + a["between_group_variance_share"], 1.0, 1e-9)
close(a["groups"][0]["sd_wqs"], 0.515386, 1e-5)
close(a["headline_within_group_skill"]["core"]["r2_around_group_mean"],
      metrics["within_group"]["core"]["r2_around_group_mean"], 1e-6)
close(a["headline_within_group_skill"]["outer"]["r2_around_group_mean"],
      metrics["within_group"]["outer"]["r2_around_group_mean"], 1e-6)

# A2
a = S["A2_coverage_by_prediction"]
assert sum(r["n_wards"] for r in a["by_predicted_quintile"]) == 198
assert sum(r["n_wards"] for r in a["by_predicted_decile"]) == 198
assert sum(r["n_wards"] for r in a["by_leverage_quartile"]) == 198
close(a["overall_all_repeat_coverage"], metrics["intervals"]["coverage"], 1e-6)
close(a["overall_all_repeat_width"], metrics["intervals"]["mean_width"], 1e-4)
assert all(0.0 <= r["coverage_all_repeats"] <= 1.0 for r in a["by_predicted_quintile"])

# A3
a = S["A3_abstention_validation"]
assert len(a["domains"]) == 2
for d in a["domains"]:
    assert d["tp"] <= d["n_flagged"] and d["tp"] <= d["n_bottom_quintile"]
    close(d["precision_bottom_quintile_rule"], d["tp"] / d["n_flagged"], 1e-6)

# A4
a = S["A4_component_models"]
assert len(a["components"]) == 5
close(a["components"][4]["r2"], 0.561444, 1e-4)

# A5
a = S["A5_paired_delta_tost"]
assert len(a["comparisons"]) == 6
for r in a["comparisons"]:
    close(r["delta_r2_ridge_minus_comparator"], r["r2_ridge"] - r["r2_comparator"], 1e-5)
    assert r["delta_ci95_cluster_lo"] <= r["delta_r2_ridge_minus_comparator"] <= r["delta_ci95_cluster_hi"]

# A6
a = S["A6_within_group_ci"]
assert [g["n"] for g in a["groups"]] == [132, 66]
for g in a["groups"]:
    assert g["r2_ward_boot_lo"] <= g["r2_around_group_mean"] <= g["r2_ward_boot_hi"]

# A7
a = S["A7_spatial_residuals"]
assert len(a["morans_i"]) == 3
assert a["weights"]["rows_sum_to_one"] is True
l = a["lisa"]
assert sum(l["counts_p_lt_0.05"].values()) == l["total_significant_p_lt_0.05"]
assert sum(l["all_type_counts"].values()) == 198

# A8
a = S["A8_leakage"]
b = a["best_of_twelve"]
assert b["n_splits"] == 50
close(b["best_r2_on_split"]["mean"] - b["optimism_vs_winner_mean_fold_r2"]["mean"], 0.318650, 1e-3)
assert sum(b["winner_counts"].values()) == 50
for r in a["effect_sizes_holdout"]:
    if r["wilcoxon_p_numeric"] < 1e-15:
        assert r["wilcoxon_p_reported"] == "< 1e-15"

# B1
a = S["B1_core_outer"]
assert [g["n"] for g in a["separate_models"]["groups"]] == [132, 66]
assert a["ridge_plus_outer_dummy"]["comparison_vs_105_feature_ridge"]["tost"]["0.02"]["equivalent_5pct"] is True

# B2
a = S["B2_spatial"]
assert a["spatial_lag_or_error_model"]["done"] is False
assert a["leave_constituency_out"]["n_folds"] == 28
assert 0.2 < a["leave_constituency_out"]["r2"] < 0.5

# B3
a = S["B3_post_2013"]
assert a["n_post_2013_features"] == 22 and a["n_remaining_features"] == 83
assert len(a["features"]) == 22

# B4
a = S["B4_baseline_selection"]
assert a["was_log_pop_growth_the_best_single_predictor_on_all_198_wards"] is False
assert a["in_fold_selection"]["n_folds_log_pop_growth_selected"] == 0
assert a["single_feature_ranking_all_wards"]["log_pop_growth"]["rank_among_105_single_feature_models"] == 8

# B5
a = S["B5_abstention_sensitivity"]
assert a["recomputed_shipped_material_flags_match_shipped_file"] is True
shipped = [r for r in a["rows"] if r["is_shipped_rule"]]
assert len(shipped) == 1 and shipped[0]["flagged_wards"] == 52
assert len(a["rows"]) == 24

# B6
a = S["B6_intervals"]
assert len(a["methods"]) == 4
close(a["methods"][0]["coverage"], metrics["intervals"]["coverage"], 1e-5)
assert 0.75 <= a["methods"][2]["coverage"] <= 0.85  # split conformal near nominal
assert 0.75 <= a["methods"][3]["coverage"] <= 0.85  # Normal near nominal

# B7 / B8 / B9
assert len(S["B7_grids"]["rows"]) == 9
assert any("ridge" in str(r).lower() for r in S["B8_leakage_design"]["leakage_table_with_ridge"])
assert len(S["B8_leakage_design"]["publications_that_augment_before_splitting"]) == 3
assert all(len(p["doi"]) > 8 for p in S["B8_leakage_design"]["publications_that_augment_before_splitting"])
assert len(S["B9_published_comparison"]["rows"]) == 3

# figures
for name in ("fig1_observed_vs_predicted", "fig2_forest_delta_r2", "fig3_coverage_quintiles",
             "fig4_residual_map_moran", "fig5_leakage_distributions"):
    for ext in ("png", "pdf"):
        p = OUT / "figures" / f"{name}.{ext}"
        assert p.exists() and p.stat().st_size > 5000, p

# findings file
text = (OUT / "FINDINGS.md").read_text(encoding="utf-8")
for tag in ("A1.", "A2.", "A3.", "A4.", "A5.", "A6.", "A7.", "A8.", "A9.", "B1.", "B2.", "B3.", "B4.", "B5.",
            "B6.", "B7.", "B8.", "B9.", "B10.", "not done"):
    assert tag in text, f"FINDINGS.md lacks section {tag}"
assert str(ROOT) not in text and str(ROOT) not in (OUT / "summary.json").read_text(encoding="utf-8")
assert "p < 1e-15" in text and "overlap" in text

print("all checks passed")
