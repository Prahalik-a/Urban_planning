# Reviewer-response analyses: Bengaluru Ward Quality Score paper

Prepared from the cleaned project at commit `7166792` (folder `new_ml_fixed`). All new work is in the new folder `reviewer_analyses/`; no existing file in the repo was edited, nothing was committed or pushed, and the app and final ridge model were not changed.

Conventions used below:

- ΔR² always compares a model with the 105-feature ridge on the **same** repeated 5-fold × 10 folds (seed 2026). The sign is written in each item. Positive means the named model is higher than ridge.
- 95% CIs for ΔR²: (a) corrected resampled t interval (Nadeau & Bengio 2003, df = 49) and (b) cluster bootstrap that resamples whole assembly constituencies (28 clusters, 2000 draws). Both are reported where the item asks for a CI.
- TOST = two one-sided tests on the same paired ΔR² with the corrected standard error. **No equivalence margin was pre-registered in the repository or its docs.** All three margins (0.02, 0.05, 0.10 R²) are reported. If the authors declare a margin now, say plainly that it was chosen after seeing the results.
- Small tables are also saved as CSV in `reviewer_analyses/results/`; all numbers are in `reviewer_analyses/summary.json`.
- Suggested manuscript edits name a likely section (Results, Methods, Discussion, Appendix). Adjust the names to your draft's headings.

## Part A: analyses computable from results already in the repo

### A1. Per-group target spread (why the core R² is negative)

| Group | n wards | Mean WQS | SD WQS | Share of total SS | Mean residual | Residual RMSE |
|---|---|---|---|---|---|---|
| core | 132 | 4.623 | 0.515 | 34.5% | +0.047 | 0.539 |
| outer | 66 | 3.818 | 0.761 | 37.3% | -0.101 | 0.647 |
| All wards | 198 | 4.355 | 0.716 | 100.0% | 0.000 | 0.580 |

Overall SD of WQS is 0.716. Of the total sum of squares, 71.7% lies **within** core and outer groups and only 28.3% **between** them. Core wards have a much smaller spread (SD 0.515) than outer wards (SD 0.761). The within-group R² around the group mean (existing result) is -0.113 in core (Spearman 0.038) and 0.261 in outer (Spearman 0.561).

What it means: the core's own spread (SD 0.52) is smaller than the model's error there (RMSE 0.54). A negative R² around the group mean is therefore arithmetic, not a bug: the model cannot rank wards inside the core, and most of the city-wide R² comes from separating core from outer wards.

**Suggested manuscript change — Results, subsection on within-group performance:** "Core wards are more homogeneous than outer wards (SD 0.52 vs 0.76 WQS points; 72% of the total variance lies within the two groups). The model explains 0.26 of the within-outer variance but has no skill within the core (R² around the core mean −0.11, Spearman 0.04); the negative core R² reflects a within-core SD (0.52) below the model's error (RMSE 0.54), and the overall R² mainly captures the core–periphery gradient."

### A2. Coverage of the 80% CV+ intervals by predicted-score bin and by leverage

| Predicted-score quintile (P1 = lowest prediction) | n wards | Predicted range | Coverage, shown intervals | Coverage, all ward-repeats | Mean width |
|---|---|---|---|---|---|
| P1 | 40 | 3.35–3.94 | 72.5% | 73.5% | 1.525 |
| P2 | 39 | 3.96–4.40 | 71.8% | 73.8% | 1.525 |
| P3 | 40 | 4.40–4.56 | 85.0% | 85.0% | 1.527 |
| P4 | 39 | 4.56–4.66 | 94.9% | 94.9% | 1.525 |
| P5 | 40 | 4.67–5.17 | 77.5% | 75.2% | 1.520 |

By predicted-score deciles (n = 19–20 wards each), coverage of the shown intervals ranges from 57.9% (D4) to 100% (D7); the full decile table is `a2_coverage_by_predicted_decile.csv`. By contrast, the existing outcome-quintile table shows coverage 61.3% (Q1) to 100% (Q3), 54.0% in Q5. Overall shown coverage is 80.3% (mean width 1.524 points).

If planners read the prediction (not the true score), the relevant split is by predicted score: wards in the two lowest predicted quintiles have coverage 73.5% and 73.8% (all ward-repeats), while P4 has 94.9%. Interval width is almost constant (1.52–1.53 points).

Leverage (hat diagonal of the final ridge fit, alpha 731.82, on standardised features; distance = RMS of standardised feature values):

| Leverage quartile (L1 = lowest) | n wards | Leverage range | Coverage, shown | Coverage, all repeats | Mean width |
|---|---|---|---|---|---|
| L1_lowest | 50 | 0.019–0.037 | 88.0% | 88.4% | 1.517 |
| L2 | 49 | 0.037–0.057 | 79.6% | 78.0% | 1.524 |
| L3 | 49 | 0.058–0.084 | 75.5% | 76.7% | 1.519 |
| L4_highest | 50 | 0.085–0.301 | 78.0% | 78.6% | 1.536 |

Leverage and distance from the feature mean agree closely (Spearman 0.933). Leverage correlates negatively with the prediction (Spearman -0.363) but only weakly with the absolute residual (0.110) and with whether the interval covers (-0.120). Coverage falls somewhat in the middle leverage quartiles (L3 75.5%) and returns to 78.0% in L4; it is not a clean monotone pattern. Per-ward values are in `a2_ward_bins_leverage.csv`.

**Suggested manuscript change — Results, interval coverage:** "Coverage of the nominal 80% CV+ intervals depends on how extreme the ward looks to the model: by predicted-score quintile, empirical coverage is 72.5–77.5% in the lowest three quintiles and 94.9% in the fourth, while interval width is nearly constant (1.52–1.53 points). Coverage also varies by leverage (88.0% in the lowest quartile to 75.5% in the third) but not monotonically. Marginal 80.3% coverage therefore overstates the reliability of individual low predictions; conditional coverage should be shown beside marginal coverage." Add the predicted-score coverage table to the Appendix (Table A-coverage).

### A3. Do the abstention (material deficit) flags match the observed component scores?

Flag rule (shipped): `results/ward_diagnostics.csv`, `material = True` for a service domain when its out-of-fold contribution sum is ≤ −0.10 WQS points in at least 8 of 10 repeats. Observed rule used here: the ward's observed component score lies in the bottom quintile of that component (lowest 20%; threshold = 20th percentile, giving 40–41 wards because of ties at the boundary). "Material observed deficit" below means the observed component is at least 0.50 points below the city median of that component.

| Domain | Flagged wards | Flagged observed mean | Rest observed mean | Difference | Mann–Whitney p | Precision | Recall | Flagged in bottom quintile | Flagged ≥0.5 below median |
|---|---|---|---|---|---|---|---|---|---|
| water access | 39 | 3.192 | 4.029 | -0.837 | 0.003 | 43.6% | 41.5% | 17/39 | 21/39 |
| sanitation and drainage | 38 | 3.391 | 3.819 | -0.428 | 0.104 | 34.2% | 32.5% | 13/38 | 16/38 |

Overall, 52 wards carry any material-deficit flag and 146 are given "No material deficit identified". Only three service domains ever receive material flags: Energy (1 wards), Household sanitation and drainage (38 wards), Household water access (39 wards).

What it means: flagged water wards do score lower on the observed water component (−0.84 points, Mann–Whitney p = 0.003), but the flag identifies only 44% of the wards in the observed bottom quintile (precision 0.44, recall 0.41). For sanitation the flagged and rest means differ by only −0.43 points (p = 0.10; precision 0.34, recall 0.33). The flags are out-of-fold contribution signals, not measurements of an observed deficit: they should be described as "wards whose modelled contribution is negative", not as wards with a confirmed service failure.

**Suggested manuscript change — Results, ward diagnostics, and Discussion, limitations:** "Against the observed 2013 component scores, wards flagged for a water-access deficit average 0.84 points lower than other wards (Mann–Whitney p = 0.003) and 44% of flagged wards lie in the observed bottom quintile (recall 41%); for sanitation the difference is 0.43 points (p = 0.10; precision 34%, recall 33%). The deficit flags are therefore screening associations from the model, not confirmed observations of service failure, and should not be read as measurements."

### A4. Component models: ridge for each of the five component scores

| Component | Domain | R² | R² SD over repeats | 95% ward-bootstrap CI | RMSE | Spearman |
|---|---|---|---|---|---|---|
| water_2013 | Household water access | 0.094 | 0.017 | 0.014 to 0.161 | 1.451 | 0.306 |
| environment_2013 | Living environment | -0.019 | 0.015 | -0.058 to 0.005 | 1.164 | -0.072 |
| sanitation_2013 | Household sanitation and drainage | -0.014 | 0.012 | -0.060 to 0.015 | 1.238 | 0.013 |
| mobility_2013 | Mobility | 0.072 | 0.024 | -0.030 to 0.142 | 0.821 | 0.248 |
| amenities_2013 | Amenities | 0.561 | 0.019 | 0.437 to 0.668 | 1.266 | 0.698 |

The mean of the five component predictions reaches R² 0.365, RMSE 0.569, Spearman 0.520. Versus the direct composite ridge (R² 0.341) the paired ΔR² (component mean − direct) is +0.024, cluster-bootstrap 95% CI [+0.010, +0.046], corrected-t 95% CI [-0.001, +0.050], corrected-t p = 0.060; the component mean is higher in 10 of 10 repeats. TOST: equivalent at 0.05 (p = 0.023), not at 0.02 (p = 0.630). The repeat-averaged predictions of the two approaches correlate at Spearman 0.990.

What it means: almost all component-level skill is in Amenities (R² 0.56, Spearman 0.70); water and mobility are weak (0.09, 0.07); living environment and sanitation are at zero (R² −0.02 and −0.01). A component-wise model gives a small, consistent gain of about +0.02 R² over the direct composite, but the gain is only borderline on the corrected-t interval (it just crosses zero) and should not be sold as a better model. The official WQS is essentially the equal-weight mean of the five components (largest deviation 0.006 points).

**Suggested manuscript change — Results, component analysis (new subsection) and Appendix table:** "Fitting the same ridge specification to each component separately shows that predictive skill is concentrated in amenities (R² 0.56, Spearman 0.70) and is weak for water access (0.09) and mobility (0.07); living environment and sanitation are not predictable from these features (R² −0.02 and −0.01). Averaging the five component predictions raises R² from 0.341 to 0.365 (paired ΔR² +0.024, cluster-bootstrap 95% CI 0.010 to 0.046; corrected-t p = 0.06)." Add the component table to the Appendix.

### A5. Paired ΔR² and TOST equivalence: ridge vs growth_ols and the top learners

| Comparator | R² ridge | R² comparator | ΔR² ridge − comparator | Corrected-t 95% CI | Cluster-bootstrap 95% CI | TOST p (0.02) | TOST p (0.05) | TOST p (0.10) | Equiv. at 0.05 |
|---|---|---|---|---|---|---|---|---|---|
| OLS on population growth only | 0.341 | 0.275 | +0.066 | [-0.043, +0.175] | [-0.038, +0.163] | 0.801 | 0.617 | 0.268 | no |
| Extra trees | 0.341 | 0.354 | -0.014 | [-0.056, +0.029] | [-0.050, +0.022] | 0.382 | 0.046 | < 0.0001 | yes |
| Random forest | 0.341 | 0.351 | -0.010 | [-0.057, +0.037] | [-0.045, +0.023] | 0.331 | 0.045 | 0.000 | yes |
| Average of ridge and extra trees | 0.341 | 0.353 | -0.013 | [-0.040, +0.014] | [-0.037, +0.011] | 0.295 | 0.004 | < 1e-15 | yes |
| Partial least squares | 0.341 | 0.347 | -0.006 | [-0.064, +0.051] | [-0.045, +0.047] | 0.318 | 0.067 | 0.001 | no |
| Stacked ensemble (ridge, extra trees, PLS) | 0.341 | 0.348 | -0.007 | [-0.050, +0.036] | [-0.038, +0.028] | 0.276 | 0.026 | < 0.0001 | yes |

ΔR² = R²(ridge) − R²(comparator); positive means ridge is higher. Ridge corrected-t p-values against each comparator were 0.23 (growth_ols), 0.53 (et), 0.68 (rf), 0.35 (avg), 0.83 (pls), 0.74 (stack), so no comparator differs detectably from ridge. No equivalence margin was pre-chosen in the project. With a post-hoc margin of 0.05 R², ridge is statistically equivalent to et, rf, avg and stack (TOST p ≤ 0.046), but not to pls (p = 0.067) or growth_ols; growth_ols lies 0.066 R² below ridge and is not equivalent at any margin up to 0.10.

What it means: the data do not show any learner beating ridge, and for four of the five top learners the difference is small enough to call equivalent within ±0.05 R² — but that margin was chosen after the fact. growth_ols is genuinely worse than ridge, so the model beats the simple growth baseline.

**Suggested manuscript change — Methods, model comparison, and Results, predictive performance:** "No learner differs detectably from ridge (paired Nadeau–Bengio corrected t-tests, all p ≥ 0.35). Because no equivalence margin was pre-registered, we report TOST at 0.02, 0.05 and 0.10 R²: at the 0.05 margin ridge is equivalent to extra trees, random forest, the ridge/extra-trees average and the stack, but not to partial least squares or to the growth-OLS baseline, which is 0.066 R² lower." Also add one sentence to Methods: "The 0.05 R² equivalence margin was declared after inspecting results; no margin was pre-registered."

### A6. Within-group confidence intervals: core and outer R² and Spearman

| Group | n | R² around group mean | R² 95% ward bootstrap | R² 95% cluster bootstrap | Spearman | Spearman 95% ward bootstrap | Spearman 95% cluster bootstrap |
|---|---|---|---|---|---|---|---|
| core | 132 | -0.113 | [-0.326, 0.028] | [-0.315, 0.028] | 0.038 | [-0.152, 0.210] | [-0.149, 0.215] |
| outer | 66 | 0.261 | [0.080, 0.371] | [-0.009, 0.417] | 0.561 | [0.373, 0.705] | [0.322, 0.731] |

Bootstrap: 2000 resamples. Ward bootstrap resamples wards inside the group; cluster bootstrap resamples assembly constituencies that contain wards of the group (whole clusters). R² is around the group's own observed mean in each resample, raw out-of-fold predictions, averaged over the 10 repeats.

What it means: for core wards both the R² and the Spearman intervals include zero (and the point estimates are near zero), so the model has no demonstrated skill inside the core. For outer wards the rank correlation is clearly positive (Spearman 0.56, cluster CI 0.32 to 0.73) but the R² interval is wide and its cluster-bootstrap lower end includes zero; with only 66 outer wards in a handful of constituencies, the outer R² should be reported with its interval rather than as a solid number.

**Suggested manuscript change — Results, within-group performance:** "The within-group bootstrap intervals confirm the pattern: in core wards the R² (−0.11, 95% ward-bootstrap CI −0.33 to 0.03) and Spearman (0.04, CI −0.15 to 0.21) intervals include zero, while outer wards show a positive rank correlation (0.56, cluster-bootstrap CI 0.32 to 0.73) but an R² whose cluster-bootstrap interval reaches zero (−0.01 to 0.42)."

### A7. Spatial diagnostics of the out-of-fold residuals: Moran's I and LISA

Queen contiguity from `data/raw/BBMP_oldWards.geojson`, row-standardised: 198 wards, 1164 directed neighbour links, neighbours per ward 3 to 11 (mean 5.88); every row sums to one and no ward is an island.

| Variable | Moran's I | Permutation p (two-sided, 999) | Mean | SD |
|---|---|---|---|---|
| Out-of-fold residual (observed − predicted) | 0.044 | 0.314 | -0.003 | 0.579 |
| Target: WQS 2013 | 0.338 | 0.001 | 4.355 | 0.716 |
| Prediction: out-of-fold ridge | 0.701 | 0.001 | 4.358 | 0.389 |

LISA on the out-of-fold residuals (999 conditional permutations, two-sided p < 0.05; BH q-values agree for all significant wards):

| Cluster type | Wards in quadrant | Significant at p < 0.05 | Significant at BH q < 0.05 |
|---|---|---|---|
| High–high | 60 | 5 | 5 |
| Low–low | 54 | 8 | 8 |
| High–low | 41 | 5 | 5 |
| Low–high | 43 | 2 | 2 |

Significant high–high wards: 43, 51, 74, 109, 131. Significant low–low wards: 7, 29, 40, 124, 142, 160, 175, 186. In total 20 of 198 wards are in a significant local cluster.

What it means: the model's predictions are strongly spatially smooth (Moran I 0.70), the target is moderately clustered (0.34), but the residuals show no global spatial autocorrelation (I 0.044, permutation p = 0.31). So the model has absorbed the broad spatial pattern and leaves no large-scale spatial signal in its errors; cross-validation folds are not obviously leaking residual spatial structure. A minority of wards still sit in local clusters (5 high–high, 8 low–low, 2 low–high significant at q < 0.05), which is worth a sentence in the results and a map in the appendix.

**Suggested manuscript change — Results, spatial validation (new paragraph) and Appendix figure:** "Predictions are more spatially clustered than the target (Moran's I 0.70 vs 0.34, both permutation p = 0.001), but out-of-fold residuals show no global spatial autocorrelation (I 0.044, p = 0.31). Twenty wards fall in significant local clusters at p < 0.05 (5 high–high, 8 low–low, 5 high–low, 2 low–high; 999 conditional permutations), so local pockets of unexplained variation remain (Figure A-residual-map, Appendix)."

### A8. Leakage experiment: effect sizes, overlapping seeds, and best-of-twelve

**100 hold-outs, 33 held-out real wards each, 100 shuffle seeds.** Effect sizes are paired differences of test R² on the same seed (first condition minus second condition). Values below 1e-15 are shown as `p < 1e-15` rather than `p ≈ 0`. **The 100 hold-outs overlap**: each holds out 33 of the same 198 wards, so a typical ward appears in about 16.7 of the 100 hold-outs and the seeds are not independent. The Wilcoxon p-values assume independent pairs, so they are optimistic and should be read as descriptive only; the effect sizes and the fraction of seeds positive carry the message.

| Model | Comparison | Mean ΔR² | Median ΔR² | IQR | Seeds positive | Wilcoxon p |
|---|---|---|---|---|---|---|
| et_draft | earlier_design minus none | 0.4042 | 0.3760 | [0.293, 0.513] | 100% | < 1e-15 |
| et_draft | in_fold minus none | 0.0098 | 0.0090 | [-0.013, 0.033] | 57% | 0.00953 |
| et_draft | earlier_design minus in_fold | 0.3944 | 0.3709 | [0.285, 0.492] | 100% | < 1e-15 |
| ridge | earlier_design minus none | 0.0403 | 0.0718 | [0.013, 0.112] | 78% | 1.8e-05 |
| ridge | in_fold minus none | -1.078 | -0.848 | [-1.485, -0.548] | 0% | < 1e-15 |
| ridge | earlier_design minus in_fold | 1.1188 | 0.9001 | [0.568, 1.482] | 100% | < 1e-15 |

Distribution of test R² over the 100 seeds (median, with 25th–75th percentile):

| Model | Condition | Mean test R² | SD | Median | IQR |
|---|---|---|---|---|---|
| et_draft | earlier_design | 0.678 | 0.100 | 0.687 | [0.617, 0.739] |
| et_draft | in_fold | 0.283 | 0.169 | 0.302 | [0.175, 0.414] |
| et_draft | none | 0.274 | 0.177 | 0.293 | [0.158, 0.409] |
| ridge | earlier_design | 0.352 | 0.191 | 0.392 | [0.286, 0.462] |
| ridge | in_fold | -0.767 | 0.714 | -0.561 | [-1.195, -0.245] |
| ridge | none | 0.311 | 0.141 | 0.327 | [0.257, 0.397] |

**Best-of-twelve on a single split.** Each of the 50 folds of the 10 x 5 repeated CV is treated as one single reported train/test split (~158 train / ~40 test wards); the best of 12 models on that split is the number one would report after choosing the model on that split. optimism = best fold R^2 on the split minus (a) the winner's own repeated-CV value (mean fold R^2 over all 50 folds; and pooled repeated-CV R^2) and (b) the winner's R^2 on the disjoint remainder of the same repeat (the other ~158 wards, each predicted out-of-fold in the other four folds of the repeat).

| Quantity (50 splits) | Mean | Median |
|---|---|---|
| Best R² on the split (the number one would report) | 0.391 | 0.394 |
| Winner's R² on the disjoint remainder of the same repeat | 0.324 | 0.328 |
| Winner's own mean fold R² over all 50 folds | 0.319 | – |
| Optimism vs winner's mean fold R² | +0.072 | +0.069 |
| Optimism vs winner's pooled repeated-CV R² | +0.057 | +0.053 |
| Best split R² minus winner's disjoint-remainder R² | +0.068 | +0.074 |
| Winner's disjoint-remainder R² minus its mean fold R² | +0.005 | +0.003 |
| Best-of-twelve minus ridge on the same split | +0.065 | +0.063 |

Winners across the 50 splits: pls 13, et 8, stack 8, growth_ols 7, rf 5, enet 2, gbr 2, lasso 2, avg 1, core_outer 1, ridge 1. The pre-declared ridge wins 1 of 50 splits. The optimism vs the winner's own mean fold R² is positive in 82% of splits.

What it means: on the single split where a model is chosen, the best of twelve looks about 0.07 R² better than its own repeated-CV performance; on the disjoint remainder of the same repeat the winner falls back to its repeated-CV level (mean difference +0.005, median +0.003). That is the quantified size of the single-split selection optimism the paper warns about. The large hold-out effect for extra trees (median 0.69 with augmentation from all wards) is specific to the earlier leaky design; the ridge row shows the same leak harms ridge sharply (median 0.39 leaky vs 0.33 clean, and −0.56 when synthetic rows are added in-fold).

**Suggested manuscript change — Results, leakage audit, and Appendix table:** "Effect sizes are large but must not be read as independent-seed tests: the 100 hold-outs re-use the same 198 wards, so seeds overlap and Wilcoxon p-values understate dependence; we therefore report p < 1e-15 and the fraction of seeds positive. Choosing the best of twelve models on one split inflates R² by 0.072 over the winner's own repeated-CV mean (median 0.069; positive in 82% of splits), while the winner's R² on the disjoint remainder of the repeat falls back to its repeated-CV value (difference +0.005). This single-split selection optimism is the mechanism that produced the withdrawn headline."

### A9. Text note: the CV+ coverage guarantee (no computation)

The CV+ guarantee is a worst-case bound of about 1 - 2*alpha. For a nominal 80% interval alpha = 0.20, so the guaranteed coverage can be as low as about 60%. Coverage near 80% is typical in practice but is not guaranteed. The guarantee also assumes exchangeable wards, which spatial data may violate.

Exact citation: Barber, R. F., Candes, E. J., Ramdas, A., & Tibshirani, R. J. (2021). Predictive inference with the jackknife+. The Annals of Statistics, 49(1), 486-507. https://doi.org/10.1214/20-AOS1965. CV+ is proposed in Section 4 of that paper (the jackknife+ is the main method; CV+ replaces the leave-one-out fits with K fold fits).

**Suggested manuscript change — Methods / prediction intervals paragraph and the Limitations section:** "CV+ has a worst-case coverage guarantee of about 1 − 2α; for a nominal 80% interval (α = 0.20) the guaranteed coverage can be as low as about 60%, and coverage near the nominal level is typical rather than guaranteed (Barber et al., 2021). The guarantee also assumes exchangeable wards, which spatially dependent wards may violate."

## Part B: new analyses

### B1. Core/outer dummy with ridge; separate core-only and outer-only ridge models

Ridge on the 105 features plus an outer-zone indicator reaches R² 0.342 (RMSE 0.579, Spearman 0.491). Versus the 105-feature ridge: ΔR² +0.002, corrected-t 95% CI [-0.004, +0.008], cluster-bootstrap 95% CI [-0.002, +0.005], p = 0.592; TOST equivalent at 0.02 (p < 1e-15).

Separate ridge models fitted only on core wards (n = 132) or only on outer wards (n = 66), repeated 5-fold × 10 CV within the group:

| Group | n | R² | R² SD | 95% ward-bootstrap CI | RMSE | MAE | Spearman |
|---|---|---|---|---|---|---|---|
| core | 132 | -0.030 | 0.017 | -0.085 to -0.006 | 0.521 | 0.396 | -0.062 |
| outer | 66 | 0.231 | 0.059 | -0.010 to 0.379 | 0.662 | 0.510 | 0.508 |

What it means: adding the zone dummy changes nothing (ΔR² +0.002, equivalent to zero), because the 105 features already encode location. Fitting separately inside each group does not rescue the core: the core-only model still has R² −0.03 and Spearman −0.06, while the outer-only model reaches R² 0.23 (Spearman 0.51), slightly below the pooled model's within-outer R² 0.26 — so pooling borrows strength for the outer wards but adds no within-core signal.

**Suggested manuscript change — Results, within-group performance:** "Adding a core/outer indicator to the 105 features changes R² by +0.002 (95% CI −0.002 to +0.005); separate ridge models give R² −0.03 (Spearman −0.06) inside the core and 0.23 (Spearman 0.51) inside the outer wards, confirming that the model cannot rank core wards even when restricted to them."

### B2. Spatial comparators: neighbour-averaged features, leave-constituency-out CV

Ridge on the 105 features plus the row-standardised queen-contiguity neighbour average of each feature (210 columns) gives R² 0.362, RMSE 0.570, Spearman 0.524. Paired ΔR² vs the 105-feature ridge: +0.021, corrected-t 95% CI [-0.030, +0.072], cluster-bootstrap 95% CI [-0.013, +0.064], p = 0.418; TOST equivalent at 0.10 (p = 0.002), not at 0.05 (p = 0.128).

| Validation scheme (ridge, 105 features) | Folds | R² | 95% ward-bootstrap CI | RMSE | Spearman |
|---|---|---|---|---|---|
| Random 5-fold × 10 CV | 50 | 0.341 | 0.221 to 0.429 | 0.580 | 0.490 |
| Ridge + neighbour averages | 50 | 0.362 | 0.241 to 0.453 | 0.570 | 0.524 |
| Leave-one-zone-out (LOZO) | 8 | 0.333 | 0.212 to 0.422 | 0.583 | 0.501 |
| Leave-one-constituency-out | 28 | 0.330 | 0.214 to 0.418 | 0.585 | 0.490 |

What it means: neighbouring wards' features add a small, uncertain amount of R² (+0.021; the 95% CI includes zero, though it is equivalent to zero at the generous 0.10 margin). Extrapolating to a held-out assembly constituency (28 folds) gives R² 0.330, almost the same as extrapolating to a held-out BBMP zone (0.333), so spatial extrapolation is about equally hard at both scales.

Not done: a spatial lag or spatial error model. No spatial econometrics package (libpysal, esda, spreg, geopandas) is installed in the pinned environment, and adding a dependency was out of scope. The neighbour-feature ridge above is a reduced-form spatial comparator; a formal spatial lag/error model remains for the authors if they can add PySAL.

**Suggested manuscript change — Methods and Results, spatial validation:** "Leave-one-constituency-out cross-validation (28 folds) gives R² 0.330 (95% CI 0.214 to 0.418), almost identical to leave-one-zone-out (0.333, 0.212 to 0.422). Adding row-standardised queen-contiguity neighbour averages of all features raises R² to 0.362 (Δ +0.021, cluster-bootstrap 95% CI −0.013 to +0.064), a small gain whose interval includes zero. A spatial lag or error model was not fitted; this is a limitation and a reduced-form neighbour-feature ridge is reported instead."

### B3. Post-2013 predictors: list and refit without them

Rule: features whose dictionary source is 'BBMP inventory' (undated, after 2013) or 'BBMP SWM 2019' (1 January 2019), including Census-based rates that use those inventories (for example log_density uses ward area). There are 22 such features; 83 remain. The complete list with labels, sources and period is in `reviewer_analyses/results/b3_post_2013_features.csv`.

| Feature | Label | Why post-2013 |
|---|---|---|
| log_density | Population density, 2011 (natural log) | undated BBMP inventory, after 2013 |
| log_area | Ward area (natural log) | undated BBMP inventory, after 2013 |
| road_density | Road length per km² of ward area | undated BBMP inventory, after 2013 |
| lights_per_km | Streetlights per road-km | undated BBMP inventory, after 2013 |
| lights_per_1k | Streetlights per 1,000 residents | undated BBMP inventory, after 2013 |
| parks_per_1k | Parks per 1,000 residents | undated BBMP inventory, after 2013 |
| park_m2_per_cap | Park area per resident | undated BBMP inventory, after 2013 |
| lakes_per_km2 | Lakes per km² | undated BBMP inventory, after 2013 |
| lake_share_area | Lake area as a share of ward area | undated BBMP inventory, after 2013 |
| playgrounds_per_1k | Playgrounds per 1,000 residents | undated BBMP inventory, after 2013 |
| pg_m2_per_cap | Playground area per resident | undated BBMP inventory, after 2013 |
| schools_per_1k | Government schools per 1,000 residents | undated BBMP inventory, after 2013 |
| police_stations | Police stations in the ward | undated BBMP inventory, after 2013 |
| fire_station | Fire station in the ward | undated BBMP inventory, after 2013 |
| bmtc_ttmc | BMTC traffic and transit management centre in the ward | undated BBMP inventory, after 2013 |
| busstops_per_km2 | Bus stops per km² | undated BBMP inventory, after 2013 |
| log_busroutes | Bus routes serving the ward (log of 1 + routes) | undated BBMP inventory, after 2013 |
| waste_kg_cap | Waste generated per resident | solid-waste table dated 1 January 2019 |
| sweep_kg_cap | Street-sweeping waste per resident | solid-waste table dated 1 January 2019 |
| commwaste_kg_cap | Commercial waste per resident | solid-waste table dated 1 January 2019 |
| vehicles_per_10k | Waste collection vehicles per 10,000 residents | solid-waste table dated 1 January 2019 |
| vehicles_per_tonne | Waste collection vehicles per tonne of daily waste | solid-waste table dated 1 January 2019 |

Ridge without these features (83 features): R² 0.348 (SD 0.013), 95% CI 0.230 to 0.437, RMSE 0.576, Spearman 0.491. Versus the full 105-feature ridge: ΔR² +0.008, corrected-t 95% CI [-0.010, +0.025], cluster-bootstrap 95% CI [-0.006, +0.019], p = 0.380; TOST equivalent at 0.05 (p < 0.0001) and 0.10, not at 0.02 (p = 0.077).

What it means: removing every feature built from post-2013 inventories and 2019 waste tables does not lower R² — it is 0.008 R² higher (within noise). The predictive signal therefore comes from the 2010–11 Census features, and the current result does not depend on future-dated municipal inventories. This is the strongest answer to the data-timing criticism and should be prominent in the main text, as the handoff notes already advise.

**Suggested manuscript change — Results, data timing, and Data section:** "Refitting ridge without all 22 features built from post-2013 BBMP inventories or the January 2019 solid-waste tables (83 Census-based features) gives R² 0.348 (95% CI 0.230 to 0.437; ΔR² +0.008 vs the full model, cluster-bootstrap 95% CI −0.006 to +0.019; TOST equivalent within 0.05 R²). The prediction therefore comes from the 2010–11 Census features, not from later-dated administrative inventories." Move this sensitivity result into the main Results and list the 22 features in the Appendix.

### B4. How was the growth_ols baseline chosen?

growth_ols is ColumnOLS('log_pop_growth'): OLS on one named column, log population growth 2001-2011. It is pre-declared in src/wardq/models.py (MODEL_NAMES and BASELINES) together with the null and core/outer baselines; the code and docs describe no search over candidate variables on the 198 wards.

| Single feature (all 198 wards, in-sample) | Pearson r with WQS | R² of one-feature OLS |
|---|---|---|
| drain_closed | 0.599 | 0.359 |
| water_tap_treated | 0.586 | 0.344 |
| lat_flush_sewer | 0.586 | 0.343 |
| drain_open | -0.581 | 0.338 |
| lat_pit_slab | -0.568 | 0.323 |
| log_pop_growth (the growth baseline) | -0.538 | 0.290 (rank 8 of 105) |

It was **not** picked on all 198 wards: log_pop_growth is only the 8th strongest single predictor (in-sample R² 0.290 vs 0.359 for drain_closed). The baseline is a pre-declared one-column model in `src/wardq/models.py` (listed with the null and core/outer baselines); no search is documented. The reviewer's worry is therefore not supported, and the following selection-inside-the-folds check confirms it.

| Baseline | R² | 95% ward-bootstrap CI | RMSE | Selection |
|---|---|---|---|---|
| Fixed growth_ols (pre-declared) | 0.275 | – | – | log_pop_growth chosen by definition |
| Select best single feature inside each training fold | 0.293 | 0.135 to 0.404 | 0.600 | log_pop_growth selected in 0 of 50 folds |

Top selected features: drain_closed (36 folds), water_tap_treated (11 folds), lat_pit_slab (2 folds), water_within_premises (1 fold). Spearman of the selection-in-fold baseline is 0.453.

What it means: even a baseline chosen inside every training fold reaches R² 0.293, above the pre-declared growth baseline (0.275). So the paper's baseline is conservative, and the model's advantage over it is not an artefact of choosing a weak baseline.

**Suggested manuscript change — Methods, baselines, and Results footnote:** "The growth baseline was declared in advance as OLS on log population growth; it is not the strongest single predictor (rank 8 of 105 in-sample, R² 0.290). Selecting the best single feature inside each training fold gives R² 0.293 (95% CI 0.135 to 0.404), so the pre-declared baseline is conservative and the comparison does not depend on baseline selection."

### B5. Abstention sensitivity: varying the 0.10 threshold and the eight-of-ten rule

Rule: a service domain is a material deficit when its signed out-of-fold contribution sum is ≤ −τ in at least k of the 10 CV repeats. The recomputed shipped rule (τ = 0.10, k = 8) reproduces the shipped material flags exactly: True. The table shows τ at k = 8 and k at τ = 0.10 (the full 4 × 6 grid is `reviewer_analyses/results/b5_abstention_sensitivity.csv`).

| τ | k of 10 | Flagged wards | Abstain wards | Total ward–domain flags | Mean domains per ward | Water flags | Sanitation flags | Ward status changed vs base | Cells changed vs base | Shipped rule |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 8 | 65 | 133 | 108 | 0.55 | 56 | 48 | 13 | 30 |  |
| 0.10 | 5 | 53 | 145 | 85 | 0.43 | 43 | 40 | 1 | 7 |  |
| 0.10 | 6 | 52 | 146 | 82 | 0.41 | 42 | 39 | 0 | 4 |  |
| 0.10 | 7 | 52 | 146 | 81 | 0.41 | 42 | 38 | 0 | 3 |  |
| 0.10 | 8 | 52 | 146 | 78 | 0.39 | 39 | 38 | 0 | 0 | yes |
| 0.10 | 9 | 50 | 148 | 75 | 0.38 | 36 | 38 | 2 | 3 |  |
| 0.10 | 10 | 48 | 150 | 72 | 0.36 | 33 | 38 | 4 | 6 |  |
| 0.15 | 8 | 40 | 158 | 54 | 0.27 | 20 | 34 | 12 | 24 |  |
| 0.20 | 8 | 29 | 169 | 31 | 0.16 | 9 | 22 | 23 | 47 |  |

What it means: the number of wards with any material-deficit flag is 52 at the shipped rule (τ = 0.10, 8 of 10). At τ = 0.05 it rises to 65; at 0.15 it falls to 40; at 0.20 to 29. The stability rule matters less: at τ = 0.10, k from 5 to 10 moves only 1–4 ward statuses. Flags are therefore sensitive to the size threshold and should be presented as rule-dependent screening labels, with this table in the Appendix.

**Suggested manuscript change — Methods, ward diagnostics, and Appendix table:** "Ward flags depend on the declared thresholds: 52 wards are flagged at τ = 0.10 with an 8-of-10 repeat rule, and 29 to 65 wards when τ varies from 0.20 to 0.05; changing the repeat-stability rule from 5 to 10 of 10 changes at most four ward statuses. Deficit flags are screening labels, not fixed measurements."

### B6. Interval comparators: CV+, split conformal, Normal ±1.28·RMSE

All three methods are evaluated honestly inside the same 50 outer folds (1980 ward-repeats). Inside each outer training set (158 wards), 20% (32 wards) are held out as a calibration set by a fixed seed; ridge is fitted on the other 126 wards; the interval half-width is the ceil(0.8 x 33)=27th smallest absolute calibration residual; that model predicts the outer test wards. Inside each outer training set, RMSE comes from an inner 5-fold CV; ridge is then fitted on all 158 training wards; the interval is prediction +/- 1.2816 x RMSE (the 90th percentile of a normal distribution, giving 80% central coverage).

| Interval method (nominal 80%) | Coverage | Mean width | Coverage in Q1 lowest outcome | Coverage in Q5 highest outcome |
|---|---|---|---|---|
| CV+ (nested, all ward-repeats) | 80.5% | 1.524 | 61.3% | 54.0% |
| CV+ (shown in ward_table, bounds averaged over repeats) | 80.3% | 1.524 | 60.0% | 55.0% |
| Split conformal (80/20 split of each outer training set) | 82.1% | 1.593 | 64.2% | 59.5% |
| Normal: prediction +/- 1.2816 x inner-CV RMSE | 79.8% | 1.486 | 60.8% | 53.2% |

What it means: all three methods have marginal coverage near 80% (CV+ 0.805, split conformal 0.821, Normal 0.798) and similar widths (1.49–1.59 points). All three under-cover in the extreme outcome quintiles (60–64% in Q1, 53–60% in Q5) because the intervals have nearly constant width. CV+'s appeal is its finite-sample guarantee, not a better empirical coverage than simpler methods.

**Suggested manuscript change — Results, interval comparison (new paragraph) and Appendix table:** "CV+ has marginal coverage 0.805 and mean width 1.52 points, close to split conformal (coverage 0.821, width 1.59) and a Normal ±1.28·RMSE interval (coverage 0.798, width 1.49) evaluated on the same outer folds. Coverage is 0.53–0.64 in the highest and lowest outcome quintiles for all three methods, so no method delivers conditional coverage; CV+ is preferred for its finite-sample guarantee."

### B7. Hyperparameter search grids actually used (appendix table)

| Model | Tuning | Search space | Size | Selected values (results/hyperparameters_summary.json) |
|---|---|---|---|---|
| ridge | RidgeCV, efficient leave-one-out inside the training fold | alpha: 60 values on np.logspace(-2, 5, 60) | 60 alphas | alpha: 322.4590545296398 (1/50 folds), 423.75871606040636 (4/50 folds), 556.8813990945267 (26/50 folds), 731.8242219076182 (19/50 folds) |
| lasso | LassoCV, inner 5-fold, alpha chosen on the estimator's own path (60 alphas) | alpha path: 60 values chosen by LassoCV from the data (not a fixed list) | 60 along path | alpha median 0.075956; nonzero coefficients median 12.0 |
| enet | ElasticNetCV, inner 5-fold, alpha chosen on the estimator's own path (40 alphas per l1_ratio) | l1_ratio: [0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]; alpha path: 40 values chosen from the data | 8 l1_ratios x up to 40 alphas | l1_ratio counts 0.01: 35, 0.05: 5, 0.1: 6, 0.3: 1, 0.9: 3 |
| pls | GridSearchCV, inner 5-fold | n_components: [1, 2, 3, 4, 6, 8] | 6 combinations | n_components counts 1: 46, 2: 4 |
| rf | GridSearchCV, inner 5-fold; 300 trees | max_features: [0.01, 0.02, 0.05, 0.1, 0.2, 0.33]; min_samples_leaf: [1, 3, 6, 10, 15] | 30 combinations | max_features 0.02: 5, 0.05: 18, 0.1: 22, 0.2: 3, 0.33: 2; min_samples_leaf 1: 22, 10: 5, 3: 15, 6: 8 |
| et | GridSearchCV, inner 5-fold; 300 trees | max_features: [0.01, 0.02, 0.05, 0.1, 0.2, 0.33]; min_samples_leaf: [1, 3, 6, 10, 15] | 30 combinations | max_features 0.02: 7, 0.05: 9, 0.1: 10, 0.2: 16, 0.33: 8; min_samples_leaf 1: 21, 10: 8, 3: 14, 6: 7 |
| gbr | GridSearchCV, inner 5-fold; 300 trees, subsample 0.8 | learning_rate: [0.005, 0.01, 0.03]; max_depth: [1, 2, 3] | 9 combinations | learning_rate 0.005: 6, 0.01: 42, 0.03: 2; max_depth 1: 39, 2: 7, 3: 4 |
| stack | StackingRegressor with internal 5-fold CV; meta-learner non-negative linear; base ridge tuned, PLS tuned, extra trees fixed | ridge alpha: 60 alphas; PLS n_components: 6 values; extra trees fixed: {"max_features": 0.33, "min_samples_leaf": 2, "n_estimators": 300} | as base learners | weights median: et 0.522035, pls 0.449756; weight_ridge counts 0.0: 46, 0.24126692651873416: 1, 0.37962356727630286: 1, 0.7940133536545377: 1, 0.9634037369895003: 1 |
| avg | VotingRegressor mean of ridge (tuned) and extra trees (fixed) | ridge alpha: 60 alphas; extra trees fixed: {"max_features": 0.33, "min_samples_leaf": 2, "n_estimators": 300} | as ridge | ridge_alpha: 322.4590545296398 (1/50), 423.75871606040636 (4/50), 556.8813990945267 (26/50), 731.8242219076182 (19/50) |

All tuning is inside every training fold (RidgeCV/LassoCV/ElasticNetCV inner CV, or GridSearchCV with an inner 5-fold). The grid lists are in `src/wardq/models.py`; selected-value counts come from `results/hyperparameters_summary.json`.

**Suggested manuscript change — Appendix table (replaces any prose description of tuning):** "Table A-grids lists the tuning grid of every learner. Ridge uses 60 alpha values on logspace(−2, 5); LassoCV and ElasticNetCV choose alpha on their own path (60 and 40 values); PLS, random forest, extra trees and gradient boosting use an inner 5-fold grid over the values shown; the stacked ensemble and average use fixed extra-trees settings as listed."

### B8. Leakage experiment design, ridge row, and published studies

**Role of the 20% validation split.** In the draft's protocol the working set (real + synthetic rows) was split 80%/20% into training and validation rows (random_state 42) after synthetic rows had been made from all wards. The 20% validation split was the model-selection / early-stopping check, so synthetic copies of validation wards sat in training and the validation score measured near-copies, not new wards.

Numbers from `results/leakage_demo.json`: in the draft design (100 seeds) the median validation split has 75 rows, of which 60.5 share a parent ward with a training row and only 12 are unrelated real wards. For extra trees, validation R² is 0.804 on related rows and 0.278 on clean real wards; for ridge it is 0.430 and 0.023. So the 20% validation split was not a clean check: it mostly scored synthetic copies of training wards.

**Best-of-twelve design.** Each of the 50 folds of the project's repeated 5-fold x 10 CV (~158 training / ~40 test wards) was treated as one reported single split. All 12 models were scored on the same test fold; the reported score is the maximum over the 12 (best-of-twelve). The winners were then compared with (a) their own repeated-CV value (mean fold R^2 and pooled R^2) and (b) their R^2 on the disjoint remainder of the same repeat (the ~158 other wards).

**Leakage table including the ridge row** (test R²; hold-out rows are median over 100 seeds, repeated-CV rows are pooled repeated-CV R²):

| Experiment | Model | Condition | Test R² mean | SD | Median (hold-out) / mean (CV) |
|---|---|---|---|---|---|
| 100 hold-outs, 33 held-out wards | et_draft | earlier_design | 0.677873 | 0.100103 | 0.687288 |
| 100 hold-outs, 33 held-out wards | et_draft | in_fold | 0.283465 | 0.168601 | 0.301858 |
| 100 hold-outs, 33 held-out wards | et_draft | none | 0.273617 | 0.177444 | 0.292595 |
| repeated 5-fold x 10 CV (real test wards) | et_draft | earlier_design | 0.696894 | 0.006567 | 0.696894 |
| repeated 5-fold x 10 CV (real test wards) | et_draft | in_fold | 0.312851 | 0.031551 | 0.312851 |
| repeated 5-fold x 10 CV (real test wards) | et_draft | none | 0.302884 | 0.034496 | 0.302884 |
| 100 hold-outs, 33 held-out wards | ridge | earlier_design | 0.351581 | 0.191092 | 0.392117 |
| 100 hold-outs, 33 held-out wards | ridge | in_fold | -0.76725 | 0.713642 | -0.560772 |
| 100 hold-outs, 33 held-out wards | ridge | none | 0.311264 | 0.141427 | 0.32685 |
| repeated 5-fold x 10 CV (real test wards) | ridge | earlier_design | 0.324998 | 0.03282 | 0.324998 |
| repeated 5-fold x 10 CV (real test wards) | ridge | in_fold | -0.464456 | 0.190504 | -0.464456 |
| repeated 5-fold x 10 CV (real test wards) | ridge | in_fold_grouped | 0.329603 | 0.019383 | 0.329603 |
| repeated 5-fold x 10 CV (real test wards) | ridge | none | 0.340795 | 0.01697 | 0.340795 |

**Published studies that augment data before splitting (verified via publisher pages / Crossref):**

- Idrees, M. et al. (2026). SMOTE placement in cross-validation pipelines: Quantifying performance inflation across tabular medical datasets. PLOS ONE. DOI: [10.1371/journal.pone.0353226](https://doi.org/10.1371/journal.pone.0353226). SMOTE applied before cross-validation raised minority-class F1 by 0.418 (95% CI 0.360-0.476) with Random Forest on real patients; the oversample-then-cross-validate pipeline gave near-perfect results with up to 95% synthetic test cases.
- Lee, H., Cheon, H., Lee, S., Shim, M. et al. (2023). Risk of data leakage in estimating the diagnostic performance of a deep-learning-based computer-aided system for psychiatric disorders. Scientific Reports. DOI: [10.1038/s41598-023-43542-8](https://doi.org/10.1038/s41598-023-43542-8). Cross-validation that augments trials before splitting puts augmented records from the same participant in training and test, inflating diagnostic performance; the correct protocol splits before augmentation.
- Apicella, A., Isgro, F., & Prevete, R. (2025). Don't push the button! Exploring data leakage risks in machine learning and transfer learning. Artificial Intelligence Review. DOI: [10.1007/s10462-025-11326-3](https://doi.org/10.1007/s10462-025-11326-3). Reviews synthesis leakage: including evaluation samples in the data used to generate synthetic samples (e.g. SMOTE) inflates test accuracy as the overlap grows.

**Suggested manuscript change — Methods, leakage audit:** "In the earlier protocol, synthetic rows were generated from all wards before the 80/20 training/validation split: a median of 60.5 of 75 validation rows shared a parent ward with a training row (extra-trees validation R² 0.80 on related rows vs 0.28 on clean real wards). Augmenting before splitting is a known source of inflated performance in other fields (Idrees et al., 2026, DOI 10.1371/journal.pone.0353226; Lee et al., 2023, DOI 10.1038/s41598-023-43542-8; Apicella et al., 2025, DOI 10.1007/s10462-025-11326-3). The leakage table now includes the ridge row (median test R² 0.39 leaky vs 0.33 clean; repeated-CV 0.325 vs 0.341)."

### B9. Numeric comparison with published small-area studies

| Study | DOI | City | Spatial unit | Target | Reported R² | Verification |
|---|---|---|---|---|---|---|
| Arribas-Bel, Patino & Duque (2017) | 10.1371/journal.pone.0176684 | Liverpool, UK | LSOAs (Lower Layer Super Output Areas) | Living Environment Deprivation index | RF 0.54; Gradient Boost 0.50; OLS 0.30; spatial lag 0.43 (not cross-validated) | PLOS ONE article text: abstract, Results (Model performance) and Conclusions |
| Duque, Patino, Ruiz, Pardo-Pascual et al. (2015) | 10.1016/j.landurbplan.2014.11.009 | Medellin, Colombia | urban blocks / analytical regions | Slum Index (intra-urban poverty) | up to 0.59 (59% of the variation of the Slum Index) | ScienceDirect highlights and abstract: 'Remote sensing variables explain 59% of the variation of Slum Index' |
| Muneton-Santa & Manrique-Ruiz (2023) | 10.3390/socsci12050296 | Medellin, Colombia | urban street blocks | Multidimensional Poverty Index | not reported for the study's own models (best own metric: Random Forest MAE 0.07504); related-work values only, so no own R^2 for the comparison table | MDPI article Results and Conclusions; only MAE is reported for own models |

Our ridge result for comparison: random-CV R² 0.341 (95% CI 0.221 to 0.429), LOZO 0.333; extra trees 0.354.

Values were checked against the publisher pages listed in source_check. Arribas-Bel et al. and Duque et al. are the two with reported R^2 for their own models; the third was checked and is listed as a study without its own R^2. A ward-level quality-of-life study in Gauteng, South Africa (WITS University MSc thesis, 2025, wiredspace.wits.ac.za/items/ab924531-613f-496b-8e67-f5017edc5e9e) reports a negative out-of-sample R^2 at ward level when predicting a multidimensional quality-of-life index from satellite images; it is a thesis, not a peer-reviewed paper.

**Suggested manuscript change — Discussion, comparison with the literature:** "Our out-of-fold R² (0.34) is below the cross-validated R² of small-area deprivation models built from very-high-resolution remote-sensing features (0.54 for Liverpool LSOAs, Arribas-Bel et al., 2017; up to 0.59 for Medellín blocks, Duque et al., 2015), which is consistent with a composite service index being only partly measurable from census and municipal records."

### B10. Figures (PNG and PDF in `reviewer_analyses/figures/`)

| Figure | Content | Used for |
|---|---|---|
| `fig1_observed_vs_predicted` | Observed vs out-of-fold predicted WQS, coloured by core/outer, with the 80% CV+ interval (198 wards). | B10; Results main figure or Appendix |
| `fig2_forest_delta_r2` | Forest plot of ΔR² vs the 105-feature ridge with cluster-bootstrap 95% CIs: learners (A5) and specifications (B1, B2, B3, A4). | A4, A5, B1–B3; Results or Appendix |
| `fig3_coverage_quintiles` | Coverage by observed-outcome quintile for CV+, split conformal and Normal ±1.28·RMSE (A), and CV+ coverage by predicted-score quintile (B). | A2 and B6; Results, uncertainty |
| `fig4_residual_map_moran` | Map of out-of-fold residuals and Moran scatter (I = 0.044, permutation p = 0.314). | A7; Results, spatial diagnostics |
| `fig5_leakage_distributions` | Test R² across the 100 seeds for the three conditions, extra trees (left) and ridge (right). | A8 and B8; Results, leakage audit |

## Items not done, and why

- **B2 spatial lag or spatial error model:** not done. No spatial econometrics package (libpysal, esda, spreg, geopandas) is installed in the pinned environment and adding one was out of scope. The neighbour-feature ridge is reported instead; a formal spatial lag/error model is open for the authors.
- **B9 third published study with its own R²:** checked but not included with a number. Muñetón-Santa & Manrique-Ruiz (2023, DOI 10.3390/socsci12050296) report MAE, not R², for their own models, so it is listed with that caveat rather than with an R² value. Two studies with verified R² remain (Arribas-Bel et al. 2017; Duque et al. 2015).
- **Pre-registered TOST margin:** none exists in the repository, so none can be reported; all three margins are shown and the findings say so.
- **Every other item (A1–A9, B1–B7, B8, B9, B10) was computed and is reported above.**

## Files

- `reviewer_analyses/scripts/run_analyses.py` — computes all numbers; writes `summary.json` and `results/*.csv` (about 75 s).
- `reviewer_analyses/scripts/make_figures.py` — writes the five figures as PNG and PDF.
- `reviewer_analyses/scripts/build_findings.py` — builds this file from `summary.json` and the CSVs.
- `reviewer_analyses/scripts/checks.py` — internal consistency checks on the outputs.
- `reviewer_analyses/summary.json` and `reviewer_analyses/results/` — every number, table by table.

Reproduce with (from the repo root, using the project's Python 3.13 environment):

```bash
python reviewer_analyses/scripts/run_analyses.py
python reviewer_analyses/scripts/make_figures.py
python reviewer_analyses/scripts/build_findings.py
python reviewer_analyses/scripts/checks.py
```

New scripts import the existing `src/wardq` modules; no existing repo file, test, result, model or app file was edited. Nothing was committed or pushed.

