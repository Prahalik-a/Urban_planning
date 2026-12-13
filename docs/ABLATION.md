# Ablation and preprocessing comparison

This page covers two issues from the review of the earlier draft:

- **Issue 8.** The documented feature selection never ran, so the model used 124 features instead of 90.
- **Issue 21.** The ablation and the before/after comparisons used a different test set for each step.

It describes what went wrong and how `scripts/04_ablation.py` now compares variants. It then reports what
the corrected comparison shows.

The short answer is that no preprocessing or feature-selection step detectably improves on the final
model's specification (standardised features with ridge regression, no data-driven selection). Done correctly,
the earlier draft's selection removes about a quarter of the features and, if anything, lowers accuracy. The
"improvements" the earlier draft reported came from changing the test set between steps.

## What was wrong

### Issue 8: the documented feature selection never ran

The earlier draft (`files/07_premodeling_checklist.py`) documented three selection steps. They were computed
once on all 198 wards, before any train/test split:

1. Drop columns with variance below 0.01.
2. Drop columns whose absolute correlation with the score is below 0.05.
3. Drop one column of every pair with |r| > 0.9, keeping the one more correlated with the score.

Step 3 never ran:

- It read the columns `feature_1` and `feature_2` from `high_correlation_pairs.csv`.
- Another script (`files1/feature_corelation.py`) had overwritten that file with columns named `feature_A`
  and `feature_B`.
- The resulting `KeyError` was swallowed by a bare `try/except: pass`.

The saved model matrix therefore had 124 features instead of the documented 90. It kept 62 pairs with
|r| > 0.9. Two of those pairs were exact duplicates, so the matrix was rank-deficient.

Even if step 3 had run, the selection would still have been wrong in two ways:

- **Leakage.** Steps 2 and 3 used the score of every ward, test wards included.
- **A flawed pair loop.** The loop never updated its set of kept columns. In a chain A~B, B~C it could
  remove both B and C, although removing B alone resolves both pairs.

### Issue 21: before/after comparisons on different test sets

`comparitiv analysis/comparative_analysis.py` scored each preprocessing step on one 80/20 split
(`random_state=42`). The steps did not all read the same file:

| Steps | Input file | Rows | Test wards |
|---|---|---|---|
| Raw, normalisation | `cleaned_dataset.csv` (wards 14, 153 and 191 appear twice) | 201 | 41 |
| Feature selection, PCA | `final_pipeline_output.csv` | 198 | 40 |

The same seed on a different number of rows draws a different test set. The two test sets share only 10
wards, and the variance of the WQS on them differs (0.352 against 0.531).

The reported jump in R² from 0.092 (normalised) to 0.321 (feature-selected) therefore compares two different
test sets. The RMSE got *worse* over the same step (0.559 to 0.593). On top of this, the scaler and the PCA were
fitted on all rows before the split.

`ablation_study.py` had a similar problem. It removed the 84 features one at a time and scored each removal on
the same single 40-ward test set:

- The baseline R² was 0.321, and the largest drop was 0.013.
- 32 of the 84 removals *raised* R², by up to 0.051.

Differences this small on one 40-ward test set are noise. `scripts/03_leakage_demo.py` shows how much R²
varies from one hold-out set to another.

## How the comparison is done now

- **Identical folds.** Every variant is evaluated on the benchmark's repeated 5-fold × 10 splits
  (`wardq.validation.repeated_kfold`, seed 2026), so every comparison is paired: the same wards, the same test
  sets and the same target.
  - The script fingerprints the test wards of every run (`folds_sha256` in `results/ablation.csv`) and stops
    if any run differs.
  - The tests check the same thing again.
- **Everything learnt from data is fitted inside the training wards of each fold.** This covers scaling, PCA,
  the filters and all tuning, which sit inside scikit-learn pipelines.
  - The filters are proper transformers (`wardq.transformers`): `fit` sees only the rows it is given, and
    `transform` applies the stored selection. A spy test confirms they never see a test ward.
  - The correlation filter now updates its set of kept columns as it goes. After it has run, no kept pair has
    |r| above the threshold.
- **The reference is the final model specification.**
  - For ridge, the reference is `wardq.models.make_model('ridge')`: standardised features and `RidgeCV`. The
    script checks that its reference run reproduces `wardq.validation.run_cv('ridge')` exactly.
  - For extra trees, the reference uses fixed settings (`wardq.models.FIXED_ET`: 300 trees, max_features 0.33,
    min_samples_leaf 2). Holding these fixed means only the preprocessing differs between the tree variants,
    and it keeps the run affordable.
- **Paired test.** Each variant is compared with the reference of the same learner using the corrected
  resampled t-test (Nadeau & Bengio, 2003).
  - The paired statistic is each fold's contribution to the difference in pooled R². That is the fold's
    difference in squared error, times the number of folds per repeat, divided by the total sum of squares.
    Its mean is exactly the ΔR² of the headline numbers.
  - p-values are Holm-adjusted within each table: drop one domain, one domain only, preprocessing with ridge,
    and preprocessing with extra trees.
  - The 95% intervals are not adjusted for multiple comparisons.

The variants are:

| Group | Variant | What it does |
|---|---|---|
| Domains (ridge) | drop one domain | all features except those of one domain of the feature dictionary |
| | one domain only | only the features of one domain |
| Preprocessing (ridge and extra trees) | standardised (reference) | `StandardScaler` + learner |
| | raw | no scaling: ridge then penalises coefficients in the features' own units |
| | PCA, tuned | `StandardScaler` + PCA + learner; the number of components (1 to 80, or all) is chosen by an inner 5-fold CV. With all components, ridge reproduces the reference exactly, because ridge does not change under rotation. |
| | PCA, 98% of variance | `StandardScaler` + PCA keeping 98% of the training variance (the earlier draft's rule) |
| | correlation filter | `CorrelationFilter(0.9)`: one feature of every pair with \|r\| > 0.9 is removed, keeping the one more correlated with the training WQS (the earlier draft's rule) |
| | univariate filter | `TargetCorrelationFilter(0.05)`: keeps features with \|r with WQS\| ≥ 0.05 in the training wards |
| | earlier draft's selection | the univariate filter, then the correlation filter (the documented steps 2 and 3) |

Step 1 of the earlier draft (variance below 0.01) is not reproduced. On unscaled columns it selects features
by their unit of measurement, not by the information they carry: a share in % has a far larger variance than a
ratio between 0 and 1.

## Results

<!-- BEGIN GENERATED by scripts/04_ablation.py: do not edit by hand -->
All numbers below come from `results/ablation.csv` (one row per variant) and `results/ablation_filter_selection.csv`. Every variant was evaluated on the same 50 folds (fingerprint `00d380888831`). ΔR² is the variant's pooled out-of-fold R² minus the reference's, with a corrected 95% interval (not adjusted for multiple comparisons); *p (Holm)* is the corrected resampled t-test, Holm-adjusted within its table. **Bold** marks a difference that is significant at 5% after adjustment. ‘Repeats better’ counts the CV repeats in which the variant had the higher R²; the repeats re-use the same 198 wards, so it is a stability indicator, not independent evidence.

**References** (repeated 5-fold × 10, all features)

| Model | R² (95% CI) | RMSE | Spearman | Bottom-20% precision |
|---|---|---|---|---|
| Ridge, standardised (final model specification) | 0.341 (0.221 to 0.429) | 0.580 | 0.490 | 0.65 |
| Extra trees (fixed settings), standardised | 0.344 (0.204 to 0.449) | 0.578 | 0.455 | 0.66 |
| Mean of training wards (null) | −0.008 (−0.036 to −0.007) | 0.717 | −0.097 | 0.15 |

**Table A. Drop one domain** (ridge; reference: all features)

| Domain removed | Features removed | R² | ΔR² [95% CI] | Repeats better | p (Holm) |
|---|---|---|---|---|---|
| Household water access | 13 | 0.334 | −0.007 [−0.034, +0.019] | 2/10 | 1.00 |
| Household sanitation and drainage | 17 | 0.305 | −0.036 [−0.068, −0.004] | 0/10 | 0.27 |
| Housing | 14 | 0.345 | +0.004 [−0.009, +0.017] | 8/10 | 1.00 |
| Household composition | 10 | 0.342 | +0.001 [−0.011, +0.013] | 7/10 | 1.00 |
| Energy | 11 | 0.344 | +0.004 [−0.007, +0.014] | 9/10 | 1.00 |
| Assets | 13 | 0.335 | −0.005 [−0.026, +0.015] | 0/10 | 1.00 |
| Demographics | 6 | 0.338 | −0.003 [−0.013, +0.007] | 1/10 | 1.00 |
| Public infrastructure | 16 | 0.349 | +0.008 [−0.006, +0.023] | 10/10 | 1.00 |
| Solid waste | 5 | 0.339 | −0.001 [−0.011, +0.008] | 2/10 | 1.00 |

**Table B. One domain on its own** (ridge; reference: all features)

| Domain | Features | R² (95% CI) | ΔR² [95% CI] | p (Holm) |
|---|---|---|---|---|
| Household water access | 13 | 0.295 (0.185 to 0.382) | −0.045 [−0.118, +0.028] | 0.44 |
| Household sanitation and drainage | 17 | 0.316 (0.196 to 0.409) | −0.025 [−0.101, +0.052] | 0.52 |
| Housing | 14 | 0.052 (−0.070 to 0.131) | **−0.289 [−0.425, −0.153]** | <0.001 |
| Household composition | 10 | 0.080 (0.005 to 0.142) | **−0.261 [−0.367, −0.155]** | <0.001 |
| Energy | 11 | 0.032 (−0.044 to 0.087) | **−0.309 [−0.430, −0.188]** | <0.001 |
| Assets | 13 | 0.163 (0.034 to 0.261) | **−0.178 [−0.270, −0.085]** | 0.002 |
| Demographics | 6 | 0.256 (0.125 to 0.359) | −0.085 [−0.200, +0.030] | 0.44 |
| Public infrastructure | 16 | 0.178 (0.050 to 0.276) | −0.162 [−0.351, +0.026] | 0.36 |
| Solid waste | 5 | 0.176 (0.064 to 0.263) | **−0.164 [−0.265, −0.064]** | 0.009 |

**Table C. Preprocessing, fitted inside each training fold** (reference: standardised features with the same learner)

| Preprocessing | Inputs to the learner (median, range) | Ridge R² | Ridge ΔR² [95% CI] | p (Holm) | Extra trees R² | Extra trees ΔR² [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| Standardised (reference) | 105 | 0.341 | – | – | 0.344 | – | – |
| No scaling (raw units) | 105 | 0.368 | +0.027 [−0.015, +0.070] | 0.82 | 0.344 | 0.000 [0.000, 0.000] | 1.00 |
| PCA, number of components tuned in-fold | ridge 5 (2–20); trees 2 (2–20) components | 0.360 | +0.020 [−0.016, +0.055] | 0.82 | 0.335 | −0.009 [−0.083, +0.065] | 1.00 |
| PCA keeping 98% of the variance (earlier draft's rule), in-fold | 57 (56–57) components | 0.342 | +0.001 [−0.002, +0.004] | 0.92 | 0.272 | −0.072 [−0.151, +0.006] | 0.41 |
| Correlation filter \|r\| > 0.9 (earlier draft's rule), in-fold | 83 (81–86) | 0.314 | −0.026 [−0.047, −0.006] | 0.08 | 0.338 | −0.006 [−0.040, +0.027] | 1.00 |
| Univariate filter \|r with WQS\| ≥ 0.05 (earlier draft's rule), in-fold | 95 (90–100) | 0.340 | −0.001 [−0.008, +0.007] | 0.92 | 0.344 | 0.000 [−0.022, +0.021] | 1.00 |
| Earlier draft's selection: univariate, then correlation filter, in-fold | 76 (71–80) | 0.314 | −0.027 [−0.052, −0.002] | 0.16 | 0.338 | −0.006 [−0.045, +0.033] | 1.00 |

Ridge on raw units chose its penalty at an end of the alpha grid (0.01 to 100,000) in 0% of the folds (median alpha 44,062); the standardised reference did so in 0% (median alpha 557).

**Significant after Holm adjustment (5%)**

- Drop one domain (9 tests): none.
- One domain only (9 tests): Housing (−0.289), Household composition (−0.261), Energy (−0.309), Assets (−0.178), Solid waste (−0.164).
- Preprocessing, ridge (6 tests): none.
- Preprocessing, extra trees (6 tests): none.

**Features removed by the in-fold correlation filter in at least half of the 50 training folds** (with the feature most often kept instead; every feature is listed in `results/ablation_filter_selection.csv`)

| Feature | Domain | Removed in | Kept instead |
|---|---|---|---|
| `asset_car` | Assets | 100% | `asset_all` (50 folds) |
| `asset_computer_net` | Assets | 100% | `asset_all` (50 folds) |
| `drain_open` | Household sanitation and drainage | 100% | `drain_closed` (50 folds) |
| `fuel_kerosene` | Energy | 100% | `fuel_lpg_png` (50 folds) |
| `lat_flush_sewer` | Household sanitation and drainage | 100% | `drain_closed` (49 folds) |
| `log_density` | Demographics | 100% | `log_area` (50 folds) |
| `own_owned` | Housing | 100% | `own_rented` (50 folds) |
| `hhsize_5` | Household composition | 98% | `hh_size_mean` (31 folds) |
| `hhsize_6_8` | Household composition | 98% | `hh_size_mean` (49 folds) |
| `struct_semipermanent` | Housing | 98% | `struct_permanent` (49 folds) |
| `hhsize_3` | Household composition | 96% | `hhsize_5` (27 folds) |
| `lat_pit_slab` | Household sanitation and drainage | 96% | `drain_closed` (48 folds) |
| `water_tubewell` | Household water access | 96% | `water_tap_treated` (48 folds) |
| `asset_all` | Assets | 94% | `phone_both` (34 folds) |
| `bath_none` | Household sanitation and drainage | 90% | `bath_bathroom` (45 folds) |
| `water_near_premises` | Household water access | 90% | `water_within_premises` (45 folds) |
| `phone_both` | Assets | 82% | `phone_mobile_only` (41 folds) |
| `house_good` | Housing | 78% | `house_livable` (39 folds) |
| `kitchen_inside` | Housing | 76% | `kitchen_inside_none` (38 folds) |
| `light_electric` | Energy | 58% | `light_kerosene` (29 folds) |
| `struct_temporary` | Housing | 56% | `struct_nonserviceable` (28 folds) |
<!-- END GENERATED -->

## What the correct comparison shows

The statements below are checked against `results/ablation.csv` by `tests/test_ablation.py`.

- **Feature selection does not help (issue 8).** Done correctly, inside each fold, the earlier draft's
  selection keeps 71 to 80 of the 105 features.
  - With ridge, it does not improve accuracy. Its point estimate is lower than the reference's, and so is the
    correlation filter's on its own. Neither difference is significant after the Holm adjustment.
  - The univariate filter on its own makes no detectable difference.
  - With extra trees, no selection variant differs detectably from the reference.
- **The final model therefore uses no data-driven selection.**
  - The feature rules in `wardq.features` remove exact complements and copies (for example "labour force",
    which duplicated the population) by documented, target-free rules.
  - Ridge's penalty handles the remaining collinearity. One exact linear identity remains: log density = log
    population − log area. It makes the 105-column matrix rank 104, which is harmless for ridge. A pairwise
    filter cannot detect a three-column identity like this one; it removes `log_density` only because that
    feature is highly correlated with `log_area`.
- **Scaling makes no detectable difference (issue 21).**
  - For ridge, raw units and standardised features are not detectably different. Raw units have a higher point
    estimate, but the difference is well within the corrected interval and is not significant.
  - For extra trees, raw and standardised features give practically identical predictions, because trees do
    not change under monotone transformations of a feature.
  - The earlier draft's "normalisation" and "feature selection" steps changed R² by 0.2 to 0.23. That size of
    change came from single-split noise and from changing the test set between steps.
- **PCA does not help.**
  - With ridge, keeping 98% of the variance (about 57 components) changes nothing detectable. Tuning the number
    of components in-fold usually picks very few components, and the gain is not detectable either.
  - With extra trees, PCA has lower point estimates, but neither difference is significant.
- **Domains.**
  - Removing any one domain changes R² by less than the noise; none of the nine removals is significant
    after adjustment. The largest loss comes from removing household sanitation and drainage.
  - The domains are correlated with one another. Drop-one therefore measures a domain's *unique*
    contribution, not its importance.
  - On their own, household sanitation and drainage, and household water access, are the two best single
    domains. Neither is detectably worse than all features together. Housing, energy and household composition
    on their own predict almost nothing.

### What this does not show

- **"No detectable difference" is not "no difference".** With 198 wards, the corrected 95% interval for ΔR²
  spans several hundredths of R² for most variants (see the tables).
- **The point estimates were not used to change the final model.** Two variants have higher point estimates
  than the reference: ridge on raw units, and ridge on a few tuned principal components. Picking the best of
  many variants on the same folds that score them would be optimistic, which is the problem of issue 7. The
  final model specification was declared before these comparisons.
- **The comparisons are associations within this dataset.** They say nothing about which services cause a
  higher Ward Quality Score.

## Reproduce

```bash
python scripts/04_ablation.py              # uses results/cache/ablation/ if present
python scripts/04_ablation.py --recompute  # ignores the cache (a few minutes on 3 cores)
pytest tests/test_ablation.py
```

Run `scripts/01_build_dataset.py` first. The script writes these outputs, and re-running it gives
byte-identical files:

| File | Content |
|---|---|
| `results/ablation.csv` | One row per variant: metrics, ΔR² against the reference with its corrected 95% interval, t, p, Holm-adjusted p, fold fingerprint |
| `results/ablation_folds.csv` | Per variant and fold: test SSE, the number of inputs reaching the learner, ridge alpha, the features removed by the filters (with the feature kept instead), the tuned number of PCA components |
| `results/ablation_filter_selection.csv` | Per feature: the share of training folds in which each in-fold filter removed it |
| `results/ablation.json` | Settings, the fold fingerprint, the consistency checks and a summary |
| `results/figures/ablation.png` | The figure of the three comparisons |
| this page | The *Results* section, between the GENERATED markers |

Read the CSVs with `wardq.validation.read_result_csv`. With pandas' default settings, the learner name
`null` is read as a missing value.
