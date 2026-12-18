# Model card: ward quality model (ridge regression)

This card describes the final model of the repository, saved in `models/final_model.joblib`. The
machine-readable card is `models/model_card.json`, written by `scripts/05_train_final_model.py`. The
performance figures come from `results/metrics.json`, written by `scripts/02_benchmark.py`. The two
generated sections below are rewritten from those files by
`python tests/test_reproducibility.py --refresh`, and `tests/test_reproducibility.py` fails if they are
out of date. Overview of the project: [README](../README.md).

<!-- BEGIN GENERATED model-card: written by python tests/test_reproducibility.py --refresh from models/model_card.json; do not edit by hand -->
## Model details

| | |
|---|---|
| Model | Ridge regression (`wardq.models.make_model('ridge')`), chosen before this benchmark, for its exact explanations, on the basis of the paper's earlier benchmark of the same wards (where it was not the most accurate learner); not selected on these results |
| Specification | Pipeline(StandardScaler, RidgeCV(alphas=logspace(-2, 5, 60), efficient leave-one-out)) = wardq.models.make_model('ridge'), fitted on all wards |
| Regularisation | alpha = 731.8, chosen by efficient leave-one-out cross-validation on the 198 training wards |
| Inputs | 105 features, in raw units; labels, units, sources and directions in `data/reference/feature_dictionary.csv` |
| Target | wqs_2013: official Janaagraha Ward Quality Score 2013 (Databook), 0-10 scale |
| Training data | all 198 BBMP wards (2009-2022 delimitation); no augmentation |
| Prediction intervals | CV+ (inner 5-fold) at level 0.8, marginal coverage |
| What-if range | 90% range of 500 ward-bootstrap refits at the fixed alpha |
| Seed | 2026 |
| Software | python 3.13.11, numpy 2.3.5, pandas 2.3.3, scikit-learn 1.9.1, joblib 1.5.2, scipy 1.16.3 |
| Data checksums (SHA-256, first 12 hex digits) | `data/raw/cleaned_dataset.csv` 5ade89cbacf3; `data/processed/ward_features.csv` f246bc42cac9; `data/reference/feature_dictionary.csv` 9fcade85a683; `data/reference/wqs2013_databook_categories.csv` f4124b67b971 |
| Model file checksum (SHA-256, first 12 hex digits) | `models/final_model.joblib` 7f363b0caba5 |
| Artefacts | `models/final_model.joblib`, `models/model_card.json`; retrain with `python scripts/05_train_final_model.py` |
| Cross-validated performance | copied from `results/metrics.json`; see [Performance](#performance) |

## Intended use

Research and screening: an out-of-sample estimate of the 2013 Ward Quality Score of the 198 BBMP wards (2009-2022 delimitation) from Census 2011 and municipal indicators, with 80% prediction intervals, to help choose wards for field audits and to describe which indicators are associated with lower scores.

## Not intended for

- Ranking or funding decisions about individual wards without a field audit. A band (one of five groups of 20% of the wards, counted from the lowest score up) and a model-based what-if may be used for screening and description, but not as a decision rule: a band is not a rank, and within the core the model cannot separate wards.
- Causal or prescriptive statements: coefficients and what-if changes are associations.
- Wards of the 2022 (243-ward) or later delimitations, other cities or other years.

## Limitations recorded in the model card

- Explains about a third of the variance (random-CV R2 0.34, 95% CI 0.22-0.43); individual predictions are uncertain (see the 80% intervals).
- Inputs are not contemporaneous with the 2013 target: Census houselisting 2010 and population 2011; BBMP inventories undated (after 2013); solid-waste tables January 2019.
- Many inputs (mostly census shares, also road density) are strongly correlated with each other; individual coefficients are not separately identifiable and are not causal effects.
- Prediction intervals have 80% coverage on average over wards, not for every ward: their width is nearly constant, so in nested cross-validation they covered 61% of the 40 lowest-scoring wards and 54% of the 40 highest-scoring wards (middle quintile 100%), and by zone from 55% (Yelahanka) to 97% (Rajarajeshwari).
- Scheduled Caste/Tribe shares are excluded by design (ethics).
- Only 198 wards: the model must not be extrapolated far beyond the observed input ranges (train_ranges in the model file).
<!-- END GENERATED model-card -->

<!-- BEGIN GENERATED performance: written by python tests/test_reproducibility.py --refresh from results/metrics.json; do not edit by hand -->
## Performance

Validation: repeated 5-fold x 10 (seed 2026); hyper-parameters tuned inside every training fold (nested); no augmentation. Spatial: leave-one-zone-out (8 BBMP zones).

| Measure | Random cross-validation | Leave-one-zone-out |
|---|---|---|
| R² | 0.341 (SD 0.017; 95% CI 0.221–0.429) | 0.333 (95% CI 0.212–0.422) |
| R², 95% CI resampling whole clusters | 0.154–0.451 (28 assembly constituencies) | 0.098–0.476 (8 zones) |
| RMSE (WQS points) | 0.580 | 0.583 |
| MAE (WQS points) | 0.449 | 0.454 |
| Spearman rank correlation | 0.490 | 0.501 |
| Bottom-20% precision | 0.65 | 0.65 |

The ward-bootstrap CIs hold the out-of-fold predictions fixed and treat wards as independent, so they are somewhat too narrow; the cluster-bootstrap CIs keep neighbouring wards together.

Within groups of wards (random cross-validation, R² around the group's own mean): core (132 wards) −0.11, Spearman 0.04; outer (66 wards) 0.26, Spearman 0.56.

Baselines (R²):

| Baseline | Random cross-validation | Leave-one-zone-out |
|---|---|---|
| Mean of training wards (null) | −0.008 | −0.105 |
| OLS on population growth only | 0.275 | 0.271 |
| Core/outer zone mean | 0.269 | 0.267 |

80% prediction intervals (CV+ (Barber et al. 2021), inner 5-fold, nested in the outer repeated 5-fold CV): coverage 0.805 (SD over repeats 0.010), mean width 1.52 WQS points. Coverage is marginal: on average over wards, not for every ward. Because the width is nearly constant, coverage was 0.61 for the 40 lowest-scoring wards, 1.00 for the middle quintile and 0.54 for the 40 highest-scoring wards, and by zone from 0.55 (Yelahanka) to 0.97 (Rajarajeshwari).

All learners on the same folds (random cross-validation), compared with the final model by corrected resampled t-tests (Nadeau-Bengio), Holm-adjusted over the 11 comparisons:

| Model | R² (95% CI) | p vs final model (unadjusted; Holm-adjusted) |
|---|---|---|
| Mean of training wards (null) | −0.008 (−0.036 to −0.007) | < 0.001; < 0.001 |
| OLS on population growth only | 0.275 (0.144–0.382) | 0.226; 1.000 |
| Core/outer zone mean | 0.269 (0.129–0.378) | 0.146; 1.000 |
| Ridge regression | 0.341 (0.221–0.429) | final model |
| Lasso | 0.316 (0.201–0.402) | 0.260; 1.000 |
| Elastic net | 0.339 (0.223–0.425) | 0.909; 1.000 |
| Partial least squares | 0.347 (0.197–0.451) | 0.820; 1.000 |
| Random forest | 0.351 (0.228–0.449) | 0.682; 1.000 |
| Extra trees | 0.354 (0.233–0.450) | 0.530; 1.000 |
| Gradient boosting | 0.323 (0.200–0.416) | 0.521; 1.000 |
| Stacked ensemble (ridge, extra trees, PLS) | 0.348 (0.209–0.450) | 0.742; 1.000 |
| Average of ridge and extra trees | 0.353 (0.229–0.449) | 0.353; 1.000 |

Source: `results/metrics.json` (`scripts/02_benchmark.py`); per-model details in `results/benchmark.csv` and `results/benchmark_tests.csv`.
<!-- END GENERATED performance -->

## How the model explains a ward

The model is linear in standardised inputs, so a prediction splits exactly into one contribution per
input: prediction = intercept + Σ coefficient × (value − training mean) / training SD. No sampling is
involved, so the explanations are deterministic.

- **Out of fold.** The ward diagnostics (`scripts/06_ward_diagnostics.py`, `wardq.explain`) do not
  use the final model's fit to the 198 wards at all. Each ward is explained by the fold models of the
  benchmark's repeated cross-validation that did not see it: their contributions are averaged over
  the 10 repeats, and their coefficients decide which indicators can be listed. A ward's own official
  score therefore cannot change its own report (tested by changing one ward's score).
- **Domains, not single inputs.** Contributions are summed per service domain. A domain is a material
  deficit only if its sum is −0.10 WQS points or lower in at least 8 of the 10 repeats. On this rule
  52 of 198 wards have at least one material deficit; the others get "No material deficit
  identified". The repeat-to-repeat variation of a domain sum is small (median SD 0.007 WQS points),
  so the "8 of 10" rule mainly removes the noise of how wards are split into folds; it does not
  measure the statistical uncertainty of the coefficients, which is larger.
- **Indicators.** A listed indicator must lower the prediction in at least 8 of the 10 repeats and by
  at least 0.01 WQS points on average (this minimum was added after review), lie on the less
  favourable side of the city median, belong to a material domain, and have a coefficient of the
  expected sign in the fold models that explained the ward in at least 8 of the 10 repeats.
- **Direction table.** Whether a higher value of an input is better, worse or neither (context) comes
  from the hand-reviewed `data/reference/feature_dictionary.csv`. Context inputs (household
  composition, tenure, assets, dwelling features such as kitchens and bathing facilities, cooking
  fuel, demographics) are never reported as a deficit.
- **Collinearity and influential wards.** For 5 of the 41 service features the final coefficient has
  the opposite sign to the expected direction (`results/final_model_coefficients.csv`). Mostly this is
  because many inputs (mostly census shares, also road density) are strongly correlated with each
  other; for `water_well_uncovered` it is a single influential ward (ward 47, whose share is about
  three times the next highest): refitted without it, the coefficient has the expected sign. In the
  diagnostics a contribution whose fold-model coefficient runs against the expected direction is
  never interpreted: it is neither listed nor counted in a service domain, but reported separately
  as "not interpreted". The what-if page flags these inputs.

## Bands

Where a ward sits in the city is reported as a band, not as a rank. There are five bands of 20% of the 198
wards, counted from the lowest score up: bottom fifth, lower fifth, middle fifth, upper fifth and top fifth.
A band follows the count of wards with a strictly lower score, so a tie is never split across a band edge and
a band holds about 40 wards (38 to 41 with these data). The same scores always give the same bands.

**Why a band and not a rank.** The 2013 overall score is an exact equal-weight average of its five front
scores; the dashboard's Scoring rule page fits the score on the five fronts and shows the check (five weights
of a fifth each and an exact fit). The order, however, is not stable. Between the official 2010 and 2013
rounds, from `data/reference/wqs2013_databook_categories.csv`, the median ward moved 38 places, 68% of wards
moved more than 20 places, the rank correlation was about a half, and only 20 of the 40 wards in the bottom
fifth of 2013 were also in the bottom fifth of 2010. With five bands a ward stayed in the same band 32% of the
time and within one band 75% of the time. A single rank therefore overclaims the precision of the data; a band is what the data
support.

**The names on the dashboard.** The bands are named for position only, counted from the lowest score up:
bottom fifth, lower fifth, middle fifth, upper fifth, top fifth. The **Ward recommendation** page orders the
wards by band (bottom first), then by the number of material deficit fronts, then by the size of those
deficits, and shows for each ward the single input whose best observed level is associated with the largest
rise in the prediction. That order is a reading order for a field audit; it is not a funding order, and it
is not evidence that one core ward is worse than another.

**What a band is not.** It is not a rank, not a rating and not a decision rule. Within the core the model
cannot separate wards (R² −0.11 around the core mean), so a difference of one band between
two core wards is not evidence that one ward is worse than the other. A band or a model-based what-if may be
used for screening and description; a ranking or funding decision about a ward still needs a field audit.

## A new year: three paths, one frozen model

The dashboard's **New year, same city** page accepts another year of data along three paths. Every path
uses the saved final 2013 ridge model (its saved penalty, the scaler learned on the 198 training wards, the
saved CV+ interval model). Nothing is fitted on an uploaded file, and the 2013 official view is never
overwritten.

- **Path 1, features in, score out.** A CSV of the 105 feature columns (no score column) is validated the
same way as the prediction tool and scored by the saved 2013 model, which gives the predicted score and
its 80% interval. One ward is enough. Rows outside the 2013 training range are allowed and flagged. The
page offers a download of the input plus `predicted_score`, `pi_lo`, `pi_hi`, and lets a file of 50 or
more wards be loaded as an uploaded year.
- **Path 2, score column in, full interface.** A CSV of the 105 feature columns plus a score column
(`score`, `total`, `wqs` or `predicted_score`) and at least 50 wards opens every page on that year. The
uploaded score column is that year's score; the saved 2013 weights are used unchanged for contributions,
what-if, simulate rank and diagnostics. Bands and tie-aware ranks are recomputed from that year's score
with the same names and rule as 2013, and what-if levels come from that year's wards. A file without a
score column is refused with a pointer to path 1.
- **Path 3, changed wards (crosswalk).** A GeoJSON of a later boundary is matched to the 198 old wards by
polygon intersection area. Composite matches (two or more old wards) are flagged, a ward overlapping none
is listed as no match and left out, and overlaps not summing to about one are flagged. Area-weighted
features are built from the old wards, scored as path 1, and can be loaded as an uploaded year whose maps
draw the new boundary; these numbers are labelled approximate, area-weighted from old wards.

Every page opened on an uploaded year says the year and the source of its score: predicted by the 2013
model when the column is `predicted_score`, otherwise from the uploaded file. The sidebar **Year** switcher
lists `2013 official` and the uploaded years of the session; switching back restores the 2013 view exactly.
No path checks a new year's bands against a real survey: between the 2010 and 2013 rounds the same band
held for 32% of wards and a ward stayed within one band 75% of the time. Inside the core the model cannot
separate wards, and an uploaded year keeps the core caveat. None of this is causal, and uploaded data is
held in the session only, never written to disk.

## The dashboard pages

The dashboard (`dashboard/app.py`) shows the frozen 2013 file and, through the sidebar Year switcher,
any uploaded year of the session. Its pages, in order: **Overview** (wards covered, mean total, R² with
its interval, the five bands and their counts, how stable the bands are between the two rounds, how to
read the app, one map), **Maps** (one map per front), **Simulate rank**, **New year, same city** (the
three paths and the crosswalk), **Map**, **Ward profile**, **Diagnostics** (the material deficit and the indicators to
examine), **What-if** (the single-input view, then "Moves that change the band" and "The best the
model allows"), **Compare wards**, **Rankings** (official score only), **Ward recommendation** (one
stated rule: bottom band first, then more material deficit fronts, then larger deficits; not a
funding order), **Scoring rule** (the official averaging rule and its check), **About**, and
**Technical view** (model, metrics, baselines, leakage checks, test count and the ledger of every
number with the file it comes from).

Every number is read from a shipped file at run time; `docs/LEDGER_CHECK.md` lists each one with its
source and the result of the check. The two model what-if sections are labelled as an association of
the model: the levels are values a real ward already reached, not a costed project, and the best
setting is an upper bound of the model, not a plan.

**A later boundary file.** The New year, same city page can read a later boundary GeoJSON and match each
of its wards to the 198-ward layer by shared area. The result is a crosswalk with the area share, a
composite flag for a new ward that overlaps two or more old wards, a flag when the overlaps do not sum
to about one, and a no-match flag for a ward that overlaps none; area-weighted features scored by the
2013 model are labelled approximate and are never a result on the new wards.

## Ethical considerations

- **Caste and tribe.** Scheduled Caste and Scheduled Tribe population shares are excluded from the
  model, the explanations, the dashboard and the prediction tool by design. Caste and tribe
  composition is not a service measure, and a public tool must not present it as "lowering the score"
  of a ward, as the earlier version did. Excluding the shares changes the cross-validated R² by −0.0006
  compared with the paper's otherwise identical model (`results/metrics.json`,
  `comparison_with_paper`).
- **Correlated information remains.** Assets, housing condition and household composition still
  carry socio-economic information that is correlated with caste, income and migration. These inputs
  are used for prediction but are marked as context: they are never reported as a deficit and cannot
  be changed on the what-if page. Predictions may still mirror socio-economic disadvantage. They must
  not be used to allocate or withhold resources.
- **Stigma and league tables.** Predictions are uncertain (80% intervals about 1.52 WQS points wide)
  and are never used to order wards. The dashboard reports where a ward sits as a band (see [Bands](#bands))
  and shows an exact rank of the model's prediction only next to its band and with the range of ranks that
  fits its 80% interval; the table order comes from the official score. No ward is labelled "good" or
  "bad".
- **Unequal accuracy.** The model mainly separates the outer zones from the core. Within the core
  wards it has no skill (R² −0.11 around the core-ward mean), and 46 of the 52 flagged wards lie in the
  outer zones. Its prediction intervals also miss more often for the wards with the lowest and the
  highest official scores (see Performance). A flag therefore often reflects the gap between core and outer wards rather than a
  failure specific to the ward.
- **Privacy.** The inputs are published ward-level aggregates. The model uses no personal data and
  supports no statement about individual households.
- **Inherited choices.** The target is Janaagraha's composite survey score, with its own selection
  and weighting of indicators. The model reproduces the score; it does not validate it.
- **Transparency.** Code, data, results and this card are public, and every number can be traced to a
  file and rebuilt with one command (`run_all.sh`).

## Caveats and recommendations

- **Use out-of-fold predictions for the 198 wards.** The final model was fitted on all 198 wards, so
  its predictions for them are in-sample fits. The honest predictions and intervals for these wards
  are in `results/ward_table.csv`. The prediction tool flags an input row that is identical to a
  training ward.
- **Respect the intervals.** An interval is on average about 1.52 WQS points wide, and its 80%
  coverage holds on average over wards, not for each ward; for the wards with the lowest and the
  highest official scores it is much lower (see Performance).
- **Do not extrapolate.** The tool flags inputs outside the range of the 198 wards. Predictions for
  such inputs, for later ward boundaries, for other cities or for other years are not supported, and
  the model is not a forecast of later years: the target is the 2013 score. The dashboard's new-year
  pages score a new year's features with the saved 2013 model, or open the app on a new year's score
  column; they never fit a model on the upload and never extend the 2013 model forward.
- **What-if changes are associations.** They show how the prediction moves when inputs change while
  everything else stays fixed. Some associations run against intuition, and none is an expected
  effect of an intervention.
- **Versions.** `wardq.models.load_final_model` refuses to load the model when numpy, pandas,
  scikit-learn, scipy, joblib or the processed data differ from this card, or when the model file's
  checksum does not match the card (a truncated, corrupted or replaced file). Retrain with
  `python scripts/05_train_final_model.py`.
- **Security.** A `.joblib` file runs code when it is loaded. Load only a model file that you built
  with `scripts/05_train_final_model.py` or that comes from a trusted copy of this repository.

## Loading the model

From the repository root:

```python
import sys
sys.path.insert(0, "src")

from wardq.features import load_ward_features
from wardq.models import load_final_model

final = load_final_model()            # checks versions and data against models/model_card.json
X = load_ward_features()              # or your own rows: the 105 features in dictionary order
pred, lo, hi = final["cvplus"].predict_interval(X, level=0.8)
```

For new wards, the command-line tool checks the inputs first and flags extrapolation
([PREDICT.md](PREDICT.md)).
