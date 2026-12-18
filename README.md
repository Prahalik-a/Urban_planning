# Bengaluru ward quality: what census data can and cannot predict

This repository predicts and explains the **Janaagraha Ward Quality Score (WQS) 2013** of Bengaluru's
198 BBMP wards (2009-2022 delimitation) from Census 2011 and municipal data, and shows the results in a
Streamlit dashboard. It is the corrected, leakage-audited version of an earlier student project and a
companion to the paper cited [below](#citation): it adds the dashboard, the prediction tool and the
ward diagnostics. The paper's own analysis code is deposited separately. The numbers here differ
slightly from the paper's where the specification differs (most notably, the Scheduled Caste/Tribe
shares are not used; see `comparison_with_paper` in `results/metrics.json` and section 9 of
[docs/LEAKAGE.md](docs/LEAKAGE.md)).

What it does, step by step:

1. **Builds one ward table** with the official target (the Janaagraha Databook score) and 105
   documented, target-free features for the 198 BBMP wards (`scripts/01_build_dataset.py`,
   `src/wardq/data.py`, `src/wardq/features.py`, `data/reference/feature_dictionary.csv`).
2. **Benchmarks twelve models**, from simple baselines to linear models, partial least squares, tree
   ensembles and a stack, with repeated cross-validation, hyper-parameter tuning nested inside every
   training fold, and leave-one-zone-out spatial validation. The final model, ridge regression, was
   chosen before this benchmark, on the basis of the paper's earlier benchmark of the same wards
   (`scripts/02_benchmark.py`).
3. **Measures what went wrong before**: how the earlier draft's headline came about
   (`scripts/03_leakage_demo.py`), and whether feature selection or preprocessing helps when every
   variant is scored on the same folds (`scripts/04_ablation.py`).
4. **Trains the final model** on all wards, with CV+ prediction intervals and a model card
   (`scripts/05_train_final_model.py`).
5. **Explains each ward's out-of-fold prediction** by service domain and flags only material deficits
   that are stable across cross-validation repeats (`scripts/06_ward_diagnostics.py`).
6. **Shows it** in a dashboard (`dashboard/app.py`) and offers a command-line prediction tool with
   input checks and intervals (`tools/predict_from_inputs.py`).

## Headline results

<!-- BEGIN GENERATED headline: written by python tests/test_reproducibility.py --refresh from results/metrics.json; do not edit by hand -->
| Measure | Value |
|---|---|
| Final model | Ridge regression, chosen before this benchmark, for its exact explanations, on the basis of the paper's earlier benchmark of the same wards (where it was not the most accurate learner); not selected on these results |
| Data | 198 wards, 105 features; target: Official Janaagraha Ward Quality Score 2013 (Databook), 0-10 scale |
| Validation | repeated 5-fold x 10 (seed 2026); hyper-parameters tuned inside every training fold (nested); no augmentation. Spatial: leave-one-zone-out (8 BBMP zones). |
| R², random cross-validation | **0.341** (SD over repeats 0.017; 95% ward-bootstrap CI 0.221–0.429; resampling whole assembly constituencies (28) instead: 0.154–0.451) |
| R², leave-one-zone-out | 0.333 (95% CI resampling the 8 zones: 0.098–0.476; ward bootstrap 0.212–0.422) |
| RMSE / MAE | 0.580 / 0.449 WQS points |
| Spearman rank correlation | 0.490 |
| Bottom-20% precision | 0.65 (share of the 20% lowest-scoring wards that are also among the 20% with the lowest predictions) |
| Baselines, R² | city mean −0.008; population growth only 0.275; core or outer zone only 0.269 |
| Other learners, R² | 0.316 (lasso) to 0.354 (extra trees); after Holm adjustment only the mean of training wards (null) differs from ridge regression |
| 80% prediction intervals | coverage 0.805, mean width 1.52 WQS points (CV+ (Barber et al. 2021), inner 5-fold, nested in the outer repeated 5-fold CV); coverage is uneven between kinds of ward (see Limitations) |

Source: `results/metrics.json`, written by `scripts/02_benchmark.py`. Every number is a pooled out-of-fold estimate: each ward is predicted by models that never saw it. The bootstrap CIs hold these predictions fixed, so they understate the uncertainty somewhat; the ward bootstrap also treats wards as independent.
<!-- END GENERATED headline -->

What these numbers mean:

- **About a third of the variation is predictable.** Census and municipal data account for about a
  third of the differences in the official score between wards (cross-validated R² 0.34, 95% CI
  0.22–0.43). The other two thirds are not predicted by any of the twelve models tried.
- **The confidence intervals are somewhat optimistic.** They resample wards with the predictions
  held fixed and treat wards as independent. Resampling whole assembly constituencies instead gives
  0.15–0.45, and for leave-one-zone-out, resampling the eight zones gives 0.10–0.48.
- **Most of it is the step between the core and the outer zones.** The five outer zones, created when
  BBMP was formed in 2007, score lower on average. A baseline that knows only whether a ward lies in an
  outer zone reaches R² 0.27, and population growth alone reaches R² 0.27. The 105-feature model is
  not detectably better than either (corrected paired t-tests: p = 0.15 against the zone baseline
  and p = 0.23 against the growth baseline; Holm-adjusted over the 11 comparisons, 1.00 for both).
- **No skill within the core.** Within the 132 core wards, the out-of-fold predictions do not
  separate better from worse wards (R² −0.11 around the core-ward mean, Spearman rank correlation
  0.04); within the 66 outer wards they do better (R² 0.26 around the outer-ward mean). Source:
  `results/metrics.json` (`within_group`). The core/outer split itself is uncertain for a few wards
  (the Databook counts 136 core wards; see [docs/DATA.md](docs/DATA.md)), and core-dependent results
  vary somewhat with it. The dashboard shows this caveat for every core ward.
- **Individual predictions are rough.** An 80% prediction interval is on average 1.52 WQS points
  wide, while the official scores range from 2.36 to 6.23. The intervals contain the official score
  for 80.5% of wards: on average over wards, not for every ward. Because their width is nearly
  constant, they miss most often where it matters most: they covered 61% of the 40 lowest-scoring
  wards and 54% of the 40 highest-scoring wards, against 100% of the middle quintile, and by zone
  from 55% (Yelahanka) to 97% (Rajarajeshwari). The dashboard therefore shows predictions with their
  intervals and never ranks wards by them.
- **No learner is detectably more accurate.** The highest cross-validated R² of any learner is 0.35
  (extra trees), against 0.34 for ridge regression, and no learner except the null model differs
  from ridge after Holm adjustment; with 198 wards these tests have little power, so small
  differences cannot be ruled out. Ridge was chosen before this benchmark, on the paper's earlier
  benchmark of the same wards (where it was not the most accurate learner either), because its
  explanations are exact and no learner is detectably more accurate than it.
- **It holds when whole zones are held out.** Predicting each of the eight zones with a model fitted on the
  other seven gives R² 0.33 (leave-one-zone-out).

Other results, each read from a result file:

- **Ward diagnostics.** 52 of 198 wards have a material deficit: a service domain (household water
  access, household sanitation and drainage, energy, public infrastructure or solid waste) whose
  out-of-fold contribution to the predicted score is −0.10 WQS points or lower in at least 8 of the 10
  cross-validation repeats. All the other 146 wards get "No material deficit identified", among them
  ward 168, which has the best official score. Every part of a ward's report comes from models that
  never saw that ward. Context variables such as household size, assets, tenure, bathing facilities
  or mobile-phone ownership are never reported as a deficit, and neither are contributions whose
  coefficient runs against the reviewed direction. Indicators are worded as "associated with a lower
  predicted score; examine in a field audit". Source: `results/ward_diagnostics_summary.json`.
- **The earlier headline was leakage.** The earlier draft reported a test R² of 0.827 for extra trees.
  Repeating its protocol on 100 random 33-ward hold-outs, extra trees reach a median R² of 0.69 when
  the synthetic copies are made before the test wards are set aside, and 0.29 without augmentation.
  The draft's own split (seed 42) lies at the 95th percentile of the 100 hold-outs, and reporting the
  best of 12 models on a single split adds +0.072 R² of optimism on average. Source:
  `results/leakage_demo.json`, explained in [docs/LEAKAGE.md](docs/LEAKAGE.md).
- **Feature selection and preprocessing do not help.** On identical folds, none of the 12
  preprocessing and feature-selection variants (raw units, PCA, correlation and univariate filters
  and the earlier draft's selection, each with ridge and with extra trees) differs from the reference
  after Holm adjustment. Source: `results/ablation.json`, explained in
  [docs/ABLATION.md](docs/ABLATION.md).

## What changed from the earlier version

The earlier version of this project reported a test R² of about 0.82. That figure came from data
leakage (synthetic near-copies of the test wards in the training data) and is **withdrawn**, together
with the dashboard and the "main area of lack" report built on it. This version was rebuilt from the
data up:

- **No augmentation, honest validation.** Every accuracy figure is a repeated cross-validation estimate with
  tuning nested inside the training folds; the final model was declared in advance; the old leak is
  measured, not repeated.
- **Correct data.** The target is the official Databook score for every ward (ward 1 now has the
  official 3.63; it was 3.36). Duplicated wards are removed after checking that the copies agree.
  Zones come from a documented lookup (the BBMP zone map of 2013, through the public ward list). Columns that are not what their names say (an identifier-like
  hospital field, "unemployed" persons who are in fact all non-workers, a "labour force" equal to the
  population) and the July-2025 water data are excluded, and caste and tribe shares are not used.
- **Honest explanations.** Ward diagnostics come from exact, deterministic, out-of-fold linear
  contributions, a hand-reviewed direction table and a materiality and stability rule, with "No
  material deficit identified" as a possible answer.
- **Sequence modelling removed.** The earlier R² of −5.4 came from time-series cross-validation on
  wards ordered by their number, which have no time order. It is not replaced: spatial validation
  (leave-one-zone-out) answers the question that matters here.
- **A dashboard that does not mislead.** The map uses the 198-ward boundaries of the data; a what-if
  change is the prediction after the change minus the prediction before it (exactly 0 when nothing
  changes), with a bootstrap range and an "association, not cause" note; inputs are shown in their
  real units; every accuracy figure is read from `results/metrics.json`.
- **Reproducible.** One command rebuilds everything, all paths are relative, every package version
  is pinned, the saved model checks the installed versions and its own checksum, re-runs give
  identical files, every result records a fingerprint of the code and data it came from, and a test
  suite checks the data, the models, the explanations, the dashboard, the tool and this README.

Issue by issue, with the old and new code and the test that verifies each fix:
[ISSUES_FIXED.md](ISSUES_FIXED.md).

## Install

Python 3.13 is required (the results were produced with Python 3.13.11). From the repository root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
```

`requirements.txt` pins the direct dependencies; `requirements-lock.txt` pins every package, direct and
transitive, of the environment that produced the results (regenerate it with
`python tests/test_reproducibility.py --write-lock`). The saved model
(`models/final_model.joblib`) loads only under the versions recorded in `models/model_card.json`;
with other versions, `wardq.models.load_final_model` stops and tells you to retrain it with
`python scripts/05_train_final_model.py`. For the dashboard alone, `dashboard/requirements.txt` is
enough.

**The reference platform.** The results, the saved model and `requirements-lock.txt` come from Windows
AMD64 with Python 3.13.11. A clean run on Linux with Python 3.13 gives the same headline metrics to the
last decimal. Small platform effects remain: the maths library can differ in the last bit of a derived
feature, and the leakage demonstration moves in the fourth decimal (Wilcoxon p). Checks that depend on
those bytes hold only on the reference platform and skip elsewhere: the exact package set of the lock
file, the Python version stated here, and the numbers quoted in [docs/LEAKAGE.md](docs/LEAKAGE.md).

## Run

**Everything, with one command:**

```bash
bash run_all.sh                            # uses `python` on PATH
PYTHON=.venv/bin/python bash run_all.sh    # or name the interpreter
bash run_all.sh --recompute                # ignore the cross-validation caches
```

`run_all.sh` runs the numbered scripts in order, regenerates the input templates
(`tools/predict_from_inputs.py --write-templates`) and the generated parts of the documentation
(`tests/test_dictionary.py --refresh`, `tests/test_reproducibility.py --refresh`), then runs the whole
test suite, and stops at the first failure. Hand-written numbers in this README and the other
documents are not rewritten: the tests compare them with the result files and name any sentence that
needs updating. It sets `OMP_NUM_THREADS=1`; the scripts use at most three worker processes. Without
caches the run takes 45-60 minutes on three cores, most of it in step 02; with the caches in
`results/cache/` it takes about ten minutes. All results are seeded (seed 2026): re-running gives
identical CSV and JSON files.

| Step | Script | Needs | Writes |
|---|---|---|---|
| 01 | `scripts/01_build_dataset.py` | `data/raw/`, `data/reference/` | `data/processed/` (ward table, features, data-quality report) |
| 02 | `scripts/02_benchmark.py` | 01 | `results/metrics.json`, `results/benchmark.csv`, `results/oof_predictions.csv`, `results/ward_table.csv`, hyper-parameters, intervals |
| 03 | `scripts/03_leakage_demo.py` | 01, 02 | `results/leakage_demo.json`, `results/figures/leakage_demo.png` |
| 04 | `scripts/04_ablation.py` | 01 | `results/ablation.csv`, `results/ablation.json`, `results/figures/ablation.png`, the results section of `docs/ABLATION.md` |
| 05 | `scripts/05_train_final_model.py` | 02 | `models/final_model.joblib`, `models/model_card.json`, `results/final_model_coefficients.csv` |
| 06 | `scripts/06_ward_diagnostics.py` | 01, 02 | `results/ward_diagnostics.csv`, `results/ward_deficits.csv`, `results/ward_diagnostics_summary.json` |

**Dashboard** (Overview, Maps, Simulate rank, New year same city, Map, Ward profile, Diagnostics,
What-if, Compare wards, Rankings, Ward recommendation, Scoring rule, About, Technical view):

```bash
streamlit run dashboard/app.py
```

It only reads the result files and never re-estimates anything. Pages, sources of every number and
how to publish it on Streamlit Community Cloud: [dashboard/README.md](dashboard/README.md).

A ward's position is shown as one of five bands of 20% of the 198 wards, counted from the lowest
score up: bottom fifth, lower fifth, middle fifth, upper fifth and top fifth. The dashboard has three
pages that use the bands: **Overview** (first), **Ward recommendation** (after Rankings) and
**Technical view** (last, with the ledger of every number). The What-if page adds two model what-if
sections below the single-input view: "Moves that change the band" and "The best the model allows".

The limits are stated on the pages and again [below](#limitations): 198 wards
of the 2009-2022 layering only (not the 243-ward 2022 layer), the model is not a forecast of later
years, core wards cannot be separated from one another, Janaagraha's indicator rules are not published,
and a crosswalk from an uploaded boundary file is approximate.

**Prediction tool** (predicted WQS with an 80% interval and extrapolation flags, from raw census and
municipal columns or from the model's features):

```bash
python tools/predict_from_inputs.py --input templates/input_template_features.csv --output predictions.csv
```

Input formats, checks and output columns: [docs/PREDICT.md](docs/PREDICT.md).

**Tests** (after the scripts; `run_all.sh` runs them too):

```bash
python -m pytest -q
```

**Reading the result files.** The CSV files keep the model name `null` (the city-mean baseline) as a
label. Plain `pd.read_csv` would turn it into a missing value; read them with
`wardq.validation.read_result_csv`, or pass `keep_default_na=False`.

## Repository layout

```
run_all.sh               one command: scripts 01-06 (and 07 if present), generated files, then the tests
requirements.txt         exact versions of the direct dependencies (Python 3.13)
requirements-lock.txt    exact versions of every package, direct and transitive
README.md                this file
ISSUES_FIXED.md          every issue of the earlier version: what was wrong, what changed, which test checks it
src/wardq/               the package
  config.py              paths (relative to the repository root) and pre-declared constants
  data.py                the 198-ward table: official target, deduplication, zones, column checks
  features.py            documented, target-free feature rules, checked against the dictionary
  models.py              model zoo with nested tuning; final-model loader with version check
  validation.py          repeated K-fold and leave-one-zone-out CV, metrics, corrected t-test
  uncertainty.py         CV+ prediction intervals, nested in the outer CV
  explain.py             out-of-fold linear contributions and ward diagnostics
  transformers.py        in-fold feature filters (ablation only)
  augmentation.py        the earlier draft's augmentation (leakage demonstration only)
scripts/                 01_build_dataset.py ... 06_ward_diagnostics.py
dashboard/               Streamlit app, its pinned requirements and its README
tools/                   predict_from_inputs.py (command-line predictions)
templates/               input templates of the prediction tool (raw and feature format)
data/raw/                merged ward table and the 198-ward boundary layer (inputs, never edited)
data/reference/          official WQS 2013 scores, ward-zone lookup, feature dictionary
data/LICENCES.md         terms and attribution of every shipped and generated data file
data/processed/          built by step 01
results/                 every number and figure (steps 02-06); results/cache/ is not tracked
models/                  final model and model card (step 05)
docs/                    DATA, LEAKAGE, ABLATION, PREDICT and MODEL_CARD documents
tests/                   pytest suite
```

## Data sources and licences

All inputs are public. Full details, the excluded columns and why, the corrections made when loading
and SHA-256 checksums are in [docs/DATA.md](docs/DATA.md); the terms of every shipped and generated
data file, with the licence links and the attribution each needs, are in
[data/LICENCES.md](data/LICENCES.md).

| Data | Source | Period | Licence |
|---|---|---|---|
| Target: WQS 2013 and its five components | Janaagraha Centre for Citizenship and Democracy, *Ward Quality Score Databook 2013* | survey 2012-13 | none stated; redistribution terms to be confirmed by the authors |
| Household access, housing, assets, population | Census of India 2011 (houselisting and population tables), via OpenCity | 2010-11 | stated on OpenCity as "Other (Public Domain)" |
| Household count, workers | MoHUA Smart Cities Mission, City Profile: Bengaluru (data.gov.in) | 2011 | GODL-India |
| Roads, streetlights, parks, playgrounds, lakes, bus stops, schools, public goods | BBMP and BMTC inventories, via OpenCity | undated, after 2013 | OpenCity site terms (non-commercial) where no licence is stated |
| Solid waste | MoHUA Smart Cities Mission, Solid Waste Management: Bengaluru (data.gov.in) | January 2019 | GODL-India |
| Ward boundaries, 2001 population | DataMeet, Municipal_Spatial_Data, `BBMP_oldWards.geojson` | 2009 boundaries | CC BY-SA 2.5 India |
| Zones and constituencies | Wikipedia, *List of wards in Bangalore (2009-2023)*, revision 1355889024 | 2009 wards | CC BY-SA 4.0 |

Wherever the map is shown, the boundaries must be attributed: "Ward boundaries: DataMeet,
Municipal_Spatial_Data, BBMP_oldWards.geojson (CC BY-SA 2.5 India)".

**Before a public release** (open items in [data/LICENCES.md](data/LICENCES.md)): the authors must
obtain and record Janaagraha's permission to redistribute the Databook scores, which are in the
reference data and in many generated files; choose a code licence; decide whether to ship
`data/raw/cleaned_dataset.csv` without its unused July-2025 water columns, whose source and licence
are unknown; and check that the share-alike and non-commercial terms of the sources can be met
together.

## Limitations

- **Only about a third of the variance is predictable** (R² 0.34, 95% CI 0.22–0.43). Most of the
  differences between wards in the 2013 score are not explained by census and municipal data.
- **The signal is mostly the core/outer step.** Whether a ward lies in an outer zone, or how fast its
  population grew, predicts nearly as much as all 105 features together. Within the 132 core wards
  the model has no skill (R² −0.11 around the core-ward mean, Spearman rank correlation 0.04), and the
  core/outer classification is itself uncertain for a few wards.
- **Individual predictions are uncertain.** The 80% intervals are on average 1.52 WQS points wide
  on a scale where the official scores range from 2.36 to 6.23, and their coverage holds on average
  over wards, not ward by ward: it is much lower for the wards with the lowest and the highest
  official scores (61% and 54%).
- **Optimistic confidence intervals.** The 95% CIs hold the out-of-fold predictions fixed; the ward
  bootstrap also treats wards as independent. Resampling constituencies or zones gives wider
  intervals (see above), and with eight zones the leave-one-zone-out estimate rests on eight folds.
- **Ward boundaries.** Everything refers to the 198 wards of the 2009-2022 delimitation. The results
  do not transfer to the 2022 (243-ward) or later delimitations, to other cities or to other years.
  The New year, same city page can match a later boundary file to these wards by area and score the
  area-weighted features, but that crosswalk is approximate, composite and unmatched wards are
  flagged, and it is never shown as a result on the new wards.
- **A new year is not a forecast.** The New year, same city page has three paths, all using the saved
  2013 ridge model and its 80% interval without fitting anything on the upload: score a year's wards
  from their 105 features (path 1), open the full app on a year with a score column (path 2), or match
  changed wards by area and score their area-weighted features (path 3). A new year's bands have not
  been checked against a real survey. Janaagraha's indicator rules, which would be needed to build
  front scores from a raw survey, are not published.
- **Timing.** The target is the 2013 index (survey 2012-13). The census inputs describe 2010-11; the
  municipal inventories are undated and later, and the solid-waste tables date from 2019. Rates
  divide these later counts by 2011 populations.
- **Associations, not causes.** The model learns associations across 198 wards. Coefficients of
  correlated census shares are not separately identifiable, some associations run against intuition,
  and neither the diagnostics nor the what-if page say what an intervention would change.
  Diagnostics explain the model's prediction, not the official score, and are prompts for a field
  audit.
- **Ward averages.** Ward-level shares say nothing about individual households or streets.
- **Small sample.** With 198 wards, differences of a few hundredths of R² between learners or
  variants are within the noise; the confidence intervals above show how wide it is.

The model card ([docs/MODEL_CARD.md](docs/MODEL_CARD.md)) lists the intended uses, the uses it is
not meant for and the ethical considerations, including why caste and tribe shares are excluded.

## Citation

If you use this code or the derived data, please cite the paper and the data sources listed in
[docs/DATA.md](docs/DATA.md):

> Pati, P. B., Nambiar, A., Nivarthi, P., & Nambiar, S. *How much of ward service quality can census data predict? Leakage-audited, spatially validated evidence from Bengaluru's 198 wards.* Manuscript in preparation.

```bibtex
@unpublished{pati_ward_quality,
  author = {Pati, Peeta Basa and Nambiar, Agastya and Nivarthi, Prahalika and Nambiar, Sahil},
  title  = {How much of ward service quality can census data predict? {Leakage-audited}, spatially
            validated evidence from {Bengaluru's} 198 wards},
  note   = {Manuscript in preparation}
}
```

## Licence

Licence: to be chosen by the authors (code) — data licences in docs/DATA.md

Until the authors choose a code licence, no licence is granted for the code. The data keep the terms
of their sources ([data/LICENCES.md](data/LICENCES.md), [docs/DATA.md](docs/DATA.md)).
