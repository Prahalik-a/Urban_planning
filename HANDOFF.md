# Project handoff: Bengaluru Ward Quality Score

## Current status

This directory is the corrected, leakage-audited version of an earlier student machine-learning project. It predicts the Janaagraha Ward Quality Score (WQS) 2013 for Bengaluru's 198 wards from 105 documented Census and municipal features.

The correct headline is modest predictive performance, not the earlier `R2 ~ 0.83` claim:

- Final model: ridge regression.
- Validation: nested repeated 5-fold cross-validation, 10 repeats, seed 2026; no augmentation.
- Random-CV R2: 0.341 (SD 0.017; ward-bootstrap 95% CI 0.221-0.429).
- Leave-one-zone-out R2: 0.333 (ward-bootstrap 95% CI 0.212-0.422).
- RMSE / MAE: 0.580 / 0.449 WQS points.
- Dataset: 198 unique wards; target is the official 2013 Databook WQS on a 0-10 scale.

Do not describe the model as a tool for ranking, funding or automatically prioritising wards. It is a research/screening model with uncertain individual predictions. The saved model, dashboard and prediction tool explicitly say that their outputs are associations, not causal intervention effects.

## How to reproduce

Use Python 3.13.11 and the pinned dependencies:

```bash
python3.13 -m venv .venv
source .venv/bin/activate               # Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements-lock.txt
bash run_all.sh --recompute
```

`run_all.sh` rebuilds data, benchmark, leakage audit, ablation, final model and ward diagnostics, refreshes generated documentation, then runs `pytest -q`. A clean recomputation can take roughly 45-60 minutes on three cores. The archive intentionally excludes `results/cache/`; this makes the run self-validating rather than dependent on cached metrics.

On Windows without Git Bash or WSL, run each command from `run_all.sh` in order with the selected Python interpreter. Do not use any of the historical folders or old ZIPs as an execution target.

## Which directory is authoritative

Only this directory is authoritative:

```text
new_ml_fixed/
```

The original delivery contained legacy directories called `new ml`, `ML Team18`, dashboards, nested archives and copies of scripts. They are historical evidence for the audit only. They contain leakage and must not be used to generate figures, train a model, or support paper claims.

## What was wrong in the old project

1. **Augmentation leakage.** Synthetic jitter/noise/mixup rows were made from all 198 wards before a train/test split. Variants of test wards therefore entered the training data. This inflated an extra-trees test score to approximately 0.83.
2. **Single favourable split and post-selection.** A 33-ward hold-out with seed 42 was unusually favourable, and model selection was effectively performed on that same test split.
3. **Global preprocessing leakage.** Scaling, correlation filtering, target-correlation filtering, PCA and related preprocessing were performed before splitting in some old scripts.
4. **Direct target leakage.** The old per-capita loop could create `PERCAP_score`; its outlier-count feature could also incorporate the target score.
5. **Incorrect target/data fields.** Ward 1 used a transposed project score (3.36 instead of official 3.63); duplicate wards existed; some named fields were not meaningful measures; July-2025 water variables were post-outcome and unreliable.
6. **Invalid dashboard/reporting model.** The old dashboard used a different, unevaluated in-sample/leaky model, displayed misleading what-if changes and historically used an incompatible ward-boundary layer.
7. **Sequence modelling.** Wards were incorrectly treated as an ordered time series.
8. **Unstable or misleading explanations.** The old SHAP/lack reports were based on fitted/leaky models and fragile substring direction rules.

## What the corrected project does

- Builds a one-row-per-ward table and replaces the project target with official Databook WQS 2013.
- Uses a documented 105-feature, target-free feature matrix. The feature dictionary records sources, units, domains and reviewed directions.
- Excludes the July-2025 BWSSB variables, a hospital identifier-like field, mislabeled employment fields, duplicate/complementary/near-constant fields and Scheduled Caste/Tribe shares.
- Uses `Pipeline`-based models so scaling and all tuning are fitted only on training data inside each outer fold.
- Uses repeated 5-fold CV, nested hyperparameter selection and leave-one-zone-out validation.
- Retains augmentation only in `scripts/03_leakage_demo.py` to demonstrate the old error. Tests ensure the production models never import or add augmented rows.
- Stores fold predictions, selected hyperparameters, model comparisons, prediction intervals, figures and fingerprints.
- Uses a final ridge pipeline fitted on all 198 wards only after evaluation; it is accompanied by a model card, version/data/model checksums, input-range checks and CV+ intervals.
- Produces ward diagnostics solely from out-of-fold ridge contributions. A ward can receive “No material deficit identified”; dashboard explanations do not claim causation.
- Uses the correct 198-ward boundary layer in the current dashboard and calculates what-if effects as modified prediction minus original prediction.

## Key scientific findings

- About one-third of between-ward variation in 2013 WQS is predictable from the available data; roughly two-thirds is not.
- The small apparent advantage of flexible learners is not statistically distinguishable from ridge under the declared validation protocol.
- Extra trees is the largest point estimate among learners (about 0.35 R2), but ridge was selected for transparent exact linear contributions and comparable performance.
- A core/outer-zone or population-growth baseline already accounts for much of the signal (about 0.27 R2). The model has little useful discrimination within core wards.
- The old approximately 0.83 score is explained by test-ward synthetic relatives plus a favourable split, not genuine generalisation.
- Correctly fold-contained augmentation provides at most small and unstable gains for extra trees and does not improve the selected ridge workflow; it is not part of the production model.
- Individual uncertainty is material: the 80% CV+ intervals average about 1.52 WQS points wide.

## Data and interpretation limitations

- There are only 198 wards in one city and one historical target year; this is not evidence of transfer to current 243-ward boundaries, another city or another time.
- Census variables are from 2010-11, the target is a 2012-13 survey, some municipal inventories are undated/post-2013, and solid-waste data are from January 2019. The project documents this non-contemporaneity. For a journal paper, make the census-only sensitivity result prominent and frame all claims as cross-sectional association/prediction, never causal effects.
- WQS is itself a composite index with inherited choices; predicting it does not validate the index.
- Collinearity means individual coefficient/SHAP-style attributions are not separately causal or necessarily stable.
- Prediction intervals have marginal, not group-wise guaranteed, coverage.
- Confirm Janaagraha Databook redistribution permission before publicly releasing the target data. If permission is unavailable, share code plus permitted derived outputs or data-acquisition instructions rather than restricted source data.

## Journal-writing guidance

The right paper is not “an ML system that accurately ranks wards.” It is a leakage-audited study of the limits of predicting ward-level service quality from census/administrative data.

Recommended central claim:

> After correcting augmentation and preprocessing leakage, available census and municipal data explain only about one-third of variation in Bengaluru’s 2013 Ward Quality Score; they capture a broad core-periphery gradient but cannot replace direct ward-level measurement.

State the withdrawn old result plainly. Report the full validation design, uncertainty intervals, spatial validation, data timing and limits before discussing model explanations. Make no causal recommendation from a coefficient or what-if display.

## Important files

- `README.md` — overview, commands and headline results.
- `ISSUES_FIXED.md` — mapping from historical defects to fixes and tests.
- `docs/LEAKAGE.md` — augmentation/leakage audit.
- `docs/DATA.md` — sources, column disposition and timing caveats.
- `docs/MODEL_CARD.md` — intended use, limitations and performance.
- `scripts/01_build_dataset.py` through `scripts/06_ward_diagnostics.py` — reproducible workflow.
- `src/wardq/` — reusable data, features, model, validation, uncertainty and explanation code.
- `tests/` — regression and integrity tests.
- `results/metrics.json` — source of final project metrics.
- `results/leakage_demo.json` — source of leakage-audit metrics.

## Before journal submission

1. Run `bash run_all.sh --recompute` in the pinned environment and retain the terminal log.
2. Ensure all tests pass and no generated result/document is stale.
3. Decide whether the census-only specification is the main manuscript result; at minimum, put it prominently in the main text/table.
4. Confirm source-data sharing and attribution rights.
5. Release only this cleaned repository, not the legacy project copies.
6. Keep the manuscript-analysis code, tables and figures in a separately versioned paper repository or supplementary archive, and make its feature/specification differences explicit.
