# Ledger check: every number on the dashboard pages

Run 4 of 5. This page checks each number the Streamlit pages show against the file it is read
from. Result on 15 December 2026, with `main` at `6c6c10f` (the commit before this run's commit)
and the shipped result files.

How the check was done:

1. Every number on a page is computed in `dashboard/app.py` from a file at run time; the app holds
   no result constant. `grep`-style review of `page_*` functions found the file each figure comes
   from and found no typed-in result value.
2. The values were read again straight from the files with a script outside the app, and compared
   with the page output in a browser (all 14 pages) and with the assertions in `tests/`.
3. Per-ward figures were spot-checked for ward 1 (Kempegowda Ward) and ward 6 (Thanisandra), the
   lowest-scoring ward.

Legend: **Pass** means the page shows the file's value at the stated precision. A number that
could not be traced is listed under [Untraced numbers](#untraced-numbers).

## The numbers, page by page

| Number shown | Where it appears | Value | Read from | Result |
|---|---|---|---|---|
| Wards covered, 198 | Sidebar, Overview card, About, Technical ledger | 198 | `results/metrics.json` (`n_wards`), checked against the row count of `results/ward_table.csv` | Pass |
| Mean official total, 2013 | Overview card and prose | 4.4 (4.3549) | `data/processed/wards.csv`, mean of `wqs_2013` | Pass |
| Cross-validated R², 0.341 (0.340795) | Sidebar, Overview, About (0.34), Technical | 0.340795 | `results/metrics.json` (`random_cv.r2_mean`) | Pass |
| R² 95% CI, 0.221 to 0.429 | Overview, About (0.22 to 0.43), Technical | [0.221259, 0.428504] | `results/metrics.json` (`random_cv.r2_ci95`) | Pass |
| SD over repeats, 0.017 | Technical metrics table | 0.01697 | `results/metrics.json` (`random_cv.r2_sd`) | Pass |
| Repeats, 10 | Overview help, Technical, About, Diagnostics | 10 | `results/metrics.json` (`random_cv.n_repeats`) | Pass |
| Band counts 40 / 41 / 40 / 39 / 38 | Overview band table and "Wards in the bottom fifth" card | 40, 41, 40, 39, 38 | Band rule on `results/ward_table.csv` (`wqs_2013`), `app.band_positions` | Pass |
| Band shares 20.2 / 20.7 / 20.2 / 19.7 / 19.2 % | Overview band table | counts / 198 | Same as above | Pass |
| Same band in 2010 and 2013, 32% | Overview, Simulate rank caption, Scoring rule | 0.3232 | `data/reference/wqs2013_databook_categories.csv` band positions of both rounds | Pass |
| Within one band, 75% | Overview, Simulate rank, Scoring rule | 0.7475 | Same file | Pass |
| Median move, 38 places | Overview, Simulate rank, Scoring rule | 38.5 → "38" | Same file (`wqs_2010_rank` minus `wqs_2013_rank`) | Pass |
| Moved more than 20 places, 68% | Scoring rule | 0.6818 | Same file | Pass |
| Rank correlation 2010 vs 2013, 0.49 | Scoring rule | 0.4926 | Same file | Pass |
| Bottom fifth kept, 20 of the 40 | Scoring rule | 20 of 40 | Same file | Pass |
| Front scores, one map each (0-10 scale) | Maps, Ward profile, Compare wards, Rankings | ward values | `results/ward_table.csv` (`water_2013` … `amenities_2013`) | Pass |
| Map colour limits, 0 and 10 | Maps colour bar | 0.0, 10.0 | Fixed scale in `map_figure`; the scores are on the 0-10 Databook scale | Pass |
| Official score, rank, Databook rank | Ward profile, Map, Compare, Rankings | e.g. ward 6: 2.36, rank 198 | `results/ward_table.csv` (`wqs_2013`, `rank_2013`, `rank_2013_databook`) | Pass |
| Out-of-fold prediction and 80% interval | Ward profile, Map, Simulate rank, Compare, Rankings | e.g. ward 6: 3.67, 2.92 to 4.44 | `results/ward_table.csv` (`pred_oof`, `pi80_lo`, `pi80_hi`) | Pass |
| Official minus prediction | Ward profile caption | e.g. ward 6: −1.31 | `results/ward_table.csv` (`residual`) | Pass |
| Zone, constituency, core or outer | Ward profile, Compare, sidebar | ward values | `results/ward_table.csv` (`zone`, `constituency`, `outer_zone`) | Pass |
| Zone and city medians of the five fronts | Ward profile component table | ward values | `results/ward_table.csv`, median over the zone or the city | Pass |
| Raw indicator values, medians and readings | Ward profile, Diagnostics indicators, Compare | ward values | `data/processed/ward_features.csv`; labels, units and directions from `data/reference/feature_dictionary.csv` | Pass |
| Domain contributions and SD over repeats | Diagnostics table and chart | e.g. ward 6: sanitation −0.33, water −0.24 | `results/ward_diagnostics.csv` | Pass |
| Material deficit rule: 0.10 points in 8 of 10 repeats | Diagnostics captions | 0.10, 8 of 10 | `results/ward_diagnostics_summary.json` (`rules`), `src/wardq/config.py` | Pass |
| Indicator rule: 0.01 points, 8 of 10 repeats | Diagnostics caption | 0.01, 8 of 10 | `results/ward_diagnostics_summary.json` (`rules.tau_indicator_wqs_points`, `min_repeats`) | Pass |
| Wards with a material deficit, 52 of 198 | Diagnostics caption | 52 | `results/ward_diagnostics_summary.json` (`n_wards_with_material_deficit`) | Pass |
| "No material deficit identified" for ward 168 | Diagnostics | none for ward 168 | `results/ward_deficits.csv` | Pass |
| Change in predicted WQS and its 90% range | What-if, Simulate rank | e.g. 0.000 / 0.000 to 0.000 by default | `wardq.models.predict_change` with `models/final_model.joblib` and its 500 ward-bootstrap refits | Pass |
| Bootstrap level, 90% | What-if and Simulate rank card labels | 0.9 | `models/model_card.json` (`uncertainty.what_if_range`), model file (`bootstrap_level`) | Pass |
| Per-input split of the change | What-if, Simulate rank tables | adds up to the change | Same call as above (linear model) | Pass |
| Range of ranks that fits the interval | Simulate rank, Compare wards | e.g. ward 6: 60 to 198 | `results/ward_table.csv` (`pi80_lo`, `pi80_hi`) and the other wards' `pred_oof` | Pass |
| Front cases: new score, change, range, band, bands moved | What-if "Moves that change the band" | e.g. ward 6 Sanitation: 4.05, +0.38 (+0.22 to +0.52), Bottom to Lower | Re-scored with `models/final_model.joblib`; input levels from `data/processed/ward_features.csv`; bands from the band rule | Pass |
| Best setting: best score, change, range, band, eight biggest inputs | What-if "The best the model allows" | e.g. ward 6: 5.07, +1.405 (0.967 to 1.717), Top fifth, four bands up, eight inputs listed | Same re-scoring; observed extremes from `data/processed/ward_features.csv` | Pass |
| Ward recommendation: band, deficit fronts, biggest lever, change | Ward recommendation table | 20 rows, all Bottom fifth; ward 6: +0.09 | `results/ward_deficits.csv` and the same re-scoring; top 20 only | Pass |
| New-year path 1: predicted score and 80% interval | New year, same city | computed per ward | The saved 2013 model (`models/final_model.joblib`) on the uploaded features | Pass |
| New-year path 2: score column, bands and ranks | New year, same city | computed per ward | The uploaded score column; bands and tie-aware ranks recomputed from it | Pass |
| Crosswalk: overlap shares, composite and no-match flags | New year, same city | computed per ward | Uploaded boundary GeoJSON intersected with `data/raw/BBMP_oldWards.geojson` | Pass |
| Scoring rule: fitted weights 0.1998 to 0.2003 | Scoring rule table | e.g. Water 0.1998 | Least squares on `data/processed/wards.csv` (`wqs_2013` on the five fronts), computed when the page opens | Pass |
| Scoring rule: largest distance from 0.200, R², residual SD, mean gap | Scoring rule cards | 0.0003, 1.0000, 0.0029, 0.0025 | Same fit | Pass |
| Scoring rule: constant −0.0005 | Scoring rule caption | −0.00049 | Same fit | Pass |
| Databook check: largest gap 0.006, mean gap 0.002, 0 wards beyond | Scoring rule | 0.006, 0.0025, 0 | `data/reference/wqs2013_databook_categories.csv` | Pass |
| 2010 weights 0.249 / 0.082 / 0.239 / 0.250 / 0.097, R² 0.975 | Scoring rule | as shown | Same Databook file, 2010 columns | Pass |
| Leave-one-zone-out R², 0.333 | About (0.33), Technical | 0.333398 | `results/metrics.json` (`lozo.r2_mean`) | Pass |
| LOZO 95% CI, 0.212 to 0.422 | Technical | [0.211936, 0.421753] | `results/metrics.json` (`lozo.r2_ci95`) | Pass |
| RMSE / MAE, 0.579672 / 0.449382 | About (0.58), Technical | as shown | `results/metrics.json` (`random_cv.rmse`, `random_cv.mae`) | Pass |
| Spearman 0.489994 (0.49) | About, Technical | 0.489994 | `results/metrics.json` (`random_cv.spearman`) | Pass |
| Bottom-20% precision 0.65 (0.6475) | About (65%), Technical | 0.6475 | `results/metrics.json` (`random_cv.bottom20_precision`) | Pass |
| Interval coverage 0.805, shown intervals 0.803, width 1.52 | About, Technical | 0.8045, 0.8030, 1.5242 | `results/metrics.json` (`intervals`) | Pass |
| Coverage by quintile, 61% lowest and 54% highest | About | 0.6125, 0.54 | `results/metrics.json` (`intervals.conditional_coverage`) | Pass |
| Cluster CIs: constituencies 0.15 to 0.45; zones 0.10 to 0.48 | About | [0.154, 0.451]; [0.098, 0.476] | `results/metrics.json` (`r2_ci95_cluster`) | Pass |
| Baselines: null −0.008, growth 0.275, core/outer 0.269 | About, Technical | as shown | `results/metrics.json` (`baselines`) | Pass |
| Learner R² (lasso 0.316 … extra trees 0.354) and Holm p | About table, Technical | as shown | `results/metrics.json` (`models_random_cv_r2`, `tests_vs_final_model`) | Pass |
| Core-ward skill: R² −0.11, Spearman 0.04, 132 core wards | About, Rankings, Ward recommendation, Overview | −0.113, 0.038, 132 | `results/metrics.json` (`within_group.core`) | Pass |
| Outer-ward R², 0.26, 66 wards | About | 0.261, 66 | `results/metrics.json` (`within_group.outer`) | Pass |
| Leakage: median 0.69 and 0.29, p95 0.823, 4% reach 0.827 | Technical | 0.687, 0.293, 0.823, 0.04 | `results/leakage_demo.json` (`a_holdouts.test_r2.et_draft`) | Pass |
| Model: ridge, alpha 731.8, 105 inputs, target `wqs_2013`, seed 2026 | Technical | 731.82, 105, 198, 2026 | `models/model_card.json` | Pass |
| CV design: repeated 5-fold × 10, seed 2026, 8 zones | About, Technical, Diagnostics | as stated | `results/metrics.json` (`cv`), `models/model_card.json` | Pass |
| Test count, 297 | Technical ledger | 297 | Count of `def test_` in `tests/test_*.py` at run time (`app.test_function_count`), not a stored number | Pass |
| Ledger rows themselves (13 groups) | Technical view | as listed | The files named in each row of that table | Pass |
| "243 wards" (2022 layer, not in the app) | Overview prose and help | 243 | `dashboard/README.md` and the published delimitation; no 2022 file ships, so no 2022 number is shown | Pass (stated as absent) |

## Untraced numbers

None. Every number in the table above is computed from a shipped file at run time. The three
numbers that are not read from a result file are labelled as such on the page:

- **Test count (297)**: a count of test functions in the repository, computed live; the page says
  that parametrised cases make the pytest run longer.
- **Map scale 0 and 10**: the published 0-10 range of the WQS, used as a fixed colour scale so the
  five front maps can be compared; not a result value.
- **243** (2022 wards): named on the Overview page only to say that layer is **not** in the app.

## Numbers that were changed in this run

Two numbers looked wrong when the pages were opened in the browser and were fixed, with no change
to any model result:

1. Overview "Share of the wards" showed the raw fraction (0.202) under a header that promised a
   share. It now shows 20.2% and the column is named `Share of the wards (%)`.
2. Simulate rank, with nothing changed, said the ranks that fit the score range were "168 to 168",
   while the card above said the model rank that fits the 80% interval was 60 to 198. A zero change
   left a zero-width range. It now uses the ward's 80% interval when nothing has changed, and says
   which interval it used.

No model result, metric or interval was changed in this run.

## Crash found after the browser check

Clicking What-if and scrolling to "Moves that change the band" raised
`KeyError: 'Styler.apply and .map are not compatible with non-unique index or columns'`. pandas'
Styler refuses a frame with a repeated index value or column name. `wrap_table` now resets the index
and gives every column a unique name before the table is drawn, so every wrapped table (Ward
recommendation, both What-if sections and the Technical-view ledger) is protected. Held by
`tests/test_dashboard.py::test_wrap_table_accepts_a_frame_with_a_repeated_index_and_column` and
`test_whatif_band_moves_table_renders_for_two_wards` (wards 6 and 168). The table values are
unchanged.
