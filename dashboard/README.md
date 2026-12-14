# Ward quality dashboard

A Streamlit dashboard that shows the official Janaagraha Ward Quality Score (WQS) 2013 of
Bengaluru's 198 BBMP wards (2009-2022 delimitation). It sets the score next to what census and
municipal data predict, shows how that prediction breaks down by domain, and lets you see how the
prediction moves when you change the inputs.

The dashboard only **reads** result files. It never re-estimates anything, so every number it
shows can be traced back to a file in the repository. It deliberately shows no headline numbers of
its own: they come from `results/metrics.json`.

## Run it

From the repository root, with Python 3.13:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The dashboard needs the artefacts that the numbered scripts write. A fresh checkout of the
repository already contains them. If any are missing, run `bash run_all.sh`, or run the scripts
`01`, `02`, `05` and `06` in `scripts/` in that order. When a file is missing, the dashboard stops
and names the command that creates it.

The versions in `requirements.txt` are pinned to the versions that built the saved model.
`wardq.models.load_final_model` refuses to load the model with other versions of numpy, pandas,
scikit-learn, scipy or joblib. After an upgrade, run `python scripts/05_train_final_model.py`.
Only the What-if page needs the model; the other pages keep working and the What-if page shows the
error.

## Pages

| Page | What it shows | What it deliberately does not show |
|---|---|---|
| **Overview** (first) | The city landing page: the 198 wards covered (and that the 243-ward 2022 layer is not in the app), the mean official total, the cross-validated R² with its interval, how many wards sit in each of the five bands, how stable the bands are between the 2010 and 2013 rounds, a short "how to read this app" block and one map. | Any number that is not read from a shipped file, or a claim about the 2022 wards |
| **Maps** | One map per 2013 front, one above the other on a fixed 0-10 scale, on a plain land background with the zone boundaries; the hover gives the ward, its front score, the official score, the prediction and the ward's two least favourable indicators in that front. | Country borders, coastlines or tiles from a map server |
| **Simulate rank** | The ward's band on the official score, its tie-aware official rank, the out-of-fold prediction with its 80% interval, and the ward's band on the model's prediction (each card says which source it comes from); the what-if inputs; and after a change the new predicted score, the change with its bootstrap range, the new model band, how many bands it moved, the range of ranks that fits the score interval, the per-input split, and a "Can you trust this move?" line. | A promise that a change makes a ward better, a single model rank without its band and range, or causal wording |
| **New year, same city** | Two ways in for one year of data: (1) a CSV of the five front scores, whose total is computed by the official rule and whose bands come from those totals, and (2) a CSV of the 105 model inputs with a measured total, which retrains the pipeline and reports the cross-validated R² before any page opens. Also a template CSV download and a ward crosswalk from an uploaded 2022 boundary file, area-weighted, with split and no-match flags. Uploaded data stays in the session only. | A model on path 1 (the total is the rule, not a prediction), a crosswalk without the 2022 layer, or a stored upload |
| **Map** | Choropleth of the 198 wards, coloured by the official WQS 2013, one of its five components, the out-of-fold prediction, or the residual (official minus prediction). Optional zone boundaries; the ward chosen in the sidebar is outlined. | League-table labels of the kind the earlier dashboard used, or tiles from a map server |
| **Ward profile** | Official score (Databook) with two ranks of it: the tie-aware rank computed from the published two-decimal scores (ties share the best rank) and the Databook's own published rank (which breaks ties); zone and constituency; the out-of-fold prediction with its 80% interval; for core wards, the caveat that the model does not rank wards within the core; the five components against the zone and city medians; and the key inputs **in raw units** against the zone and city medians. All 105 inputs are in an expander. | In-sample predictions or scaled values |
| **Diagnostics** | The signed contribution of each service domain (and the inputs it counts) to the ward's out-of-fold prediction, plus the grey "not interpreted" and context bars; the material deficits, or "No material deficit identified"; the indicators to examine (first five, with a "show all" switch); caveats. | Causal or prescriptive advice, or context variables reported as a lack |
| **What-if** | The change in the final model's prediction when actionable inputs change: `predict(modified) - predict(unmodified)`, with its ward-bootstrap range (level and number of refits read from the model file) and an exact per-input split. A reset button puts the sliders back. Below it, two sections: each front set to two levels (the best value a real ward reaches, and the halfway point), with the band it moves to; and the best setting the model allows for the ward, labelled an upper bound of the model, not a plan. | A new official score, or causal wording |
| **Compare wards** | Up to four wards side by side: official scores with the official band, ranks each shown with that band, predictions with intervals and the model band, the model rank with the range that fits its interval, and inputs in raw units. | Rankings of predictions, or a rank shown without its band |
| **Rankings** | Wards ordered by the **official** WQS 2013 with tie-aware ranks, filterable by zone. Out-of-fold predictions and intervals are shown for context. | Ranks of predictions |
| **Ward recommendation** | The wards to look at first, by one stated rule (bottom band first, then more material deficit fronts, then larger deficits): ward, zone, band, the deficit fronts by name, the biggest single lever from the what-if machinery, the band change it associates with, and "inside the model's error" when that move is not reliable. | A funding order, or evidence that a core ward is worse than another core ward |
| **Scoring rule** | The official rule (the 2013 score is the average of the five fronts, quoted from the Databook), the check on this project's data (fitted weights, R², residual SD, mean gap), the check on the Databook's own table (largest gap 0.006), the 2010 weights for contrast, and why a band and not a rank. | A new model or different weights: the model is unchanged and never uses the five fronts as inputs |
| **About** | Accuracy (read from `results/metrics.json`), a comparison of the learners, data sources and licences, limitations, and the citation. | The withdrawn leaky accuracy of the earlier draft |
| **Technical view** (last) | The model (ridge, penalty, inputs, target, seed, interval method), the metrics with their intervals, the baselines and the other learners (the trees are not better), the leakage checks and what was withdrawn, the test count, and a ledger of every number on the pages with the file it is read from. | That the target is any year other than 2013, or a forecast of later years |

## Limits (the same on every page)

- **198 wards only.** Everything refers to the 2009-2022 delimitation. The 243-ward 2022 layer is not
  in the app, and the map draws the 198-ward layer that matches the data.
- **Not a forecast.** The target is the 2013 score. The model is not a forecast of later years, and
  no page promises what a change would achieve.
- **The core cannot be separated.** Among the core wards the model does not tell better from worse
  wards, so a band or a recommendation is not evidence that one core ward is worse than another.
- **The new-year rule is not published.** Front scores for another year must come from Janaagraha's
  own indicator rules, which are not published; the app accepts front scores but cannot build them.
- **The 2022 crosswalk is approximate.** A later boundary file is matched to these wards by shared
  area; a new ward that overlaps two old ones is flagged as split, and one that overlaps none is
  marked no match and never guessed.

## Files it reads

| File | Written by | Used for |
|---|---|---|
| `results/ward_table.csv` | `scripts/02_benchmark.py` | official scores, both ranks, zones, out-of-fold predictions (mean over the CV repeats), 80% intervals (nested CV+ bounds averaged over the same repeats, so the interval is centred on the prediction shown), residuals |
| `results/metrics.json` | `scripts/02_benchmark.py` | every accuracy figure |
| `results/ward_diagnostics.csv` | `scripts/06_ward_diagnostics.py` | domain contributions |
| `results/ward_deficits.csv` | `scripts/06_ward_diagnostics.py` | material deficits and indicators to examine |
| `models/final_model.joblib`, `models/model_card.json` | `scripts/05_train_final_model.py` | what-if changes, loaded through `wardq.models.load_final_model` |
| `data/processed/ward_features.csv` | `scripts/01_build_dataset.py` | model inputs in their raw units |
| `data/reference/feature_dictionary.csv` | part of the repository | labels, units, domains, directions, actionable flags, census questions |
| `data/raw/BBMP_oldWards.geojson` | part of the repository | ward boundaries |

Loads are cached (`st.cache_data` / `st.cache_resource`) and keyed on each file's modification
time, so a re-run of the scripts is picked up without restarting the app.

## How the earlier dashboards' problems are avoided

The numbers are the owner's issue numbers. `ISSUES_FIXED.md` in the repository root covers every
issue.

| Issue | What was wrong | What the dashboard does now | Test |
|---|---|---|---|
| 3 | The map used the 243-ward 2022 layer with 198-ward data, so wards were painted about 7.6 km from where they are. | It uses the 198-ward `BBMP_oldWards.geojson` joined on `properties.WARD_NO`. All 198 wards match, the names agree, and no polygon is left without data. | `tests/test_map.py` |
| 4 | "Score Change" was the model's prediction minus the actual score, so wards showed a change before any slider moved. | The change is `predict(modified) - predict(unmodified)` from the same final model. It is exactly `0.000` until an input changes, and there is no projected rank. | `test_whatif_defaults_show_exactly_zero`, `test_whatif_one_slider_changes_prediction_by_the_linear_amount` |
| 10 | The dashboard ran a model that was never evaluated. | Predictions are the benchmarked final model's out-of-fold predictions and intervals. The fitted final model is used only for what-if changes. | `test_profile_shows_official_score_oof_prediction_and_zone` |
| 11 | Zones were wrong or missing for 65 wards. | Zones come from the documented lookup, through `results/ward_table.csv` (for example, ward 45 Malleswaram is in West). | `test_profile_shows_official_score_oof_prediction_and_zone` |
| 15 | The simulator sounded causal. | Every what-if result carries an "association, not cause" note and a bootstrap range. Inputs are limited to the observed range, census shares keep their total, and linked inputs move together. | `test_whatif_page_states_association_not_cause`, `test_apply_whatif_*` |
| 22 | Scaled values were shown as real units. | Every value is shown in the unit of the feature dictionary. Log inputs are converted back (population in persons, density in persons per km², bus routes as a count, growth in % change). | `test_profile_indicators_are_in_raw_units` |
| 23 | Two conflicting headline results were shipped. | Accuracy figures are read from `results/metrics.json` only. | `test_about_numbers_come_from_metrics_json` |

The dashboard also avoids these problems of the earlier versions:

- **No league-table labels.** Wards are not given a verdict label from predictions.
- **Bands, and official ranks.** The ward's position is shown as a band of 20% of the wards (see
  [Rank bands](#rank-bands-and-the-simulate-rank-page)). Rankings use the official score: the tie-aware
  rank (ties share a rank) and the Databook's own rank are both shown. A rank of the model's prediction
  appears only with its band and the range of ranks that fits its 80% interval.
- **No in-sample predictions** are shown.
- **No caste or tribe variables** are used.
- **Non-causal wording** throughout (tested by `test_no_causal_or_league_table_wording`).

## What-if rules

- **Which inputs can change.** Only service and infrastructure measures that a municipality or
  utility can act on are offered (the `actionable` flag of the dictionary). Context variables
  (household composition, assets, housing, demographics) cannot be changed.
- **Observed range.** Sliders run over the range observed across the 198 wards.
- **Census questions keep their total.** The answers to one census question keep the ward's
  total. When you set one answer, the answers you did not set are re-scaled in proportion to the
  ward's own shares, inside their observed ranges. If that is impossible, the page says why and
  computes nothing. For example, if all answers are set and do not add up, or the other answers
  are all 0%.
- **Linked inputs follow:**
  - The latrine subtotal "within the premises" follows the latrine types.
  - Streetlights per 1,000 residents follow streetlights per road-km and road density, because
    they are the same streetlight count.
  - Collection vehicles per tonne of waste follow vehicles per 10,000 residents, because they are
    the same vehicle count.
- **Exact split.** The final model is linear, so the change splits exactly into per-input amounts.
  The table shows them, and flags inputs whose coefficient has the opposite sign to the expected
  direction (an artefact of correlated inputs) and linked context inputs whose association runs
  against the inputs set. When a linked input carries most of the change (for example streetlights
  per 1,000 residents when road density is raised), a warning says so.
- **No change means exactly 0.** A slider moved and put back within half a step of the ward's value
  counts as unchanged, and a tiny change is never shown as a signed zero.

## Rank bands and the Simulate rank page

- **A band is not a rank.** The dashboard reports where a ward sits as one of five bands of 20% of the 198
  wards, counted from the lowest score up: bottom fifth, lower fifth, middle fifth, upper fifth, top fifth.
  A tie is never split across a band edge, so a band holds about 40 wards (38 to 41 with these data).
- **Why not a rank.** The 2013 score is an exact average of the five fronts (see the Scoring rule page),
  but the order is not stable between the 2010 and 2013 rounds: the median ward moved 38 places, 68% moved
  more than 20 places, the rank correlation was 0.49, and 20 of the 40 wards in the bottom fifth of 2013
  were also in the bottom fifth of 2010. Five bands kept a ward in place 32% of the time and within one band
  75% of the time. A single rank would overclaim; a band is what the data support.
- **A model rank always comes with its band and range.** The out-of-fold prediction has a rank only next to
  its band, and with the range of ranks that fits its 80% interval. The simulator derives the same range
  from the bootstrap interval on the score.
- **Inside the model's error.** If the range of the change contains zero, or the band does not change, the
  page says the move is inside the model's error and is not reliable. It never promises an outcome.
- **Within the core the model cannot separate wards** (R² −0.11 around the core mean, Spearman 0.04), so a
  one-band difference between two core wards is not evidence that one is worse.
- **From the area of lack to the simulator.** The Diagnostics page names the material deficit and offers a
  button that opens Simulate rank with that domain's inputs already selected, so the flow reads: this is the
  area of lack, now show what a change in it does to the band.

## A new year for the same city (upload)

The **New year, same city** page takes one CSV for one year and opens the same pages on it. The 2013 score
is the plain average of the five front scores (see the Scoring rule page), so a year that arrives with five
front scores per ward needs no model: the total is computed by the official rule, not measured.

**Path 1, the five front scores.** One row per ward:

| Column | Needed | Accepted spellings and case |
|---|---|---|
| `ward_no` | yes | `ward_no`, `ward no`, `WARD NO`, `ward_number`, `ward`, `wardno`; 1-198 (the 2009-2022 layer) |
| `water` | yes | `water`, `water score` |
| `environment` | yes | `environment`, `environment score`, `env` |
| `sanitation` | yes | `sanitation`, `sanitation score`, `san` |
| `mobility` | yes | `mobility`, `mobility score`, `mob` |
| `amenities` | yes | `amenities`, `amenities score`, `amenity` |
| `ward_name` | no | `ward_name`, `ward name`, `name` |
| `year` | no | `year`, `survey_year` |

There is no `total` column on path 1: it is computed, rounded to two decimals, and banded with run 1's tie
rule (a tie is never split across a band edge). A value outside 0-10, a duplicate ward number, a ward number
not in the layer and a missing column are each named in a plain message; fewer than 50 wards is a warning
(path 1 still runs, and the page says the bands are weak with few wards).

Worked example (two wards, so the page warns that the bands are weak):

```csv
ward_no,ward_name,year,water,environment,sanitation,mobility,amenities
1,Kempegowda Ward,2019,6.10,5.00,4.20,7.30,5.80
2,Chowdeshwari Ward,2019,4.00,3.60,5.10,4.40,6.20
```

Ward 1 totals (6.10 + 5.00 + 4.20 + 7.30 + 5.80) / 5 = 5.68 and ward 2 totals
(4.00 + 3.60 + 5.10 + 4.40 + 6.20) / 5 = 4.66, both computed by the official rule, not measured.

**Path 2, the model inputs and a measured total.** The file needs `ward_no`, the 105 columns named in
`data/reference/feature_dictionary.csv`, and a measured `total` (`total`, `score` or `wqs`). The page
refuses fewer than 50 wards, retrains the shipped pipeline (`wardq.models.make_model('ridge')`) on your
file, reports the cross-validated R² and RMSE, and only then opens the pages, where every prediction is
labelled estimated by a model trained on the frozen file, with its interval.

**The upload is never stored.** Both uploads are read in memory (`pd.read_csv(io.BytesIO(...))`), kept in
`st.session_state` for that browser session only, and the crosswalk file is parsed from the uploaded JSON.
Nothing is written to disk, and a second session cannot see the first one's file. The buttons in the
sidebar switch between the uploaded year and the frozen 2013 file.

**The crosswalk to the 2022 delimitation.** The 2022 boundaries have 243 wards and the map layer here has
198, so the page asks for the 2022 boundary file (GeoJSON) and intersects the polygons: each new ward is
matched to the old ward it shares the most area with, the share of the area is shown, a new ward that
overlaps two or more old wards is flagged as split, and a new ward that overlaps none of them is marked
no match and is never guessed.

## Publishing (Streamlit Community Cloud)

- [ ] **Push the files.** `results/`, `models/` and `data/` are needed. `results/cache/` is not.
- [ ] **Repository:** `Prahalik-a/Urban_planning` (private).
- [ ] **Branch:** `main`.
- [ ] **Main file:** `dashboard/app.py`. The platform installs `dashboard/requirements.txt`, which
      sits next to it, and reads `.streamlit/config.toml` from the repository root. Usage statistics
      are off there.
- [ ] **Python:** pick **3.13** in Advanced settings; the default is 3.12 (see the note below).
- [ ] **Private app:** keep it private. The app follows the repository, so a private repository gives
      a private app. Only invited viewers can open it, and you get one private app per account.
- [ ] **Licence:** confirm the Janaagraha Databook terms in `data/LICENCES.md` before you make the app
      public.

**Choose Python 3.13.** Community Cloud defaults to Python 3.12. Pick 3.13 in Advanced settings when
you create the app. The saved model records Python 3.13 and the versions of numpy, pandas,
scikit-learn, scipy and joblib; with another minor version, `wardq.models.check_model_card` stops the
app and asks for a retrain. The Python version cannot be changed after deploy.

The map uses no tile server and needs no API key: the ward polygons are sent with the page. In a
test run, the browser made no requests outside the app's own server.

**Attribution must stay visible.** The Map and About pages show it: "Ward boundaries: DataMeet,
Municipal_Spatial_Data, BBMP_oldWards.geojson (CC BY-SA 2.5 India)". Check the open items in
`data/LICENCES.md` before publishing: the dashboard shows the Janaagraha Databook scores, whose
redistribution terms are still to be confirmed.

## Tests

```bash
OMP_NUM_THREADS=1 python -m pytest tests/test_dashboard.py tests/test_map.py
```

The tests run the app headless with `streamlit.testing.v1.AppTest`.

- **Pages:**
  - every page renders without an error for wards 1, 6 and 168;
  - the ward pages render for all 198 wards.
- **What-if:**
  - it shows exactly `0.000` by default;
  - one slider changes the prediction by exactly `coefficient / scale x change`;
  - census shares keep their total;
  - linked inputs follow.
- **Content rules:** the wording, ranking, raw-unit and no-caste rules all hold.
- **Map:** all 198 wards land on their own polygon.
- **Bands:** five bands cover all 198 wards once, no tie is split, a band changes only across an edge, and
  the noise flag appears when the range of the change contains zero or the band does not move.
- **Simulate rank:** the page shows both bands and says which comes from the official score; the Diagnostics
  button opens it with that domain's inputs selected.
- **Scoring rule:** the fit gives weights 0.2 (within the rounding of the published fronts) and R² above
  0.999; the page prints those numbers from the files.
