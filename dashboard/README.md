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
| **New year, same city** | Three paths, all using the saved 2013 model and its 80% interval with nothing fitted on the upload. Path 1: a CSV of the 105 feature columns (template download), scored by the 2013 model, with a preview and a download of the input plus `predicted_score`, `pi_lo`, `pi_hi`. Path 2: a CSV of the features plus a score column (`score`, `total`, `wqs` or `predicted_score`), 50 or more wards, which opens the full app on that year. Path 3: a boundary GeoJSON matched to the 198 old wards by area, area-weighted features scored as path 1, composite and no-match flags. A year loaded from any path joins the sidebar Year switcher and stays in the session only. | A model fitted on the upload, a guessed match for a ward that overlaps no old ward, or a stored upload |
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
- **A crosswalk is approximate.** A later boundary file is matched to these wards by shared area;
  a new ward that overlaps two or more old wards is flagged as a composite match, one that overlaps
  none is listed as no match and left out (never guessed), and a ward whose overlaps do not sum to
  about 100% is flagged. Area-weighted features are approximate, never a result on the new wards.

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

## A new year for the same city (three paths)

The **New year, same city** page has three paths. Every path uses the saved final 2013 ridge model
(`models/final_model.joblib`, penalty alpha 731.824222, the scaler learned on the 198 training wards, the
saved 80% CV+ interval model). Nothing is fitted on an uploaded file, and the saved 2013 data, model and
files are never changed.

**Path 1: score a year's wards (features in, score out).** A CSV with one or more wards and the 105 feature
columns named as in `templates/input_template_features.csv` (download it on the page). Optional columns:
`ward_no`, `ward name`/`ward_name`, `year`. No score column is needed and there is no minimum number of
wards. Column names are matched ignoring case and extra spaces. A missing column, an empty or non-numeric
value, a share outside 0-100, a group sum that does not match and a linked-column contradiction
(`log_density`, `lights_per_1k`, `vehicles_per_tonne`, `lat_within_premises`) are refused with a message
that names the column and row. Rows outside the 2013 training range are allowed and flagged as outside
range. The page runs the 2013 model, shows a preview (ward id, predicted score, 80% interval, outside-range
flag) and offers a download of the input CSV unchanged plus `predicted_score`, `pi_lo`, `pi_hi`. Every
number is labelled as predicted by the 2013 model, with its interval. If the file has 50 or more wards it
can be loaded as an uploaded year; with fewer, the page says path 2 needs 50 or more wards.

**Path 2: run the app on a year (score column in, full interface).** A CSV with the 105 feature columns,
a score column named `score`, `total`, `wqs` or `predicted_score` (matched ignoring case and spaces), and
optionally `ward_no`, `ward name`/`ward_name`, `year`. No score column is refused with a message to run
path 1 first; fewer than 50 wards is refused because path 2 needs 50 or more. The uploaded score is that
year's score: the saved 2013 weights are used unchanged for contributions, what-if, simulate rank and
diagnostics. Bands are recomputed from that year's score with the same five names and rule as 2013, and
ranks are tie-aware min ranks. What-if uses that year's own features and its best observed levels (moving
nothing gives 0.000). Every page is labelled with the year and the source: predicted by the 2013 model
when the column is `predicted_score`, otherwise from the uploaded file.

**Path 3: changed wards (crosswalk).** A GeoJSON of a later ward boundary. The page refuses a file that is
not readable GeoJSON or has no ward identifier property, naming the issue. Each new ward is intersected
with the 198 old wards by polygon area: area-weighted fractions give a share for every old ward it
overlaps. A new ward overlapping two or more old wards is flagged as a composite match; a new ward
overlapping none is listed as no match and left out (never guessed); a ward whose overlaps do not sum to
about 1 is flagged. The page builds area-weighted features from the matched old wards, runs the same path 1
scoring on the new wards, offers the path 1 download, and lets the user load the result as an uploaded
year, with maps drawn from the uploaded boundary joined on the ward identifier. These numbers are labelled
as approximate: area-weighted from old wards. The 2022 boundary layer is not in the repository; the user
supplies it.

**The upload is never stored.** Uploads are read in memory, kept in `st.session_state` for that browser
session only, and parsed from the uploaded bytes. Nothing is written to disk, and a second session cannot
see the first one's file. The sidebar **Year** switcher lists `2013 official` and every uploaded year of
the session (named by its `year` value if present, else `uploaded year 1`, and so on). Switching back to
`2013 official` restores the shipped view; a reload returns to it.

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
app until the model is rebuilt with the matching Python version. The Python version cannot be changed
after deploy.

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
