# Prediction tool: `tools/predict_from_inputs.py`

The tool predicts the **2013 Ward Quality Score (WQS)** of one or more wards from their inputs. It
uses the saved final model, which is the ridge regression benchmarked in `scripts/02_benchmark.py`
and refitted on all 198 wards by `scripts/05_train_final_model.py`. For every input row it writes:

- the predicted WQS;
- a CV+ prediction interval, 80% by default;
- flags that say when the inputs lie outside what the model has seen.

The tool replaces the earlier `predict_from_inputs.py`. That script mean-filled unknown columns,
applied a model trained on scaled data to raw values, and fell back silently to the training data
when the input path was wrong (issue 16). This tool never fills, clips, guesses or rescales a value.
If an input is missing or invalid, it stops and names every column and row that has to be fixed.

## Quick start

Run these from the repository root, with the pinned packages of `requirements.txt` installed:

```bash
# Try it on a template (each holds one example row: the inputs of ward 1, Kempegowda Ward)
python tools/predict_from_inputs.py --input templates/input_template_features.csv --output predictions.csv
python tools/predict_from_inputs.py --input templates/input_template_raw.csv --output predictions.csv

# Your own wards, at another interval level, also writing the engineered features
python tools/predict_from_inputs.py --input my_wards.csv --output out.csv --level 0.9 --features-out feats.csv

# Rows copied from data/raw/cleaned_dataset.csv: take the 2001 population from the ward map layer
python tools/predict_from_inputs.py --input data/raw/cleaned_dataset.csv --output out.csv --pop2001-from-ward-layer
```

| Option | Meaning |
|---|---|
| `--input` | Input CSV: comma-separated, UTF-8 (a byte-order mark from Excel is fine), one header row, one row per ward or scenario. |
| `--output` | Output CSV (see [Output](#output)). It must be a different file from the input. |
| `--level` | Nominal coverage of the interval, from 0.50 to 0.99. The default, 0.80, is the only level evaluated in cross-validation. |
| `--format` | `auto` (the default), `raw` or `features`. Auto-detection is described under [Input formats](#input-formats). |
| `--pop2001-from-ward-layer` | Raw format only. Takes `pop2001` from `data/raw/BBMP_oldWards.geojson` (property `POP_TOTAL`), using the ward number in a `ward_no` or `ward no` column, which must be 1-198. The tool says on screen that it did this. |
| `--features-out` | Also writes the engineered features computed from the input. This is useful for checking a raw-format input. |
| `--write-templates` | Rewrites both templates from the feature dictionary and the data. A test checks that the shipped templates are current. |

Exit codes: `0` success, `2` invalid input (the message says what to fix), and `3` model or
repository problem. That means the model file is missing, corrupted or replaced (its checksum is in
the model card), was saved with other package versions, or does not match the processed data, or a
file of the repository that the tool needs (the feature dictionary, the processed features) is
missing. The message says what to do; for the model it is `python scripts/05_train_final_model.py`.

## Input formats

The format is detected from the column names, and the tool prints which one it used. Column names
are matched ignoring upper and lower case and repeated spaces or line breaks. A file that contains
both raw columns and engineered feature columns is rejected; use `--format` to choose one.

### Raw format (`templates/input_template_raw.csv`)

This format uses the 103 raw inputs the model needs, named as in `data/raw/cleaned_dataset.csv`:

- 78 Census 2011 houselisting shares (`survey in house.csv_...`, % of households);
- the Census 2011 population, males, females, households and workers;
- the BBMP inventories: ward area (km²), road length (km), streetlights, parks and park area, lakes
  and lake area, playgrounds and their area, government schools, police stations, fire station,
  BMTC traffic and transit centre, bus stops and bus routes;
- solid waste: waste, street-sweeping and commercial waste (tonnes per day) and collection vehicles;
- `pop2001`: the Census 2001 population of the same ward area, which is needed for the
  2001-2011 growth feature.

The tool turns these into the 105 model features with the project's own rules
(`wardq.features.build_features`), so a raw row and its engineered row give identical predictions.
A test checks this on three wards from `data/raw`.

`data/raw/cleaned_dataset.csv` has no `pop2001` column. For the 198 BBMP wards, add
`--pop2001-from-ward-layer`; for any other area, add a `pop2001` column yourself.

Other columns are ignored and listed on screen. These include the target `score`, the Scheduled
Caste/Tribe counts, the BWSSB 2025 water columns, the hospital "area covered" column and the
mislabelled "unemployed" and "labour force" columns. `docs/DATA.md` gives the reason for each
exclusion. The tool never uses or evaluates an observed score.

### Engineered format (`templates/input_template_features.csv`)

This format uses the 105 features of `data/reference/feature_dictionary.csv`, in the units given
there. Examples are `water_tap_treated` in % of households, `road_density` in road-km per km² and
`log_pop_growth` as the log of the 2011/2001 population ratio. Column order does not matter.

### Identifier columns

The columns `id`, `ward_no`, `ward no`, `ward_name` and `name` are optional. They are copied to the
output unchanged, as text. Rows can also be told apart by the `row` column of the output.

## Validation

The tool stops with an error, and writes no output, if:

- a data row has a different number of fields than the header, for example a stray value at the
  end of a row from a spreadsheet export. (Otherwise every value of the row would be read one
  column to the left.)
- a required column is missing. The message lists every missing column.
- a value is empty or a missing-value marker (`NA`, `nan`, `null`, `-`, and so on). Missing values
  are never filled.
- a value is not a plain number, for example `12,5`, `12%` or `abc`, or is infinite.
- a share is outside 0-100, a count is negative, or the population, males, females, households,
  ward area, road length or waste quantity are not positive. Small positive values are used as
  given (they are flagged as extrapolation when outside the training range), never replaced.
- there are more workers than residents or more households than residents, males plus females
  differ from the population by more than 0.5%, or the lake area exceeds the ward area.
- the shares of one census question add up to more than 100% of households. A tolerance of 0.5
  points allows for rounding. An example is the ten drinking-water sources.
- the shares of a census question whose answers cover every household (main source and location of
  drinking water, latrine, bathing, drainage, housing condition, tenure, household size, cooking
  fuel, lighting, kitchen, structure) add up to less than 90%. This usually means shares typed as fractions (0.45 instead of 45) or an answer left
  out.
- an engineered feature is outside its valid range (`wardq.features.validate_features`).
- in the engineered format, derived features contradict the features they are derived from:
  `log_density` must equal `log_pop - log_area`; `lights_per_1k` must equal `lights_per_km` x
  `road_density` x ward area / (population / 1000); `vehicles_per_tonne` must equal
  `vehicles_per_10k` / (10 x `waste_kg_cap`); `lat_within_premises` must equal the sum of the latrine
  types within the premises (within 0.5 points). Every training ward satisfies these. When you change
  one of these inputs, change the linked ones too, or use the raw format.

Row numbers in messages count data rows from 1; the header is not counted.

## Output

Each output row has the identifier columns of the input, followed by:

| Column | Meaning |
|---|---|
| `row` | Data row number in the input (from 1). |
| `input_format` | `raw` or `features`. |
| `pred_wqs` | Predicted WQS 2013 (0-10 scale, higher is better) from the final model. |
| `pi_lo`, `pi_hi` | CV+ prediction interval at `pi_level`. |
| `pi_level` | Nominal coverage of the interval (default 0.8). |
| `extrapolation` | `True` if at least one feature lies outside the range observed in the 198 training wards. |
| `n_features_outside_range` | How many features lie outside the training range. |
| `features_outside_range` | Those features, each as `feature=value (training min to max)`. |
| `share_groups_outside_range` | Census questions whose shares add up to a total outside the totals seen in training (±0.5 points). An example is a household-size total of 96%, which usually means a category was left out or mistyped. |
| `training_ward_match` | The ward number, if the row is identical to a training ward (every feature within a relative 1e-6). |
| `flag` | `ok`, or a short summary of the flags above; it also says when the prediction or its interval falls outside the 0-10 WQS scale. |

`pred_wqs`, `pi_lo` and `pi_hi` are rounded to 4 decimals in the CSV; the WQS itself is published
with 2. The Python API returns unrounded values. Re-running the tool on the same input gives a
byte-identical file. Several rows may share a ward number (scenarios of one ward); each is predicted
separately, and the tool says on screen which identifiers repeat.

**Rows identical to a training ward.** The model was fitted on that ward, so its prediction is an
in-sample fit and says nothing about accuracy. The honest prediction for each of the 198 wards is
the out-of-fold one, made by models that never saw the ward. It is in `results/ward_table.csv`
(`pred_oof`, `pi80_lo`, `pi80_hi`).

## What the interval means

The interval is a **CV+ prediction interval** (Barber, Candès, Ramdas and Tibshirani, 2021, *Annals
of Statistics* 49(1)). It is built from the out-of-fold errors of five fold models fitted on the
198 wards, and is stored with the final model.

- In nested cross-validation the 80% intervals covered **80.5%** of wards, with a mean width of
  **1.52** WQS points (`results/metrics.json`, `intervals`). The CV+ guarantee itself is weaker: for a
  new ward that is exchangeable with the training wards, coverage is at least about 60% (1 - 2 x 0.2)
  in finite samples; close to 80% is what is typically seen, as here.
- The coverage is **marginal**, meaning it holds on average over wards, not for any single ward.
  Because the intervals have nearly constant width, coverage differs a lot between kinds of ward: in
  cross-validation the intervals covered **61%** of the 40 lowest-scoring wards and **54%** of the 40
  highest-scoring wards, against **100%** of the middle quintile. For wards with very low or very
  high scores, the interval misses about four times in ten.
- The interval is wide because the model explains only about a third of the variation in the WQS.
  The cross-validated R² is **0.34** (95% CI 0.22-0.43) and the RMSE is **0.58** WQS points
  (`results/metrics.json`, `random_cv`). A difference of a few tenths between two predictions is
  usually smaller than the uncertainty.
- Only the 80% level has been evaluated. Other levels use the same construction, but their coverage
  has not been checked.
- For rows flagged as `extrapolation`, the coverage argument does not hold, and both the prediction
  and the interval may be far off.

## Limitations

- **Wards and boundaries.** The model was trained on the 198 BBMP wards of the 2009-2022
  delimitation. It is not valid for the 243-ward 2022 delimitation, for later boundaries, or for
  other cities without re-estimating it on wards with a known WQS. A new boundary changes the
  populations, areas and shares that the features are built from.
- **Periods.** The inputs describe Census 2011 (the houselisting ran from April to September 2010),
  the Census 2001 population, and BBMP inventories compiled after 2013 (the solid-waste data are
  dated 2019). The target is the 2013 WQS,
  from a survey run in 2012-13. Inputs from other years are outside what the model has seen, even
  when their values lie in range.
- **Association, not cause.** The model learns associations across 198 wards. Changing an input
  (for example adding streetlights) and re-running the tool shows how the prediction moves, not
  what would happen to a ward's service quality. Many census shares are strongly correlated, so
  the effect of changing one of them alone is not identified, and it can even have a counter-
  intuitive sign. A change that pushes a feature outside the training range is flagged.
- **Accuracy.** With an R² of about 0.34, predictions are a screening aid, for example to choose
  wards for a field audit. They must not be used to rank, fund or judge individual wards without
  one.
- **Excluded inputs.** By design, the model does not use the Scheduled Caste/Tribe shares (ethics),
  the BWSSB 2025 water data, the hospital "area covered" column, or the mislabelled "unemployed"
  and "labour force" columns.
- **Model file and package versions.** `models/final_model.joblib` loads only with the package
  versions recorded in `models/model_card.json` (pinned in `requirements.txt`). After an upgrade,
  re-create the model with `python scripts/05_train_final_model.py`.

## Python API

```python
import importlib.util
spec = importlib.util.spec_from_file_location("predict_from_inputs", "tools/predict_from_inputs.py")
tool = importlib.util.module_from_spec(spec); spec.loader.exec_module(tool)

out, prep = tool.predict_file("my_wards.csv")              # unrounded output table, prepared input
prep.fmt, prep.X                                           # detected format, 105-feature matrix
tool.predict_features(prep.X, final, level=0.8)            # final = wardq.models.load_final_model()
```

Invalid input raises `tool.InputError`, a subclass of `ValueError`. An unusable model file raises
`wardq.models.FinalModelError`.

Tests: `pytest tests/test_predict_tool.py`.
