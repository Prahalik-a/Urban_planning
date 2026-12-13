# Leakage in the earlier draft: what went wrong, how big it was, and why the project does not augment

This page explains the owner's issues 1, 6 and 7 in plain language. Every number on it comes from
`results/leakage_demo.json`, which `scripts/03_leakage_demo.py` writes. The figure is
`results/figures/leakage_demo.png`.

**In short.** The earlier draft reported a test R² of 0.827. It was not a real result. The draft
created extra "synthetic" wards before it set the test wards aside, so close copies of the test wards,
with their scores, were in the training data. The model was partly being tested on wards it had
already seen. When the copies are made only from training wards, or no copies are made at all, the
same extra-trees model has a median test R² of 0.30 or 0.29 on the same kind of test. Honest
repeated cross-validation gives 0.30 for the draft's extra trees and 0.34 for the project's ridge.
On top of that, the draft's single test split was a lucky one (95th percentile of 100 random
splits). Picking the best model on that one split adds about another +0.07 of optimism.

---

## 1. What the earlier draft did

`dashboard/sir_pipeline.py` (STEP 2 and STEP 3) did the following:

1. It took all 198 wards, with their scores, after robust scaling.
2. It made 210 synthetic rows from them:
   - **Jitter (70 rows):** a copy of a randomly chosen ward, with every value changed by at most ±3%. The copy keeps the ward's score unchanged.
   - **Gaussian noise (70 rows):** a copy of a ward with a little random noise added. The score moves by about 0.008 points.
   - **Mixup (70 rows):** a blend of two wards and of their scores.
3. Only then did it pick 33 real wards as the "held-out test set" (random seed 42).
4. It put the other 165 real wards and **all 210 synthetic rows** into a "working set". It split that set 80/20 into training and validation rows and fitted the models on the training rows.
5. It reported the test R² on the 33 wards. The text called them "never seen during training".

`wardq.augmentation.earlier_draft_augment` re-implements step 2. It produces the same numbers as the
draft's code, bit for bit (`tests/test_augmentation.py`).

## 2. Why that is leakage

Step 2 ran on all 198 wards, so it also copied the 33 future test wards. A jitter copy of a test ward
differs from it by at most 3% in every value, and it carries the ward's exact score. When the model
is later asked to predict that test ward, the answer is already in its training data.

An analogy: a teacher writes the exam questions, hands out "practice questions" that are the exam
questions with a few words changed, and then marks the exam. High marks show that students remember
the practice sheet, not that they understand the subject.

Trees (extra trees, random forest, gradient boosting) are very good at remembering near-identical
rows. They therefore gain the most from this leak, so the leak also changed **which model looked
best**.

## 3. How big the effect is

The draft's protocol was repeated on the project's data (198 wards, 105 documented features, official
target). There were 100 random 33-ward hold-outs, under three conditions:

- **Earlier design:** synthetic rows made from all wards, before the split; the real working wards
  and the synthetic rows are then split 80/20 together into training and validation rows, as the
  draft did.
- **Training wards only:** the 165 real working wards are split 80/20 into training and validation
  wards exactly as for "no augmentation"; synthetic rows are then made from the 132 training wards
  only and added to the training rows. Both conditions therefore fit on the same real wards.
- **No augmentation:** the same 80/20 split of the real working wards, without synthetic rows.

Two models were used: the draft's extra trees (200 trees, maximum depth 10) and the project's ridge.

| Test R² on the 33 held-out wards (100 hold-outs) | Earlier design | Training wards only | No augmentation |
|---|---|---|---|
| Extra trees (draft): median (IQR) | **0.69** (0.62 to 0.74) | 0.30 (0.18 to 0.41) | 0.29 (0.16 to 0.41) |
| Extra trees: the draft's own split (seed 42) | **0.822** | 0.405 | 0.375 |
| Ridge (project): median (IQR) | 0.39 (0.29 to 0.46) | -0.56 (-1.20 to -0.25) | 0.33 (0.26 to 0.40) |

- For extra trees, the earlier design is better than no augmentation in **every one** of the 100 hold-outs. The median gain is +0.38 R², and every bit of it is leakage.
- Synthetic rows made from the training wards only, compared with no augmentation on the same real training wards, change the extra trees' test R² by a median of +0.009 (higher in 57% of the hold-outs, Wilcoxon p = 0.0095): a small, consistent gain, far below the leak.
- Repeated 10 × 5 cross-validation uses the same folds as the benchmark (`scripts/02_benchmark.py`), and the test wards are always real wards. It shows the same picture:

| Pooled out-of-fold R² (10 × 5 CV) | No augmentation | Training wards only | Earlier design |
|---|---|---|---|
| Extra trees (draft) | 0.303 | 0.313 (+0.010; Holm p = 1) | **0.697** (+0.394; Holm p < 0.001) |
| Ridge (project) | **0.341** (identical to the benchmark) | -0.464 (see section 7) | 0.325 (-0.016; Holm p = 1) |
| Ridge, tuning grouped by parent wards | | 0.330 (-0.011; Holm p = 1) | |

The ridge row behaves differently from the trees, for two reasons:

- The project's ridge chooses its own amount of regularisation by leave-one-out on the rows it is given.
- Near-copies make "almost no regularisation" look best (median alpha 82 in the cross-validation and 108 in the hold-outs with synthetic rows from all wards, 557 without), so the copies hurt ridge's tuning as much as they help its memory.

The leak is still there for ridge: on test wards that have a near-copy, its median error is 0.30 WQS
points, against 0.35 for the same wards without augmentation. It just does not show up as clearly in
the overall R².

## 4. The mechanism: near-copies of the test wards

Distances are measured in the space the draft augmented in (robust-scaled features). They are given
in units of the typical distance between a ward and its nearest neighbouring ward. The two closest
distinct real wards are 0.44 units apart. A synthetic training row closer than that to a test ward is
called a **near-copy**: it is closer to that ward than any two real wards are to each other.

**Under the earlier design, in a typical 33-ward hold-out:**

- 21 of the 33 test wards have a near-copy in the training rows.
- For 22 test wards, the nearest training row is a synthetic copy of that ward itself.
- The nearest training row is a median of 0.09 units away, against 1.01 units for the nearest real ward.

**Seed 42:** 25 test wards have a near-copy, and 35 synthetic training rows were made mainly from test wards.

**Training wards only, and no augmentation:** no test ward is ever the parent of a training row.

Extra trees' median error on test wards **with** a near-copy is 0.11 WQS points. On the **same wards
without augmentation** it is 0.39, and on wards without a near-copy it is 0.41. The model is accurate
exactly where it has seen a copy. Across the 100 hold-outs, the more near-copies a split has, the
higher its test R² (Spearman ρ = 0.36, p = 0.0003).

## 5. The validation split and the stacking folds leaked too (issue 6)

The draft split the working set (real and synthetic rows) 80/20 into training and validation rows.
It used the validation rows to check stability and to train its stacking meta-model.

- In a typical hold-out, **about 60 of the 75 validation rows** share a parent ward with some training row. Seed 42: 62 of 75.
- Extra trees scores R² 0.80 on those related rows and 0.28 on the 12 unrelated real wards.
- Augmentation from the working wards also leaks here if the synthetic rows are made before the validation split, or are split together with the real rows: copies then end up on both sides. With synthetic rows made from the training wards after the split (the "training wards only" condition above), no validation row is related to a training row.

The draft's stacking used plain 5-fold cross-validation over real and synthetic rows. That has the same
flaw. It is the "earlier design" row in the cross-validation table above: copies of the test fold sit
in the training folds.

**Fix in the project.** There is no augmentation, so every split, inner tuning fold and stacking fold
contains only real wards (`wardq.models`, `tests/test_no_leakage.py`).

## 6. A lucky split, and choosing the best model on it (issue 7)

**The split.** With 33 test wards, the test R² of one split varies a lot from split to split: for
extra trees without augmentation, from -0.49 to 0.61 over the 100 hold-outs.

- The draft's seed 42 gave 0.822 under its own design. That is the **95th percentile** of the 100 hold-outs.
- Only 4% of hold-outs reach the reported 0.827.

The project therefore reports repeated 10 × 5 cross-validation (mean, SD and a 95% confidence
interval) instead of one split.

**Choosing the winner on the test split.** The draft compared about 11 models on the same 33 wards and
reported the best one. To measure what that does, each of the 50 folds of the benchmark (about 40
test wards) was treated as a single "reporting split". The project's 12 models were then compared on it.

- The best model's R² on that split has median 0.39.
- On average it is **+0.072 above the same model's honest repeated-CV value**, and higher in 82% of the splits.
- The "winner" changes from split to split: PLS 13 times, extra trees 8, population-growth OLS 7, the stack 8, random forest 5, and ridge only once. Yet the benchmark finds no model detectably better than ridge.

**Fix in the project.** The final model (ridge) was chosen before the benchmark, on the paper's earlier benchmark of the same wards, and is not re-chosen on these results. Models are compared
with corrected paired tests on identical folds (`results/benchmark_tests.csv`). The headline number is
the repeated-CV estimate in `results/metrics.json`.

## 7. Why the project does not augment

- **It does not help when done correctly.**
  - Extra trees: training-ward-only augmentation gives +0.010 R² in cross-validation (not significant). Over the 100 hold-outs, against no augmentation on the same real training wards, it gives a median +0.009 (Wilcoxon p = 0.0095): consistent, but small. (An earlier version of this demonstration, like the paper's E3, made these rows from all 165 working wards before the validation split. That let copies of the validation wards into training while the comparison without augmentation discarded those wards, and it inflated the gain.)
  - Ridge, with tuning that keeps every synthetic row with all its parent wards: -0.011 (not significant).
- **It is easy to get wrong, even when the split comes first.** With its normal leave-one-out tuning, ridge falls to R² -0.46 when augmented from the training wards only. The tuning sees each synthetic row next to its own parent and concludes that almost no regularisation is needed (median alpha 5 instead of 557).
- **Synthetic wards are not wards.** Mixup blends two wards into a place that does not exist. Noise can push percentages below 0 or above 100.
- **It would make the explanations wrong.** The ward diagnostics explain each ward with models that never saw it. Copies would break that guarantee.

## 8. If augmentation is ever needed: the safe recipe

1. **Split first.** Fix the outer test folds before anything is generated.
2. **Augment inside each training fold only**, from that fold's real wards. Use `wardq.augmentation.in_fold_augment` or `InFoldAugmentedRegressor`. Fit the scaler that sets the noise level on those wards only.
3. **Record the parent ward(s) of every synthetic row** (`Augmentation.info`).
4. **Group every inner split by parent ward.** This covers tuning, early stopping, validation and stacking folds, for example with `GroupKFold` and `groups = parent_groups(...)` (`group_tuning=True`). Every parent of a blended (mixup) row must be in the same group as the row, so wards blended together form one group; `parent_groups` does this. Leave-one-out tuning such as `RidgeCV` cannot be grouped, so do not use it on augmented rows.
5. **Evaluate on real wards only**, never on synthetic rows.
6. **Compare with no augmentation on identical folds**, with a paired, corrected test. Report the result whichever way it goes.

## 9. Comparison with the paper's leakage audit (E3)

The paper's leakage audit (E3; `results/e3_leakage.json` in the paper's own code deposit, which is
not part of this repository) and this script share:

- the hold-out seeds and protocol;
- the augmentation code;
- the extra-trees settings.

They differ in four ways:

- **Features.** E3 used the draft's own matrix: 124 columns chosen because they correlated with the score on all 198 wards. This project uses 105 documented, target-free features.
- **Target.** E3 used the draft's score column, where ward 1 is 3.36. This project uses the official 3.63.
- **Ridge.** E3 used the draft's untuned `Ridge(alpha=10)`. This project uses its own tuned ridge.
- **Training-wards-only hold-outs.** E3 made these synthetic rows from all 165 working wards before the validation split; here they are made from the training wards after it (section 3).

| Extra trees | This project | Paper (E3) |
|---|---|---|
| Hold-out median: earlier design / training wards only / none | 0.687 / 0.302 / 0.293 | 0.691 / 0.331 / 0.305 |
| Seed 42 under the earlier design (percentile of 100) | 0.822 (95th) | 0.823 (97th) |
| 10 × 5 CV: earlier design / training wards only / none | 0.697 / 0.313 / 0.303 | 0.713 / 0.319 / 0.309 |
| Optimism of best-of-k on one split (mean) | +0.072 (12 models, 50 CV folds) | +0.066 (11 models, 200 random splits) |
| Test wards per hold-out within 0.05 of a synthetic row (E3's definition) | median 10 | median 10 |

**Extra trees.** Under the earlier design and without augmentation, and in every cross-validation
condition, the two analyses agree to within 0.02 R². The small gaps come from the different
features and the corrected ward-1 score. The training-wards-only hold-outs differ more (0.302
against 0.331) because the protocols differ: E3's version let copies of the validation wards into
training. As a check, `earlier_draft_augment` and this
protocol were run once on the draft's own matrix and score column. They give E3's seed-42 values
exactly: 0.823387 with augmentation before the split and 0.369281 without. That run was done outside
this repository, because the draft's matrix is not part of the release.

**Ridge.** The ridge numbers are not comparable one to one. The draft's untuned ridge overfits its 124
columns, and E3's median without augmentation is below 0. The project's tuned ridge does not overfit,
but augmentation misleads its tuning (section 3).

**Near-copies.** This page counts "near-copies" with a looser (wider), data-driven threshold: closer
than the two closest real wards, 0.44 times the median distance between neighbouring wards against
E3's 0.05. That is why it reports more near-copies per split (21) than E3's threshold does (10).
With E3's threshold the counts agree.

## 10. Reproduce

Run these after `scripts/01_build_dataset.py` and `scripts/02_benchmark.py`. The run takes about
3 minutes on 3 cores.

```
python scripts/03_leakage_demo.py
pytest tests/test_augmentation.py
```

Outputs:

- `results/leakage_demo.json`: all numbers, with `key_findings` in words and `comparison_with_paper`.
- `results/leakage_demo_holdouts.csv`: one row per hold-out seed × condition × model.
- `results/leakage_demo_cv_folds.csv`: one row per CV fold × condition × model.
- `results/figures/leakage_demo.png`.

The script checks that its ridge run without augmentation reproduces the benchmark's out-of-fold
predictions exactly. It stops with an error if they differ.
