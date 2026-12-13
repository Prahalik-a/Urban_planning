"""
Reproducibility and documentation checks (owner's issues 17, 23, 24 and 25 of ISSUES_FIXED.md).

* No absolute paths (home folders, temporary folders, Windows drive paths, this checkout's own
  location) in any text file of the repository or in the saved model.
* Requirements pinned with ``==`` to the installed versions; requirements-lock.txt pins every
  package (direct and transitive) of that environment; the model card records the same versions and
  the current SHA-256 of the data (the saved model loads only under these versions).
* Every result JSON records a fingerprint (SHA-256) of the code and data it was produced from; a
  result that is stale relative to the current files fails (re-run bash run_all.sh).
* README.md and docs/MODEL_CARD.md quote the result files. Their generated blocks must equal what
  this module renders from results/metrics.json and models/model_card.json, every other number they
  state must be traced to a result file by a "claim" below, and no decimal number may appear in
  them without such a source.
* Every Python file has a module docstring; scripts locate the repository from their own file;
  run_all.sh runs every numbered script in order, regenerates the templates and the generated
  documentation, and then runs the tests.
* No document refers to a licence file that does not exist.
* ISSUES_FIXED.md covers every issue of the owner's list (1-8, 10-25), and every test, file and
  ``wardq`` function it cites exists. Relative links in the documentation resolve.
* No sequence modelling (issue 17): wards have no time order.

After the results change, rewrite the generated blocks with

    python tests/test_reproducibility.py --refresh

and then update any hand-written sentence that a failing claim names. After a change of the
environment, rewrite requirements-lock.txt with

    python tests/test_reproducibility.py --write-lock
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import json
import platform
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

from conftest import on_reference_platform, reference_environment

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

README = ROOT / "README.md"
MODEL_CARD_MD = ROOT / "docs" / "MODEL_CARD.md"
ISSUES_FIXED = ROOT / "ISSUES_FIXED.md"
HANDOFF = ROOT / "HANDOFF.md"
RUN_ALL = ROOT / "run_all.sh"
REQUIREMENTS = (ROOT / "requirements.txt", ROOT / "dashboard" / "requirements.txt")
LOCK = ROOT / "requirements-lock.txt"
METRICS = ROOT / "results" / "metrics.json"
CARD_JSON = ROOT / "models" / "model_card.json"
FINAL_MODEL = ROOT / "models" / "final_model.joblib"

REFRESH_CMD = "python tests/test_reproducibility.py --refresh"
LOCK_CMD = "python tests/test_reproducibility.py --write-lock"
OWNER_ISSUES = set(range(1, 9)) | set(range(10, 26))          # the owner's list has no issue 9
LICENCE_LINE = "Licence: to be chosen by the authors (code) — data licences in docs/DATA.md"

# --------------------------------------------------------------------------------------------------
# Files scanned for absolute paths
# --------------------------------------------------------------------------------------------------
TEXT_SUFFIXES = {".py", ".sh", ".md", ".toml", ".txt", ".json", ".csv", ".cfg", ".ini", ".yml", ".yaml"}
SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", "cache", ".venv", "venv", "env",
             ".ipynb_checkpoints", "node_modules"}
# The patterns are assembled from pieces so that this file does not match them itself.
ABSOLUTE_PATH_PATTERNS = (
    re.compile(r"(?<![\w.])/(?:Users|home|private|Volumes)/[\w.-]"),     # macOS / Linux home, temp
    re.compile("(?<![\\w.])/var" + "/folders/"),                         # macOS per-user temp
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:(?:\\{1,2}|/)[A-Za-z]"),       # Windows drive paths
)

# --------------------------------------------------------------------------------------------------
# Generated blocks
# --------------------------------------------------------------------------------------------------
BLOCKS = {
    README: {"headline": "results/metrics.json"},
    MODEL_CARD_MD: {"model-card": "models/model_card.json", "performance": "results/metrics.json"},
}


def _begin(name: str, source: str) -> str:
    return f"<!-- BEGIN GENERATED {name}: written by {REFRESH_CMD} from {source}; do not edit by hand -->"


def _end(name: str) -> str:
    return f"<!-- END GENERATED {name} -->"


def get_block(text: str, name: str) -> str | None:
    """Content between the markers of block ``name`` (None if the markers are missing)."""
    m = re.search(rf"<!-- BEGIN GENERATED {re.escape(name)}:[^\n]*-->\n(.*?)\n?{re.escape(_end(name))}", text, re.S)
    return m.group(1) if m else None


def replace_block(text: str, name: str, source: str, content: str) -> str:
    """``text`` with block ``name`` replaced by ``content`` (markers rewritten)."""
    pattern = re.compile(rf"<!-- BEGIN GENERATED {re.escape(name)}:[^\n]*-->\n.*?\n?{re.escape(_end(name))}", re.S)
    if not pattern.search(text):
        raise ValueError(f"markers of the generated block '{name}' not found")
    return pattern.sub(lambda _: f"{_begin(name, source)}\n{content}\n{_end(name)}", text, count=1)


# --------------------------------------------------------------------------------------------------
# Formatting (shared by the renderers and the claims)
# --------------------------------------------------------------------------------------------------
def num(x: float, d: int = 2) -> str:
    """Number with ``d`` decimals and a typographic minus sign."""
    s = f"{x:.{d}f}"
    if s.startswith("-"):
        s = "−" + s[1:]
    return "0." + "0" * d if s == "−0." + "0" * d else s


def ci(pair, d: int = 2) -> str:
    """Interval 'lo–hi' (an en dash), or 'lo to hi' when a bound is negative."""
    sep = " to " if min(pair) < 0 else "–"
    return f"{num(pair[0], d)}{sep}{num(pair[1], d)}"


def plural(noun: str) -> str:
    """'zone' -> 'zones', 'assembly constituency' -> 'assembly constituencies'."""
    return noun[:-1] + "ies" if noun.endswith("y") else noun + "s"


def model_label(name: str) -> str:
    from wardq.models import MODEL_LABELS
    return MODEL_LABELS.get(name, name)


def load_json(path: Path) -> dict:
    if not path.exists():
        pytest.fail(f"{path.relative_to(ROOT)} not found: run bash run_all.sh first")
    return json.loads(path.read_text(encoding="utf-8"))


def _learners(m: dict) -> dict[str, float]:
    from wardq.models import BASELINES
    return {k: v["r2_mean"] for k, v in m["models_random_cv_r2"].items()
            if k not in BASELINES and k != m["final_model"]}


def _differ(m: dict) -> list[str]:
    return sorted(k for k, v in m["tests_vs_final_model"].items() if v["p_holm"] < 0.05)


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:]


def _and_list(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def render_headline(m: dict) -> str:
    """README block: the headline numbers of results/metrics.json."""
    rc, lz, bl, iv = m["random_cv"], m["lozo"], m["baselines"], m["intervals"]
    learners = _learners(m)
    lo_k, hi_k = min(learners, key=learners.get), max(learners, key=learners.get)
    differ = [_lower_first(model_label(k)) for k in _differ(m)]
    final = _lower_first(m["final_model_label"])
    differ_text = (f"only the {_and_list(differ)} differ{'s' if len(differ) == 1 else ''} from {final}"
                   if differ else f"no model differs from {final}")
    rcc, lzc = rc["r2_ci95_cluster"], lz["r2_ci95_cluster"]
    rows = [
        ("Final model", f"{m['final_model_label']}, {m['final_model_declared']}"),
        ("Data", f"{m['n_wards']} wards, {m['n_features']} features; target: {m['target']}"),
        ("Validation", m["cv"]),
        ("R², random cross-validation", f"**{num(rc['r2_mean'], 3)}** (SD over repeats {num(rc['r2_sd'], 3)}; "
                                        f"95% ward-bootstrap CI {ci(rc['r2_ci95'], 3)}; resampling whole "
                                        f"{plural(rcc['unit'])} ({rcc['n_clusters']}) instead: {ci(rcc['ci95'], 3)})"),
        ("R², leave-one-zone-out", f"{num(lz['r2_mean'], 3)} (95% CI resampling the {lzc['n_clusters']} "
                                   f"{plural(lzc['unit'])}: {ci(lzc['ci95'], 3)}; ward bootstrap {ci(lz['r2_ci95'], 3)})"),
        ("RMSE / MAE", f"{num(rc['rmse'], 3)} / {num(rc['mae'], 3)} WQS points"),
        ("Spearman rank correlation", num(rc["spearman"], 3)),
        ("Bottom-20% precision", f"{num(rc['bottom20_precision'], 2)} (share of the 20% lowest-scoring wards "
                                 "that are also among the 20% with the lowest predictions)"),
        ("Baselines, R²", f"city mean {num(bl['null'], 3)}; population growth only {num(bl['growth_ols'], 3)}; "
                          f"core or outer zone only {num(bl['core_outer'], 3)}"),
        ("Other learners, R²", f"{num(learners[lo_k], 3)} ({model_label(lo_k).lower()}) to "
                               f"{num(learners[hi_k], 3)} ({model_label(hi_k).lower()}); after Holm adjustment "
                               f"{differ_text}"),
        (f"{iv['level']:.0%} prediction intervals", f"coverage {num(iv['coverage'], 3)}, mean width "
                                                    f"{num(iv['mean_width'], 2)} WQS points ({iv['method']}); "
                                                    "coverage is uneven between kinds of ward (see Limitations)"),
    ]
    lines = ["| Measure | Value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    lines += ["", "Source: `results/metrics.json`, written by `scripts/02_benchmark.py`. "
                  "Every number is a pooled out-of-fold estimate: each ward is predicted by models that "
                  "never saw it. The bootstrap CIs hold these predictions fixed, so they understate the "
                  "uncertainty somewhat; the ward bootstrap also treats wards as independent."]
    return "\n".join(lines)


def render_model_card(card: dict, m: dict) -> str:
    """docs/MODEL_CARD.md block: model details, intended use and limitations from the model card."""
    v = card["versions"]
    sha = "; ".join(f"`{k}` {h[:12]}" for k, h in card["data_sha256"].items())
    rows = [
        ("Model", f"{card['label']} (`wardq.models.make_model('{card['model']}')`), "
                  f"{m['final_model_declared']}"),
        ("Specification", card["specification"]),
        ("Regularisation", f"alpha = {num(card['alpha'], 1)}, chosen by efficient leave-one-out "
                           f"cross-validation on the {card['n_wards']} training wards"),
        ("Inputs", f"{card['n_features']} features, in raw units; labels, units, sources and directions in "
                   "`data/reference/feature_dictionary.csv`"),
        ("Target", card["target"]),
        ("Training data", f"all {card['n_wards']} BBMP wards (2009-2022 delimitation); no augmentation"),
        ("Prediction intervals", card["uncertainty"]["prediction_intervals"]),
        ("What-if range", card["uncertainty"]["what_if_range"]),
        ("Seed", str(card["seed"])),
        ("Software", ", ".join(f"{k} {val}" for k, val in v.items())),
        ("Data checksums (SHA-256, first 12 hex digits)", sha),
        ("Model file checksum (SHA-256, first 12 hex digits)", f"`{card['artefact']}` {card['model_sha256'][:12]}"),
        ("Artefacts", f"`{card['artefact']}`, `models/model_card.json`; retrain with `{card['retrain']}`"),
        ("Cross-validated performance", f"copied from `{card['cv_metrics_source'].split(' ')[0]}`; "
                                        "see [Performance](#performance)"),
    ]
    lines = ["## Model details", "", "| | |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    lines += ["", "## Intended use", "", card["intended_use"], "", "## Not intended for", ""]
    lines += [f"- {x}" for x in card["not_intended_for"]]
    lines += ["", "## Limitations recorded in the model card", ""]
    lines += [f"- {x}" for x in card["limitations"]]
    return "\n".join(lines)


def render_performance(m: dict) -> str:
    """docs/MODEL_CARD.md block: cross-validated performance from results/metrics.json."""
    rc, lz, iv, wg = m["random_cv"], m["lozo"], m["intervals"], m["within_group"]
    rcc, lzc = rc["r2_ci95_cluster"], lz["r2_ci95_cluster"]
    cc = iv["conditional_coverage"]
    q, z = cc["by_observed_quintile"], cc["by_zone"]
    zlo, zhi = min(z, key=z.get), max(z, key=z.get)
    lines = ["## Performance", "",
             f"Validation: {m['cv']}", "",
             "| Measure | Random cross-validation | Leave-one-zone-out |", "|---|---|---|",
             f"| R² | {num(rc['r2_mean'], 3)} (SD {num(rc['r2_sd'], 3)}; 95% CI {ci(rc['r2_ci95'], 3)}) "
             f"| {num(lz['r2_mean'], 3)} (95% CI {ci(lz['r2_ci95'], 3)}) |",
             f"| R², 95% CI resampling whole clusters | {ci(rcc['ci95'], 3)} ({rcc['n_clusters']} {plural(rcc['unit'])}) "
             f"| {ci(lzc['ci95'], 3)} ({lzc['n_clusters']} {plural(lzc['unit'])}) |",
             f"| RMSE (WQS points) | {num(rc['rmse'], 3)} | {num(lz['rmse'], 3)} |",
             f"| MAE (WQS points) | {num(rc['mae'], 3)} | {num(lz['mae'], 3)} |",
             f"| Spearman rank correlation | {num(rc['spearman'], 3)} | {num(lz['spearman'], 3)} |",
             f"| Bottom-20% precision | {num(rc['bottom20_precision'], 2)} | {num(lz['bottom20_precision'], 2)} |",
             "", "The ward-bootstrap CIs hold the out-of-fold predictions fixed and treat wards as independent, so "
                 "they are somewhat too narrow; the cluster-bootstrap CIs keep neighbouring wards together.",
             "", f"Within groups of wards (random cross-validation, R² around the group's own mean): core "
                 f"({wg['core']['n']} wards) {num(wg['core']['r2_around_group_mean'], 2)}, Spearman "
                 f"{num(wg['core']['spearman'], 2)}; outer ({wg['outer']['n']} wards) "
                 f"{num(wg['outer']['r2_around_group_mean'], 2)}, Spearman {num(wg['outer']['spearman'], 2)}.",
             "", "Baselines (R²):", "",
             "| Baseline | Random cross-validation | Leave-one-zone-out |", "|---|---|---|"]
    for k, val in m["baselines"].items():
        lines.append(f"| {model_label(k)} | {num(val, 3)} | {num(m['baselines_lozo'][k], 3)} |")
    lines += ["", f"{iv['level']:.0%} prediction intervals ({iv['method']}): coverage {num(iv['coverage'], 3)} "
                  f"(SD over repeats {num(iv['coverage_sd_over_repeats'], 3)}), mean width "
                  f"{num(iv['mean_width'], 2)} WQS points. Coverage is marginal: on average over wards, "
                  "not for every ward. Because the width is nearly constant, coverage was "
                  f"{num(q['Q1_lowest'], 2)} for the 40 lowest-scoring wards, {num(q['Q3'], 2)} for the middle "
                  f"quintile and {num(q['Q5_highest'], 2)} for the 40 highest-scoring wards, and by zone from "
                  f"{num(z[zlo], 2)} ({zlo}) to {num(z[zhi], 2)} ({zhi}).",
              "", "All learners on the same folds (random cross-validation), compared with the final model by "
                  "corrected resampled t-tests (Nadeau-Bengio), Holm-adjusted over the "
                  f"{len(m['tests_vs_final_model'])} comparisons:", "",
              "| Model | R² (95% CI) | p vs final model (unadjusted; Holm-adjusted) |", "|---|---|---|"]
    tests = m["tests_vs_final_model"]
    for k, val in m["models_random_cv_r2"].items():
        p = "final model" if k == m["final_model"] else f"{fmt_p(tests[k]['p'])}; {fmt_p(tests[k]['p_holm'])}"
        lines.append(f"| {model_label(k)} | {num(val['r2_mean'], 3)} ({ci(val['r2_ci95'], 3)}) | {p} |")
    lines += ["", "Source: `results/metrics.json` (`scripts/02_benchmark.py`); per-model details in "
                  "`results/benchmark.csv` and `results/benchmark_tests.csv`."]
    return "\n".join(lines)


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def rendered_blocks() -> dict[Path, dict[str, str]]:
    m, card = load_json(METRICS), load_json(CARD_JSON)
    return {README: {"headline": render_headline(m)},
            MODEL_CARD_MD: {"model-card": render_model_card(card, m), "performance": render_performance(m)}}


# --------------------------------------------------------------------------------------------------
# Claims: hand-written sentences that quote a result file
# --------------------------------------------------------------------------------------------------
def within_group_skill() -> dict[str, dict[str, float]]:
    """Skill within the core and the outer wards, from results/metrics.json (written by 02; recomputed
    independently from results/oof_predictions.csv by tests/test_models.py)."""
    wg = load_json(METRICS)["within_group"]
    return {g: {"n": wg[g]["n"], "r2": wg[g]["r2_around_group_mean"], "spearman": wg[g]["spearman"]}
            for g in ("core", "outer")}


def _coverage_parts(m: dict) -> tuple[dict, dict, str, str]:
    cc = m["intervals"]["conditional_coverage"]
    q, z = cc["by_observed_quintile"], cc["by_zone"]
    return q, z, min(z, key=z.get), max(z, key=z.get)


def declared_python(card: dict) -> str:
    """Python version of the shipped run. README.md states it, so it must not follow a local rerun on
    another interpreter: requirements-lock.txt declares it, and the model card is the fallback."""
    declared = reference_environment()
    return declared[0] if declared else card["versions"]["python"]


def readme_claims() -> list[str]:
    """Sentences (or parts) of README.md that quote result files; each must appear verbatim."""
    import pandas as pd
    from wardq.explain import NO_DEFICIT
    m = load_json(METRICS)
    rc, lz, bl, iv = m["random_cv"], m["lozo"], m["baselines"], m["intervals"]
    t = m["tests_vs_final_model"]
    learners = _learners(m)
    best = max(learners, key=learners.get)
    table = pd.read_csv(ROOT / "results" / "ward_table.csv")
    skill = within_group_skill()
    diag = load_json(ROOT / "results" / "ward_diagnostics_summary.json")
    leak = load_json(ROOT / "results" / "leakage_demo.json")
    abl = load_json(ROOT / "results" / "ablation.json")
    dq = load_json(ROOT / "data" / "processed" / "data_quality_report.json")
    card = load_json(CARD_JSON)
    et = leak["a_holdouts"]["test_r2"]["et_draft"]
    pre = [abl["families"][f] for f in ("preprocessing_ridge", "preprocessing_et")]
    n_pre = sum(f["n_tests"] for f in pre)
    pre_text = (f"none of the {n_pre} preprocessing and feature-selection variants"
                if all(f["n_significant_holm"] == 0 for f in pre) else "SOME PREPROCESSING VARIANT DIFFERS")
    differ = _differ(m)
    corr = dq["target"]["corrections"]
    assert len(corr) == 1, "README describes exactly one target correction"
    rules = diag["rules"]
    q, z, zlo, zhi = _coverage_parts(m)
    holm_base = {round(t["core_outer"]["p_holm"], 2), round(t["growth_ols"]["p_holm"], 2)}
    assert len(holm_base) == 1, "README says the Holm-adjusted p is the same for both baselines"
    return [
        f"{m['n_wards']} BBMP wards",
        f"{m['n_features']} documented, target-free features",
        f"R² {num(rc['r2_mean'])}, 95% CI {ci(rc['r2_ci95'])}",
        f"Resampling whole assembly constituencies instead gives {ci(rc['r2_ci95_cluster']['ci95'])}",
        f"resampling the eight zones gives {ci(lz['r2_ci95_cluster']['ci95'])}",
        f"outer zone reaches R² {num(bl['core_outer'])}",
        f"population growth alone reaches R² {num(bl['growth_ols'])}",
        f"p = {t['core_outer']['p']:.2f} against the zone baseline and p = {t['growth_ols']['p']:.2f} against the "
        f"growth baseline; Holm-adjusted over the {len(t)} comparisons, {t['core_outer']['p_holm']:.2f} for both",
        f"Within the {skill['core']['n']} core wards",
        f"R² {num(skill['core']['r2'])} around the core-ward mean, Spearman rank correlation "
        f"{num(skill['core']['spearman'])}",
        f"within the {skill['outer']['n']} outer wards they do better (R² {num(skill['outer']['r2'])}",
        f"on average {num(iv['mean_width'])} WQS points wide",
        f"range from {table['wqs_2013'].min():.2f} to {table['wqs_2013'].max():.2f}",
        f"for {iv['coverage']:.1%} of wards",
        f"they covered {q['Q1_lowest']:.0%} of the 40 lowest-scoring wards and {q['Q5_highest']:.0%} of the 40 "
        f"highest-scoring wards, against {q['Q3']:.0%} of the middle quintile, and by zone from {z[zlo]:.0%} ({zlo}) "
        f"to {z[zhi]:.0%} ({zhi})",
        f"({q['Q1_lowest']:.0%} and {q['Q5_highest']:.0%})",
        f"is {num(learners[best])} ({model_label(best).lower()}), against {num(rc['r2_mean'])} for ridge regression",
        "no learner except the null model differs" if differ == ["null"] else "LEARNERS DIFFER",
        f"gives R² {num(lz['r2_mean'])} (leave-one-zone-out)",
        f"{diag['n_wards_with_material_deficit']} of {diag['n_wards']} wards have a material deficit",
        f"{num(-rules['tau_wqs_points'])} WQS points or lower in at least {rules['min_repeats']} of the "
        f"{round(rules['min_repeats'] / rules['stability'])} cross-validation repeats",
        f"other {diag['main_deficit_domain_counts'][NO_DEFICIT]} wards",
        f"ward {diag['examples']['best_official_wqs']['ward_no']}, which has the best official score",
        f"{leak['a_holdouts']['n_seeds']} random 33-ward hold-outs",
        f"median R² of {num(et['earlier_design']['median'])}",
        f"and {num(et['none']['median'])} without augmentation",
        f"{leak['a_holdouts']['seed42']['et_draft']['earlier_design']['percentile_among_seeds']:.0f}th percentile",
        f"best of {leak['c_model_selection_on_one_split']['k_models']} models",
        f"+{leak['c_model_selection_on_one_split']['optimism_vs_winner_mean_fold_r2']['mean']:.3f}",
        pre_text,
        f"ward {corr[0]['ward_no']} now has the official {corr[0]['official_value']:.2f}; it was "
        f"{corr[0]['project_value']:.2f}",
        f"Python {declared_python(card)}",
    ]


def model_card_claims() -> list[str]:
    """Hand-written sentences of docs/MODEL_CARD.md that quote result files."""
    m = load_json(METRICS)
    diag = load_json(ROOT / "results" / "ward_diagnostics_summary.json")
    rules = diag["rules"]
    skill = within_group_skill()
    with open(ROOT / "results" / "final_model_coefficients.csv", newline="", encoding="utf-8") as fh:
        coefs = list(csv.DictReader(fh))
    directional = [r for r in coefs if r["coef_agrees_with_direction"] != "context"]
    against = [r for r in directional if r["coef_agrees_with_direction"] == "no"]
    assert "water_well_uncovered" in {r["feature"] for r in against}, "MODEL_CARD.md discusses water_well_uncovered"
    return [
        f"changes the cross-validated R² by {num(m['comparison_with_paper']['difference_random'], 4)}",
        f"{diag['n_wards_with_material_deficit']} of {diag['n_wards']} wards",
        f"{num(-rules['tau_wqs_points'])} WQS points or lower in at least {rules['min_repeats']} of the "
        f"{round(rules['min_repeats'] / rules['stability'])} repeats",
        f"(median SD {num(diag['repeat_variation_service_domains']['median_sd'], 3)} WQS points)",
        f"by at least {num(rules['tau_indicator_wqs_points'])} WQS points on average",
        f"{diag['flagged_by_area']['outer']} of the {diag['n_wards_with_material_deficit']} flagged wards lie in the "
        "outer zones",
        f"R² {num(skill['core']['r2'])} around the core-ward mean",
        f"{len(against)} of the {len(directional)} service features",
        f"about {num(m['intervals']['mean_width'])} WQS points wide",
    ]


def issues_fixed_claims() -> list[str]:
    """Statements of ISSUES_FIXED.md about the new results."""
    m = load_json(METRICS)
    rules = load_json(ROOT / "results" / "ward_diagnostics_summary.json")["rules"]
    leak = load_json(ROOT / "results" / "leakage_demo.json")["a_holdouts"]
    hp = load_json(ROOT / "results" / "hyperparameters_summary.json")
    enet = hp["enet"]["grid_boundary"]["l1_ratio"]
    et_mf = hp["et"]["grid_boundary"]["max_features"]
    gb_lr = hp["gbr"]["grid_boundary"]["learning_rate"]
    gb_md = hp["gbr"]["grid_boundary"]["max_depth"]
    rf_mf = hp["rf"]["grid_boundary"]["max_features"]
    return [
        f"{leak['seed42']['et_draft']['earlier_design']['percentile_among_seeds']:.0f}th percentile of "
        f"{leak['n_seeds']} hold-outs",
        f"{num(-rules['tau_wqs_points'])} WQS points or lower in at least {rules['stability']:.0%} of the repeats",
        f"minimum size of {num(rules['tau_indicator_wqs_points'])} WQS points",
        f"{m['n_features']}-row feature dictionary",
        f"smallest value in {enet['share_at_lower_end']:.0%} of the folds",
        f"the largest value in the grid ({et_mf['grid'][-1]:g}) in {et_mf['share_at_upper_end']:.0%} (extra trees) and "
        f"{rf_mf['share_at_upper_end']:.0%} (random forest) of the folds",
        f"lowest learning rate ({gb_lr['grid'][0]:g}) in {gb_lr['share_at_lower_end']:.0%} and the highest "
        f"({gb_lr['grid'][-1]:g}) in {gb_lr['share_at_upper_end']:.0%} of the folds",
        f"largest depth ({gb_md['grid'][-1]:g}) in {gb_md['share_at_upper_end']:.0%} of the folds",
    ]


def handoff_claims() -> list[str]:
    """Hand-written sentences of HANDOFF.md that quote result files; each must appear verbatim."""
    m = load_json(METRICS)
    rc, lz, bl, iv = m["random_cv"], m["lozo"], m["baselines"], m["intervals"]
    learners = _learners(m)
    best = max(learners, key=learners.get)
    return [
        f"Random-CV R2: {num(rc['r2_mean'], 3)} (SD {num(rc['r2_sd'], 3)}; ward-bootstrap 95% CI "
        f"{num(rc['r2_ci95'][0], 3)}-{num(rc['r2_ci95'][1], 3)})",
        f"Leave-one-zone-out R2: {num(lz['r2_mean'], 3)} (ward-bootstrap 95% CI "
        f"{num(lz['r2_ci95'][0], 3)}-{num(lz['r2_ci95'][1], 3)})",
        f"RMSE / MAE: {num(rc['rmse'], 3)} / {num(rc['mae'], 3)} WQS points",
        f"Use Python {declared_python(load_json(CARD_JSON))} and the pinned dependencies",
        f"Extra trees is the largest point estimate among learners (about {num(learners[best])} R2)",
        f"baseline already accounts for much of the signal (about {num(bl['core_outer'])} R2)",
        f"intervals average about {num(iv['mean_width'])} WQS points wide",
    ]


ALLOWED_LITERALS = {          # decimal numbers that are not results of this repository
    "README.md": {"0.82", "0.827",      # the earlier draft's withdrawn test R² (docs/LEAKAGE.md)
                  "5.4",                # the earlier draft's withdrawn sequence-modelling R² (issue 17)
                  "3.13",               # required Python version
                  "2.5", "4.0"},        # licence versions (CC BY-SA 2.5 India, CC BY-SA 4.0)
    "MODEL_CARD.md": {"0.82"},
    "HANDOFF.md": {"0.83",          # the withdrawn test R2 of the earlier version
                   "3.36", "3.63"},  # Ward 1: transposed project score and its official value
}
NUMBER = re.compile(r"(?<![\w.])[−-]?\d+(?:\.\d+)+(?!\w)")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _prose(text: str) -> str:
    """Text without generated blocks and fenced code blocks."""
    text = re.sub(r"<!-- BEGIN GENERATED .*?<!-- END GENERATED [^>]*-->", " ", text, flags=re.S)
    return re.sub(r"```.*?```", " ", text, flags=re.S)


def _tokens(text: str) -> set[str]:
    return {t.lstrip("−-") for t in NUMBER.findall(text)}


# --------------------------------------------------------------------------------------------------
# Refresh entry point
# --------------------------------------------------------------------------------------------------
def refresh() -> None:
    """Rewrite the generated blocks of README.md and docs/MODEL_CARD.md (deterministic)."""
    blocks = rendered_blocks()
    for path, named in blocks.items():
        text = path.read_text(encoding="utf-8")
        for name, content in named.items():
            text = replace_block(text, name, BLOCKS[path][name], content)
        path.write_text(text, encoding="utf-8")
        print(f"refreshed {path.relative_to(ROOT)}")


# --------------------------------------------------------------------------------------------------
# Tests: absolute paths
# --------------------------------------------------------------------------------------------------
def _repository_files(suffixes: set[str]) -> list[Path]:
    out = []
    for p in sorted(ROOT.rglob("*")):
        rel_parts = p.relative_to(ROOT).parts
        if p.is_file() and p.suffix in suffixes and not any(part in SKIP_DIRS for part in rel_parts):
            out.append(p)
    return out


def test_no_absolute_paths_in_repository_files():
    offenders = []
    root_text = str(ROOT)
    for p in _repository_files(TEXT_SUFFIXES):
        text = p.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            hits = [m.group(0) for pat in ABSOLUTE_PATH_PATTERNS for m in pat.finditer(line)]
            if root_text in line:
                hits.append("<this checkout's location>")
            offenders += [f"{p.relative_to(ROOT)}:{i}: {h}" for h in hits]
    assert not offenders, "absolute paths found (use paths relative to the repository root):\n" + "\n".join(offenders)


def test_saved_model_contains_no_absolute_paths():
    if not FINAL_MODEL.exists():
        pytest.fail("models/final_model.joblib not found: run python scripts/05_train_final_model.py")
    blob = FINAL_MODEL.read_bytes()
    for needle in (str(ROOT).encode(), b"/" + b"Users/", b"/" + b"home/", b"/" + b"private/", b"\\" + b"Users\\"):
        assert needle not in blob, f"the saved model contains an absolute path ({needle!r})"


# --------------------------------------------------------------------------------------------------
# Tests: versions
# --------------------------------------------------------------------------------------------------
def _pins(path: Path) -> dict[str, str]:
    pins = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+!-]+)", line)
        assert m, f"{path.relative_to(ROOT)}: '{line}' is not pinned with == to one exact version"
        pins[m.group(1).lower()] = m.group(2)
    assert pins, f"{path.relative_to(ROOT)} lists no packages"
    return pins


def test_requirements_are_pinned_to_the_installed_versions():
    all_pins = [_pins(p) for p in REQUIREMENTS]
    for path, pins in zip(REQUIREMENTS, all_pins):
        for pkg, pinned in pins.items():
            try:
                installed = version(pkg)
            except PackageNotFoundError:
                pytest.fail(f"{pkg} (pinned in {path.relative_to(ROOT)}) is not installed")
            assert installed == pinned, f"{pkg}: pinned {pinned} in {path.relative_to(ROOT)}, installed {installed}"
    root_pins, dash_pins = all_pins
    for pkg in set(root_pins) & set(dash_pins):
        assert root_pins[pkg] == dash_pins[pkg], f"{pkg} is pinned differently in the two requirements files"
    assert set(dash_pins) <= set(root_pins), "every dashboard requirement is also in requirements.txt"


def test_model_card_versions_match_installed():
    from wardq.models import VERSION_PACKAGES
    card = load_json(CARD_JSON)
    saved = card["versions"]
    assert set(VERSION_PACKAGES) <= set(saved), "the model card does not record every checked package"
    py_now = platform.python_version()
    assert saved["python"].split(".")[:2] == py_now.split(".")[:2], \
        f"model card: Python {saved['python']}, running {py_now}; run python scripts/05_train_final_model.py"
    root_pins = _pins(REQUIREMENTS[0])
    for pkg in VERSION_PACKAGES:
        assert saved[pkg] == version(pkg), f"model card: {pkg} {saved[pkg]}, installed {version(pkg)}"
        assert root_pins[pkg] == saved[pkg], f"requirements.txt pins {pkg} {root_pins[pkg]}, model card {saved[pkg]}"
    assert load_json(METRICS)["software"] == saved, "metrics.json and the model card record different software"


def test_model_card_data_checksums_are_current():
    card = load_json(CARD_JSON)
    for relpath, expected in card["data_sha256"].items():
        actual = hashlib.sha256((ROOT / relpath).read_bytes()).hexdigest()
        assert actual == expected, f"{relpath} changed after the model was trained: run bash run_all.sh"


def test_model_card_copies_metrics_json():
    card, m = load_json(CARD_JSON), load_json(METRICS)
    for key in ("random_cv", "lozo", "baselines", "intervals", "cv"):
        assert card["cv_metrics"][key] == m[key], key
    assert card["model"] == m["final_model"] and card["n_features"] == m["n_features"]


# --------------------------------------------------------------------------------------------------
# Tests: README.md and docs/MODEL_CARD.md quote the result files
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path", [README, MODEL_CARD_MD], ids=["README", "MODEL_CARD"])
def test_generated_blocks_match_the_result_files(path):
    text = path.read_text(encoding="utf-8")
    for name, content in rendered_blocks()[path].items():
        block = get_block(text, name)
        assert block is not None, f"{path.name}: generated block '{name}' missing"
        assert block == content, f"{path.name}: block '{name}' is out of date; run {REFRESH_CMD}"


def test_readme_numbers_equal_the_result_files():
    text = _norm(README.read_text(encoding="utf-8"))
    missing = [c for c in readme_claims() if _norm(c) not in text]
    assert not missing, "README.md does not state these numbers from the result files (update the text):\n" \
        + "\n".join(missing)


def test_model_card_numbers_equal_the_result_files():
    text = _norm(MODEL_CARD_MD.read_text(encoding="utf-8"))
    missing = [c for c in model_card_claims() if _norm(c) not in text]
    assert not missing, "docs/MODEL_CARD.md does not state these numbers from the result files:\n" + "\n".join(missing)


def test_handoff_numbers_equal_the_result_files():
    text = _norm(HANDOFF.read_text(encoding="utf-8"))
    missing = [c for c in handoff_claims() if _norm(c) not in text]
    assert not missing, "HANDOFF.md does not state these numbers from the result files (update the text):\n" \
        + "\n".join(missing)


def test_issues_fixed_numbers_equal_the_result_files():
    text = _norm(ISSUES_FIXED.read_text(encoding="utf-8"))
    missing = [c for c in issues_fixed_claims() if _norm(c) not in text]
    assert not missing, "ISSUES_FIXED.md does not state these numbers from the result files:\n" + "\n".join(missing)


@pytest.mark.parametrize("path, claims", [(README, readme_claims), (MODEL_CARD_MD, model_card_claims),
                                           (HANDOFF, handoff_claims)],
                         ids=["README", "MODEL_CARD", "HANDOFF"])
def test_every_number_in_the_prose_is_traced(path, claims):
    """A decimal number outside the generated blocks must come from a claim or be an allowed literal."""
    traced = set().union(*(_tokens(c) for c in claims())) | ALLOWED_LITERALS[path.name]
    untraced = sorted(_tokens(_prose(path.read_text(encoding="utf-8"))) - traced)
    assert not untraced, f"{path.name} states numbers without a source (add a claim or remove them): {untraced}"


def test_readme_has_licence_line_and_citation():
    text = README.read_text(encoding="utf-8")
    assert LICENCE_LINE in text
    assert ("How much of ward service quality can census data predict? Leakage-audited, spatially "
            "validated evidence from Bengaluru's 198 wards") in _norm(text)
    assert "manuscript in preparation" in text.lower()


def test_readme_withdraws_the_earlier_headline():
    text = _norm(README.read_text(encoding="utf-8")).lower()
    assert "withdrawn" in text and "leakage" in text
    for doc in ("ISSUES_FIXED.md", "docs/LEAKAGE.md", "docs/ABLATION.md", "docs/DATA.md", "docs/MODEL_CARD.md",
                "docs/PREDICT.md", "dashboard/README.md"):
        assert doc.lower() in text, f"README.md does not point to {doc}"


# --------------------------------------------------------------------------------------------------
# Tests: code hygiene and the one-command run
# --------------------------------------------------------------------------------------------------
def _python_files() -> list[Path]:
    return [p for p in _repository_files({".py"}) if p.relative_to(ROOT).parts[0] in
            ("src", "scripts", "tools", "dashboard", "tests")]


def test_every_python_file_has_a_module_docstring():
    missing = [str(p.relative_to(ROOT)) for p in _python_files()
               if not (ast.get_docstring(ast.parse(p.read_text(encoding="utf-8"))) or "").strip()]
    assert not missing, f"module docstring missing: {missing}"


def test_scripts_locate_the_repository_from_their_own_file():
    entry_points = sorted((ROOT / "scripts").glob("*.py")) + sorted((ROOT / "tools").glob("*.py")) \
        + [ROOT / "dashboard" / "app.py"]
    for p in entry_points:
        text = p.read_text(encoding="utf-8")
        assert re.search(r"Path\(__file__\)\.resolve\(\)\.parents\[1\]", text), \
            f"{p.relative_to(ROOT)} does not derive the repository root from its own location"


def _numbered_scripts() -> list[str]:
    return sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts").glob("[0-9][0-9]_*.py"))


GENERATION_STEPS = ("tools/predict_from_inputs.py --write-templates", "tests/test_dictionary.py --refresh",
                    "tests/test_reproducibility.py --refresh")


def test_run_all_runs_every_numbered_script_in_order_then_the_tests():
    text = RUN_ALL.read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert re.search(r"^set -euo pipefail$", code, re.M), "run_all.sh must stop at the first error"
    assert 'PYTHON="${PYTHON:-python}"' in code
    assert 'cd "$(dirname "$0")"' in code, "run_all.sh must run from the repository root"
    called = list(dict.fromkeys(re.findall(r"scripts/\d\d_\w+\.py\b", code)))
    scripts = _numbered_scripts()
    for optional in (s for s in called if not (ROOT / s).exists()):
        assert re.search(rf"if \[ -f {re.escape(optional)} \]", code), f"{optional} is run but does not exist"
    ordered = [s for s in called if (ROOT / s).exists()]
    assert ordered == scripts, f"run_all.sh runs {ordered}, the repository has {scripts}"
    assert scripts[:6] == ["scripts/01_build_dataset.py", "scripts/02_benchmark.py", "scripts/03_leakage_demo.py",
                           "scripts/04_ablation.py", "scripts/05_train_final_model.py",
                           "scripts/06_ward_diagnostics.py"]
    last_script = max(code.rfind(s) for s in scripts)
    # the generated files that tests require to be current are regenerated after the scripts (review VD-F7)
    positions = [code.find(step) for step in GENERATION_STEPS]
    assert all(pos > last_script for pos in positions), f"run_all.sh must run {GENERATION_STEPS} after the scripts"
    assert positions == sorted(positions)
    assert code.rfind("-m pytest") > max(positions), "pytest must run after the scripts and the regeneration"


def test_no_sequence_modelling():
    """Issue 17: wards have no time order, so time-series validation or sequence models do not apply."""
    banned = ("TimeSeries" + "Split", "LS" + "TM", "GR" + "U(")
    offenders = [f"{p.relative_to(ROOT)}: {b}" for p in _python_files() for b in banned
                 if b in p.read_text(encoding="utf-8")]
    assert not offenders, offenders
    assert not [p for p in ROOT.rglob("*sequence*") if not any(s in p.parts for s in SKIP_DIRS)]


# --------------------------------------------------------------------------------------------------
# Tests: ISSUES_FIXED.md and the documentation's references
# --------------------------------------------------------------------------------------------------
DOCS = (README, ISSUES_FIXED, MODEL_CARD_MD)
NEW_TOP_LEVEL = ("src", "scripts", "tools", "dashboard", "tests", "docs", "data", "results", "models",
                 "templates")


def _issue_rows() -> dict[int, str]:
    rows = {}
    for line in ISSUES_FIXED.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|", line)
        if m:
            n = int(m.group(1))
            assert n not in rows, f"issue {n} has two rows"
            rows[n] = line
    return rows


def test_issues_fixed_covers_every_owner_issue():
    rows = _issue_rows()
    assert set(rows) == OWNER_ISSUES, f"rows {sorted(rows)} vs the owner's issues {sorted(OWNER_ISSUES)}"
    for n, line in rows.items():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        assert len(cells) == 6 and all(cells), f"issue {n}: every column must be filled"
        assert re.search(r"`(?:new ml|endsem)/[^`]+:\d", cells[2]), f"issue {n}: old file:line missing"
        assert "tests/" in cells[4] or "results/" in cells[4], f"issue {n}: no verification cited"
        assert cells[5].split()[0].strip("*") in {"Fixed", "Partly", "Removed"}, f"issue {n}: status '{cells[5]}'"


def _test_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")}


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_cited_tests_files_and_functions_exist(doc):
    text = doc.read_text(encoding="utf-8")
    problems = []
    for file, name in re.findall(r"(tests/test_\w+\.py)::(test_\w+)", text):
        path = ROOT / file
        if not path.exists() or name not in _test_names(path):
            problems.append(f"{file}::{name}")
    for token in re.findall(r"`((?:%s)/[^`\s]+)`" % "|".join(NEW_TOP_LEVEL), text):
        relpath = re.split(r"::|:\d", token)[0].rstrip("/")
        if "*" in relpath or "<" in relpath or relpath.startswith("results/cache"):
            continue                              # patterns, placeholders, git-ignored caches
        if not (ROOT / relpath).exists():
            problems.append(relpath)
    for dotted in set(re.findall(r"`(wardq\.\w+(?:\.\w+)?)", text)):
        parts = dotted.split(".")
        try:
            mod = importlib.import_module(".".join(parts[:2]))
        except ImportError:
            problems.append(dotted)
            continue
        if len(parts) == 3 and not hasattr(mod, parts[2]):
            problems.append(dotted)
    assert not problems, f"{doc.name} cites things that do not exist: {sorted(set(problems))}"


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_relative_links_resolve(doc):
    text = doc.read_text(encoding="utf-8")
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"(https?:|mailto:|#)", target):
            continue
        if not (doc.parent / target.split("#", 1)[0]).exists():
            broken.append(target)
    assert not broken, f"{doc.name}: broken links {broken}"


# --------------------------------------------------------------------------------------------------
# Tests: results are current with the code and data (review VE-F2)
# --------------------------------------------------------------------------------------------------
# result file -> files its fingerprint must cover (the producing script and the modules it relies on)
FINGERPRINTED = {
    "results/metrics.json": ("scripts/02_benchmark.py", "src/wardq/models.py", "src/wardq/validation.py",
                             "src/wardq/uncertainty.py", "data/processed/ward_features.csv"),
    "results/leakage_demo.json": ("scripts/03_leakage_demo.py", "src/wardq/augmentation.py", "src/wardq/models.py",
                                  "results/oof_predictions.csv"),
    "results/ablation.json": ("scripts/04_ablation.py", "src/wardq/transformers.py", "src/wardq/models.py",
                              "data/processed/ward_features.csv"),
    "models/model_card.json": ("scripts/05_train_final_model.py", "src/wardq/models.py", "src/wardq/uncertainty.py"),
    "results/ward_diagnostics_summary.json": ("scripts/06_ward_diagnostics.py", "src/wardq/explain.py",
                                              "data/reference/feature_dictionary.csv", "results/oof_predictions.csv"),
}


@pytest.mark.parametrize("result", sorted(FINGERPRINTED))
def test_results_were_produced_by_the_current_code_and_data(result):
    """Each result records the SHA-256 of the code and data it was produced from. Editing a model grid,
    a script or an input without re-running the scripts makes this test fail."""
    fp = load_json(ROOT / result).get("fingerprint")
    assert fp, f"{result} records no fingerprint: run bash run_all.sh"
    missing = [f for f in FINGERPRINTED[result] if f not in fp]
    assert not missing, f"{result}: the fingerprint does not cover {missing}"
    changed = [f for f, digest in fp.items()
               if not (ROOT / f).is_file() or hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != digest]
    assert not changed, f"{result} is stale: {changed} changed since it was produced; run bash run_all.sh"


# --------------------------------------------------------------------------------------------------
# Tests: every package is pinned (review VD-F6)
# --------------------------------------------------------------------------------------------------
def dependency_closure(names) -> dict[str, str]:
    """{canonical name: installed version} of ``names`` and of everything they require (markers
    evaluated for this platform, no extras), read from the installed package metadata."""
    from importlib.metadata import distribution
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    seen: dict[str, str] = {}
    stack = list(names)
    while stack:
        name = canonicalize_name(stack.pop())
        if name in seen:
            continue
        dist = distribution(name)
        seen[name] = dist.version
        for raw in dist.requires or []:
            req = Requirement(raw)
            if req.marker is None or req.marker.evaluate({"extra": ""}):
                stack.append(req.name)
    return dict(sorted(seen.items()))


def render_lock() -> str:
    closure = dependency_closure(_pins(REQUIREMENTS[0]))
    head = [f"# Every package (direct and transitive) of the environment that produced the results: Python "
            f"{platform.python_version()}, {platform.system()} {platform.machine()}.",
            "# Install with  pip install -r requirements-lock.txt  (requirements.txt pins the direct dependencies).",
            "# Packages needed only on other operating systems are resolved by pip.",
            f"# Generated by  {LOCK_CMD}  from the installed package metadata; do not edit by hand."]
    return "\n".join(head + [f"{k}=={v}" for k, v in closure.items()]) + "\n"


def test_lock_file_pins_every_package_of_the_environment():
    assert LOCK.exists(), f"requirements-lock.txt missing: run {LOCK_CMD}"
    lock = _pins(LOCK)
    for path in REQUIREMENTS:
        for pkg, pinned in _pins(path).items():
            from packaging.utils import canonicalize_name
            assert lock.get(canonicalize_name(pkg)) == pinned, f"{pkg} {pinned} ({path.name}) is not in the lock"
    readme = _norm(README.read_text(encoding="utf-8"))
    assert "pip install -r requirements-lock.txt" in readme
    if not on_reference_platform():
        pytest.skip(f"requirements-lock.txt pins {reference_environment()}; this run is Python "
                    f"{platform.python_version()}, {platform.system()} {platform.machine()}, and pip resolves "
                    "some packages by operating-system markers")
    expected = dependency_closure(_pins(REQUIREMENTS[0]))
    assert lock == expected, f"requirements-lock.txt is not the dependency closure of requirements.txt: run {LOCK_CMD}"


# --------------------------------------------------------------------------------------------------
# Tests: licence references (review VF-03)
# --------------------------------------------------------------------------------------------------
def test_no_document_points_to_a_missing_licence_file():
    docs = [README, ISSUES_FIXED, MODEL_CARD_MD] + sorted((ROOT / "docs").glob("*.md")) + \
        sorted((ROOT / "data").glob("*.md")) + [ROOT / "dashboard" / "README.md"]
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        if re.search(r"licen[cs]e file|\bLICEN[CS]E\b(?!S\.md)", text):
            assert (ROOT / "LICENSE").exists(), f"{doc.relative_to(ROOT)} refers to a licence file that does not exist"
    licences = ROOT / "data" / "LICENCES.md"
    assert licences.exists(), "data/LICENCES.md (terms of every shipped data file) is missing"
    text = licences.read_text(encoding="utf-8")
    for uri in ("https://creativecommons.org/licenses/by-sa/2.5/in/", "https://creativecommons.org/licenses/by-sa/4.0/",
                "https://data.gov.in/government-open-data-license-india"):
        assert uri in text, uri
    for shipped in ("data/raw/cleaned_dataset.csv", "data/raw/BBMP_oldWards.geojson",
                    "data/reference/ward_zone_lookup.csv", "data/reference/wqs2013_databook_categories.csv",
                    "data/processed/", "results/", "models/final_model.joblib", "templates/"):
        assert shipped in text, f"data/LICENCES.md does not cover {shipped}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--refresh", action="store_true",
                        help="rewrite the generated blocks of README.md and docs/MODEL_CARD.md")
    parser.add_argument("--write-lock", action="store_true",
                        help="rewrite requirements-lock.txt from the installed package metadata")
    args = parser.parse_args()
    if args.refresh:
        refresh()
    if args.write_lock:
        LOCK.write_text(render_lock(), encoding="utf-8")
        print(f"wrote {LOCK.relative_to(ROOT)}")
    if not (args.refresh or args.write_lock):
        parser.print_help()
