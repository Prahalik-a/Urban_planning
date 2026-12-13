"""
06 -- Ward diagnostics: which service domains are associated with a lower predicted score of a ward
(replaces the earlier draft's "main area of lack" report; issues 2, 5, 13 and 14).

* Explanations come from the final model specification, wardq.models.make_model('ridge'), fitted
  out of fold on the benchmark's repeated 5-fold x 10 splits (seed 2026): every ward is explained
  only by the fold models that did not see it, in each of the 10 repeats. Contributions are exact
  linear terms (no sampling), so re-running gives identical files.
* Rules (wardq.explain): a service domain is a material deficit iff its signed contribution sum is
  <= -0.10 WQS points in >= 80% of the repeats; indicators are listed only if they are service
  measures (direction != 0 in data/reference/feature_dictionary.csv), stably negative, on the
  undesirable side of the city median, at least 0.01 WQS points on average, and the coefficients of
  the fold models that explained the ward agree in sign with the direction in >= 80% of the
  repeats. Contributions whose fold coefficient runs against the direction are kept apart (never a
  deficit, never offsetting one). Context features (household composition, tenure, assets,
  cooking fuel, bathing facilities, demographics, ...) are never reported as a deficit.
* Nothing fitted on all 198 wards is used: a ward's own official score cannot change its report.
* Wording: indicators are "associated with a lower predicted score; examine in a field audit".
  They are associations, not causes, and nothing here says how to change a ward's score.

Inputs: data/processed/ward_features.csv (01), results/oof_predictions.csv and results/ward_table.csv
(02; used as cross-checks).

Outputs (results/):
  ward_diagnostics.csv           ward x group: contrib_mean, contrib_sd (over repeats),
                                 n/share of repeats <= -0.10, material (context: never)
  ward_deficits.csv              per ward: main_deficit_domain ('No material deficit identified' if
                                 none), material domains, indicators to examine (JSON list), summary
  ward_diagnostics_summary.json  counts and distributions quoted in the README and the dashboard

Run:  python scripts/06_ward_diagnostics.py
"""
import sys, pathlib  # noqa: E401
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wardq import explain as E  # noqa: E402
from wardq import models as M  # noqa: E402
from wardq import validation as V  # noqa: E402
from wardq.config import (DATA_PROCESSED, N_REPEATS, N_SPLITS, RESULTS, SEED, STABILITY, TARGET, TAU,  # noqa: E402
                          TAU_INDICATOR, WARD_FEATURES, ensure_dir, fingerprint, limit_threads, rel,
                          wardq_sources)
from wardq.data import load_wards  # noqa: E402
from wardq.features import (FEATURE_DICTIONARY_PATH, build_features, load_feature_dictionary,  # noqa: E402
                            load_ward_features)

OUT_DIAGNOSTICS = RESULTS / "ward_diagnostics.csv"
OUT_DEFICITS = RESULTS / "ward_deficits.csv"
OUT_SUMMARY = RESULTS / "ward_diagnostics_summary.json"
OOF_PREDICTIONS = RESULTS / "oof_predictions.csv"
WARD_TABLE = RESULTS / "ward_table.csv"
EXAMPLE_WARDS = {"best_official_wqs": 168, "worst_official_wqs": 6}
ATOL = 1e-9
FINGERPRINT_FILES = (wardq_sources("data", "features", "models", "validation", "explain")
                     + [ROOT / "scripts" / "06_ward_diagnostics.py", WARD_FEATURES, DATA_PROCESSED / "wards.csv",
                        FEATURE_DICTIONARY_PATH, OOF_PREDICTIONS, WARD_TABLE])


def rounded(obj, nd: int = 6):
    """Round floats for the JSON output (stable, readable); fail on non-finite numbers."""
    if isinstance(obj, dict):
        return {k: rounded(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        if not np.isfinite(obj):
            raise ValueError("non-finite number in JSON output")
        return round(float(obj), nd)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_text(text: str, path: pathlib.Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def load_inputs():
    wards = load_wards()
    X = build_features(wards)
    if not load_ward_features().equals(X):
        raise SystemExit("data/processed/ward_features.csv is stale: run python scripts/01_build_dataset.py")
    return wards, X, wards[TARGET].to_numpy(float)


def cross_check(oof: E.OOFContributions) -> dict:
    """The contributions must reproduce the benchmark's out-of-fold ridge predictions (02) exactly."""
    for path in (OOF_PREDICTIONS, WARD_TABLE):
        if not path.exists():
            raise SystemExit(f"{rel(path)} not found: run python scripts/02_benchmark.py first")
    allp = V.read_result_csv(OOF_PREDICTIONS)
    bench = allp[(allp["model"] == M.FINAL_MODEL) & (allp["scheme"] == "random")]
    wards_b, _, P = V.oof_matrix(bench)
    if not np.array_equal(wards_b, oof.wards) or P.shape != oof.pred.shape:
        raise SystemExit("results/oof_predictions.csv does not cover the same wards/repeats: re-run 02_benchmark.py")
    d_pred = float(np.abs(P - oof.pred).max())
    table = V.read_result_csv(WARD_TABLE).set_index("ward_no").loc[oof.wards]
    d_table = float(np.abs(table["pred_oof"].to_numpy(float) - oof.pred.mean(axis=0)).max())
    if d_pred > ATOL or d_table > ATOL:
        raise SystemExit(f"out-of-fold contributions do not reproduce the benchmark predictions "
                         f"(max |diff| {d_pred:.2e} / ward_table {d_table:.2e}): re-run 02_benchmark.py")
    return {"max_abs_diff_vs_oof_predictions": d_pred, "max_abs_diff_vs_ward_table_pred_oof": d_table}


def example(res: E.WardDiagnostics, wards: pd.DataFrame, ward_no: int) -> dict:
    row = res.deficits.set_index("ward_no").loc[ward_no]
    w = wards.set_index("ward_no").loc[ward_no]
    diag = res.diagnostics[res.diagnostics["ward_no"] == ward_no].set_index("domain")
    inds = json.loads(row["indicators"])
    return {
        "ward_no": int(ward_no), "ward_name": str(row["ward_name"]), "wqs_2013": float(w[TARGET]),
        "rank_2013": int(w["rank_2013"]), "main_deficit_domain": str(row["main_deficit_domain"]),
        "material_domains": json.loads(row["material_domains"]),
        "domain_contrib_mean": {g: float(v) for g, v in diag["contrib_mean"].items()},
        "n_indicators": int(row["n_indicators"]),
        "first_indicators": [{k: i[k] for k in ("feature", "value", "city_median", "contrib_mean")} for i in inds[:5]],
        "summary": str(row["summary"]),
    }


def main() -> None:
    limit_threads()
    ensure_dir(RESULTS)
    wards, X, y = load_inputs()
    dictionary = load_feature_dictionary()
    splits = V.repeated_kfold(len(y), N_SPLITS, N_REPEATS, SEED)
    oof, res = E.run_ward_diagnostics(wards, X, dictionary, splits)
    checks = cross_check(oof)

    write_text(E.to_csv_text(res.diagnostics), OUT_DIAGNOSTICS)
    write_text(E.to_csv_text(res.deficits), OUT_DEFICITS)
    summary = {
        "generated_by": "scripts/06_ward_diagnostics.py (wardq.explain)",
        "model": f"{M.FINAL_MODEL}: wardq.models.make_model('{M.FINAL_MODEL}'), out of fold",
        "cv": f"repeated {N_SPLITS}-fold x {N_REPEATS}, seed {SEED} (the benchmark's splits)",
        "rules": {
            "tau_wqs_points": TAU, "stability": STABILITY, "tau_indicator_wqs_points": TAU_INDICATOR,
            "min_repeats": E.min_repeats(N_REPEATS, STABILITY),
            "material_deficit": f"service-domain contribution sum <= -{TAU} in >= {E.min_repeats(N_REPEATS)} "
                                f"of {N_REPEATS} repeats",
            "service_domain_sum": "a service indicator's contribution counts in its domain in a repeat only if "
                                  "the coefficient of the fold model that explained the ward has the sign of the "
                                  "reviewed direction; otherwise it goes to the not-interpreted group",
            "indicator": f"direction != 0; contribution negative in >= {E.min_repeats(N_REPEATS)} of {N_REPEATS} "
                         f"repeats and on average; mean contribution <= -{TAU_INDICATOR}; value on the "
                         "undesirable side of the city median; the coefficients of the fold models that "
                         f"explained the ward agree in sign with the direction in >= {E.min_repeats(N_REPEATS)} "
                         f"of {N_REPEATS} repeats; feature in one of the ward's material domains",
            "out_of_fold": "every input of a ward's report comes from fold models that did not see the ward; "
                           "no model fitted on all 198 wards is used",
            "wording": E.INDICATOR_PHRASE,
        },
        "groups": {g: len(c) for g, c in res.groups.items()},
        **E.summarise(res, wards),
        "examples": {k: example(res, wards, w) for k, w in EXAMPLE_WARDS.items()},
        "checks": checks,
        "fingerprint": fingerprint(FINGERPRINT_FILES),
    }
    write_text(json.dumps(rounded(summary), indent=2, ensure_ascii=False) + "\n", OUT_SUMMARY)

    s = summary
    print(f"{s['n_wards_with_material_deficit']} of {s['n_wards']} wards have >= 1 material deficit "
          f"({100 * s['share_wards_with_material_deficit']:.0f}%)")
    print("main deficit domain:", s["main_deficit_domain_counts"])
    print("wards per material domain:", s["material_domain_counts"])
    print("most frequent indicators:", ", ".join(f"{t['feature']} ({t['n_wards']})" for t in s["top_5_indicators"]))
    for k, e in s["examples"].items():
        print(f"ward {e['ward_no']} ({k}, WQS {e['wqs_2013']:.2f}, rank {e['rank_2013']}): {e['summary']}")
    print(f"cross-check vs 02: max |diff| {checks['max_abs_diff_vs_oof_predictions']:.1e}")
    print(f"wrote {rel(OUT_DIAGNOSTICS)}, {rel(OUT_DEFICITS)}, {rel(OUT_SUMMARY)}")


if __name__ == "__main__":
    main()
