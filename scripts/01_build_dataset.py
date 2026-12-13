"""
01 -- Build the 198-ward analysis dataset.

Reads data/raw/cleaned_dataset.csv, the BBMP ward layer, the official WQS 2013 Databook and the
ward-zone lookup (see wardq.data for every rule and assertion) and writes:

  data/processed/wards.csv                 ward metadata + official WQS 2013, components, rank
  data/processed/ward_features.csv         ward_no + model features (dictionary order)
  data/processed/feature_names.txt         one feature name per line (dictionary order)
  data/processed/data_quality_report.json  duplicates, target correction, excluded columns

Run:  python scripts/01_build_dataset.py
"""
import sys, pathlib  # noqa: E401
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import json  # noqa: E402

from wardq.config import DATA_PROCESSED, FEATURE_NAMES, WARD_FEATURES, ensure_dir, limit_threads, rel  # noqa: E402
from wardq.data import META_COLUMNS, data_quality_report, load_wards  # noqa: E402
from wardq.features import build_features  # noqa: E402


def main() -> None:
    limit_threads()
    ensure_dir(DATA_PROCESSED)
    wards = load_wards()
    X = build_features(wards)
    assert list(X.index) == list(wards["ward_no"]), "feature rows must follow the ward table"

    wards[META_COLUMNS].to_csv(DATA_PROCESSED / "wards.csv", index=False, lineterminator="\n")
    X.reset_index().to_csv(WARD_FEATURES, index=False, lineterminator="\n")
    FEATURE_NAMES.write_text("\n".join(X.columns) + "\n", encoding="utf-8")
    report = data_quality_report()
    report["features"] = {"n_features": int(X.shape[1]), "n_wards": int(X.shape[0]),
                          "checked_against": "data/reference/feature_dictionary.csv (required)"}
    with open(DATA_PROCESSED / "data_quality_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(f"wards: {len(wards)} (removed {report['duplicates']['rows_removed']} duplicate rows; "
          f"target corrections: {report['target']['corrections']})")
    print(f"features: {X.shape[1]} -> {rel(WARD_FEATURES)} (checked against the feature dictionary)")
    print(f"zones: {report['zones']['counts']}")


if __name__ == "__main__":
    main()
