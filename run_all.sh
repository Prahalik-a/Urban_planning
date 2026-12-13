#!/usr/bin/env bash
# Rebuild every result of the project from the input data in data/raw and data/reference, then
# run the test suite. One command, from any working directory:
#
#   bash run_all.sh                           # uses `python` on PATH
#   PYTHON=.venv/bin/python bash run_all.sh   # or any Python 3.13 with requirements.txt installed
#   bash run_all.sh --recompute               # ignore the cross-validation caches of 02 and 04
#
# Steps, in order (each script is idempotent and writes only to data/processed/, results/ and
# models/):
#   01_build_dataset       198-ward table, official target, features      -> data/processed/
#   02_benchmark           all models, repeated 10 x 5 CV + leave-one-zone-out, intervals
#                          -> results/metrics.json (the single source of the headline numbers)
#   03_leakage_demo        the earlier draft's augmentation leak, measured  -> results/leakage_demo.json
#   04_ablation            domains and preprocessing on identical folds    -> results/ablation.csv
#   05_train_final_model   final ridge model + model card                  -> models/
#   06_ward_diagnostics    out-of-fold ward diagnostics                    -> results/ward_*.csv
#   07_figures             optional; run only if the script exists
#   then the generated files that the tests require to be current:
#     tools/predict_from_inputs.py --write-templates   input templates      -> templates/
#     tests/test_dictionary.py --refresh               correlation table and checksum block of docs/DATA.md
#     tests/test_reproducibility.py --refresh          generated blocks of README.md and docs/MODEL_CARD.md
#   pytest -q              the whole test suite (hand-written numbers in the docs are checked
#                          against the result files; a failing claim names the sentence to update)
#
# The script stops at the first step that fails. Without caches the run takes about 45-60 minutes
# on 3 cores (most of it in 02); with the caches in results/cache/ it takes about 10 minutes.
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

RECOMPUTE=()
for arg in "$@"; do
    case "$arg" in
        --recompute) RECOMPUTE=(--recompute) ;;
        *) echo "run_all.sh: unknown argument '$arg' (only --recompute is accepted)" >&2; exit 2 ;;
    esac
done

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "run_all.sh: Python interpreter '$PYTHON' not found; set PYTHON=/path/to/python" >&2
    exit 2
fi

step() {
    echo
    echo "=== $* ==="
    local start=$SECONDS
    "$@"
    echo "--- done in $((SECONDS - start)) s"
}

step "$PYTHON" scripts/01_build_dataset.py
step "$PYTHON" scripts/02_benchmark.py ${RECOMPUTE[@]+"${RECOMPUTE[@]}"}
step "$PYTHON" scripts/03_leakage_demo.py
step "$PYTHON" scripts/04_ablation.py ${RECOMPUTE[@]+"${RECOMPUTE[@]}"}
step "$PYTHON" scripts/05_train_final_model.py
step "$PYTHON" scripts/06_ward_diagnostics.py
if [ -f scripts/07_figures.py ]; then
    step "$PYTHON" scripts/07_figures.py
fi
step "$PYTHON" tools/predict_from_inputs.py --write-templates
step "$PYTHON" tests/test_dictionary.py --refresh
step "$PYTHON" tests/test_reproducibility.py --refresh
step "$PYTHON" -m pytest -q

echo
echo "run_all.sh: all steps and tests passed."
