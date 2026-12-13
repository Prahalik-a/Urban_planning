"""
Shared pytest set-up: puts src/ on sys.path, pins numerical libraries to one thread and provides
session-wide fixtures for the ward table, the feature matrix, the target and the main artefacts.

Tests that read artefacts (results/, models/) expect the scripts to have run first
(``bash run_all.sh`` runs scripts 01-06, and 07 if present, then pytest); a missing artefact fails
with the command that creates it.
"""
from __future__ import annotations

import json
import os
import platform
import re
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402

ARTEFACT_SOURCES = {
    "data/processed/ward_features.csv": "scripts/01_build_dataset.py",
    "data/processed/wards.csv": "scripts/01_build_dataset.py",
    "results/metrics.json": "scripts/02_benchmark.py",
    "results/benchmark.csv": "scripts/02_benchmark.py",
    "results/oof_predictions.csv": "scripts/02_benchmark.py",
    "results/ward_table.csv": "scripts/02_benchmark.py",
    "results/cvplus_intervals.csv": "scripts/02_benchmark.py",
    "results/hyperparameters_summary.json": "scripts/02_benchmark.py",
    "results/leakage_demo.json": "scripts/03_leakage_demo.py",
    "results/ablation.json": "scripts/04_ablation.py",
    "models/final_model.joblib": "scripts/05_train_final_model.py",
    "models/model_card.json": "scripts/05_train_final_model.py",
    "results/final_model_coefficients.csv": "scripts/05_train_final_model.py",
    "results/ward_diagnostics.csv": "scripts/06_ward_diagnostics.py",
    "results/ward_deficits.csv": "scripts/06_ward_diagnostics.py",
    "results/ward_diagnostics_summary.json": "scripts/06_ward_diagnostics.py",
}


# --- Reference platform ---------------------------------------------------------------------------
# requirements-lock.txt names the environment that produced the shipped results. A few checks can only
# hold there: pip resolves some packages by operating-system markers (the set differs between Windows
# and Linux), and the maths library can differ in the last bit of a derived feature. Other platforms
# skip those checks instead of failing (see the "reference platform" note in README.md).
LOCK = ROOT / "requirements-lock.txt"
_LOCK_HEAD = re.compile(r"Python (\d+\.\d+\.\d+), ([A-Za-z]+) ([A-Za-z0-9_]+)")


def reference_environment() -> tuple[str, str, str] | None:
    """(Python version, system, machine) declared by requirements-lock.txt, or None if it has no header."""
    try:
        head = LOCK.read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError):
        return None
    found = _LOCK_HEAD.search(head)
    return (found.group(1), found.group(2), found.group(3)) if found else None


def on_reference_platform() -> bool:
    """True when this run uses the interpreter and platform that produced the shipped results."""
    return reference_environment() == (platform.python_version(), platform.system(), platform.machine())


def require_artefact(relpath: str) -> Path:
    """Path of a generated artefact; fails the test with the command that creates it if missing.
    Every artefact a test needs must be listed in ARTEFACT_SOURCES (KeyError otherwise)."""
    src = ARTEFACT_SOURCES[relpath]
    p = ROOT / relpath
    if not p.exists():
        pytest.fail(f"{relpath} not found: run python {src} (or bash run_all.sh) before the tests")
    return p


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def wards():
    from wardq.data import load_wards
    return load_wards()


@pytest.fixture(scope="session")
def features(wards):
    from wardq.features import build_features
    return build_features(wards)


@pytest.fixture(scope="session")
def target(wards):
    return wards["wqs_2013"].to_numpy(dtype=float)


@pytest.fixture(scope="session")
def metrics_json() -> dict:
    with open(require_artefact("results/metrics.json"), encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="session")
def final_model():
    require_artefact("models/final_model.joblib")
    from wardq.models import load_final_model
    return load_final_model()
