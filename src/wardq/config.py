"""
Project-wide constants and paths.

Every path in the project is derived from ``ROOT`` (the repository root, two levels above this
file), so the code runs from any checkout location and on any operating system. Nothing here has
side effects: directories are created by the scripts that write into them (``ensure_dir``).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

# --------------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DATA_RAW = DATA / "raw"
DATA_REF = DATA / "reference"
DATA_PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"
MODELS = ROOT / "models"
FIGURES = RESULTS / "figures"

RAW_DATASET = DATA_RAW / "cleaned_dataset.csv"
GEOJSON = DATA_RAW / "BBMP_oldWards.geojson"
DATABOOK = DATA_REF / "wqs2013_databook_categories.csv"
ZONE_LOOKUP = DATA_REF / "ward_zone_lookup.csv"
WARD_FEATURES = DATA_PROCESSED / "ward_features.csv"
FEATURE_NAMES = DATA_PROCESSED / "feature_names.txt"
FINAL_MODEL_PATH = MODELS / "final_model.joblib"
MODEL_CARD_PATH = MODELS / "model_card.json"
METRICS_PATH = RESULTS / "metrics.json"

# --------------------------------------------------------------------------------------------------
# Analysis constants (pre-declared; never tuned on the results)
# --------------------------------------------------------------------------------------------------
SEED = 2026
N_SPLITS = 5            # outer K of the repeated K-fold cross-validation
N_REPEATS = 10          # repeats of the outer K-fold
N_BOOT = 2000           # ward-bootstrap resamples for confidence intervals
PI_LEVEL = 0.80         # nominal coverage of the CV+ prediction intervals
TAU = 0.10              # materiality threshold for a domain deficit (WQS points)
STABILITY = 0.80        # share of CV repeats in which a deficit must recur
# Minimum size of a listed indicator: its mean out-of-fold contribution must be <= -TAU_INDICATOR
# (WQS points). Added after review (not in the original specification) so that indicators of
# negligible size are not presented as findings; set to a tenth of TAU.
TAU_INDICATOR = 0.01
N_JOBS = 3              # maximum number of worker processes (shared machine)

N_WARDS = 198
ZONES = ("Bommanahalli", "Dasarahalli", "East", "Mahadevapura", "Rajarajeshwari", "South", "West",
         "Yelahanka")
# Zones of the municipalities merged into BBMP in 2007 ("outer"); East, South and West are the core.
OUTER_ZONES = ("Bommanahalli", "Dasarahalli", "Mahadevapura", "Rajarajeshwari", "Yelahanka")
# Vidhana Soudha (administrative centre of Bengaluru), (lat, lon)
CENTRE = (12.9791, 77.5913)

TARGET = "wqs_2013"
COMPONENTS = ("water_2013", "environment_2013", "sanitation_2013", "mobility_2013", "amenities_2013")

# Environment variables that pin BLAS/OpenMP to one thread (deterministic, no oversubscription).
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def limit_threads() -> None:
    """Pin numerical libraries to one thread. Call before heavy work (scripts call it at start-up)."""
    for var in THREAD_ENV_VARS:
        os.environ[var] = "1"
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def rel(path: Path) -> str:
    """Path relative to the project root with forward slashes (for messages and JSON outputs);
    paths outside the project are returned as given."""
    p = Path(path).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(path)


def sha256_of(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(paths) -> dict[str, str]:
    """{path relative to the root: SHA-256} of the code and data files a result was produced from.
    Scripts store it in their JSON output; tests/test_reproducibility.py recomputes it, so a result
    that is stale relative to the current code or data is detected."""
    out = {}
    for p in paths:
        p = Path(p)
        if not p.is_file():
            raise FileNotFoundError(f"fingerprint: {rel(p)} not found")
        out[rel(p)] = sha256_of(p)
    return dict(sorted(out.items()))


def wardq_sources(*modules: str) -> list[Path]:
    """Paths of src/wardq/<module>.py (always including config.py) for ``fingerprint``."""
    names = dict.fromkeys(("config",) + modules)
    return [ROOT / "src" / "wardq" / f"{m}.py" for m in names]
