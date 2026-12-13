"""
wardq -- Bengaluru ward quality: predicting and explaining the Janaagraha Ward Quality Score 2013
of the 198 BBMP wards (2009-2022 delimitation) from census and municipal data.

Modules
  config       paths (relative to the repository root) and pre-declared constants
  data         the 198-ward table with the official target and verified metadata
  features     documented, target-free feature rules (checked against the feature dictionary)
  models       model zoo (tuning nested inside every estimator) and the final-model loader
  validation   repeated K-fold / leave-one-zone-out CV, metrics, corrected t-test
  uncertainty  CV+ conformal prediction intervals (nested inside the outer CV)
  explain      out-of-fold linear contributions and ward diagnostics
  transformers in-fold feature filters (ablation only)
  augmentation re-implementation of the earlier draft's augmentation (leakage demonstration only)

Submodules are imported explicitly (``from wardq import data``); importing the package itself is
cheap and has no side effects.
"""
__version__ = "1.0.0"
