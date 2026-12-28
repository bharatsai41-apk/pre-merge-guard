"""Shared pytest fixtures for ABH26-CLD-G17 verification suite."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
import pytest

from src.config import (
    BENCHMARK_RESULTS_PATH,
    CALIBRATOR_PATH,
    FEATURE_IMPORTANCE_PATH,
    HGB_MODEL_PATH,
    MODEL_PATH,
    STAGE1_HGB_PATH,
    STAGE1_MODEL_PATH,
    STAGE2_MODEL_PATH,
    SYNTHETIC_CSV_PATH,
    THRESHOLDS_PATH,
)
from src.data_generator import generate_synthetic_builds


@pytest.fixture(scope="session")
def small_df() -> pd.DataFrame:
    """Deterministic 400-row dataset for fast unit/leakage tests."""
    return generate_synthetic_builds(n_rows=400, seed=123, output_path=Path("data/_pytest_small.csv"))


@pytest.fixture(scope="session")
def syn_df() -> pd.DataFrame:
    """Production synthetic dataset (16,000+ rows)."""
    if not SYNTHETIC_CSV_PATH.exists():
        return generate_synthetic_builds(n_rows=16000, seed=42, output_path=SYNTHETIC_CSV_PATH)
    return pd.read_csv(SYNTHETIC_CSV_PATH)


@pytest.fixture(scope="session")
def prod_booster() -> lgb.Booster:
    path = STAGE1_MODEL_PATH if STAGE1_MODEL_PATH.exists() else MODEL_PATH
    assert path.exists(), f"Missing trained model artifact: {path}"
    return lgb.Booster(model_file=str(path))


@pytest.fixture(scope="session")
def prod_stage2():
    return lgb.Booster(model_file=str(STAGE2_MODEL_PATH)) if STAGE2_MODEL_PATH.exists() else None


@pytest.fixture(scope="session")
def prod_calibrator():
    return joblib.load(CALIBRATOR_PATH) if CALIBRATOR_PATH.exists() else None


@pytest.fixture(scope="session")
def prod_hgb():
    path = STAGE1_HGB_PATH if STAGE1_HGB_PATH.exists() else HGB_MODEL_PATH
    return joblib.load(path) if path.exists() else None


@pytest.fixture(scope="session")
def prod_thresholds() -> dict:
    assert THRESHOLDS_PATH.exists(), f"Missing thresholds artifact: {THRESHOLDS_PATH}"
    return json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def feature_importance_data() -> dict:
    assert FEATURE_IMPORTANCE_PATH.exists(), f"Missing feature importance artifact: {FEATURE_IMPORTANCE_PATH}"
    return json.loads(FEATURE_IMPORTANCE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def benchmark_data() -> dict:
    assert BENCHMARK_RESULTS_PATH.exists(), f"Missing benchmark report: {BENCHMARK_RESULTS_PATH}"
    return json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
