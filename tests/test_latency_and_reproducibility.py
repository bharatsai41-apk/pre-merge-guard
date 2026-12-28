"""Latency (<15 ms features, <30 ms inference), reproducibility & repo completeness tests."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api import app, runtime
from src.config import BASE_DIR, CLASSES, DETAILED_REPORT_MD_PATH, MODEL_PATH, REAL_GITHUB_CSV_PATH, SYNTHETIC_CSV_PATH
from src.data_generator import generate_synthetic_builds
from src.features import LeakFreeFeatureState, compute_single_pr_features
from src.saas_store import DEMO_API_KEY, SaaSStore


def test_single_pr_36_feature_computation_under_15ms() -> None:
    state = LeakFreeFeatureState()
    payload = {
        "tenant_id": "demo-workspace",
        "repo": "demo-org/payments-api",
        "branch": "feat/perf",
        "author": "alice",
        "files_changed": ["src/payments/checkout.py", "src/api/schemas.py", "tests/payments/test_checkout.py"],
        "lines_added": 45,
        "lines_deleted": 12,
    }
    # Warm-up
    compute_single_pr_features(payload, state=state)
    timings = []
    for _ in range(30):
        t0 = time.perf_counter()
        compute_single_pr_features(payload, state=state)
        timings.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(timings))
    assert median_ms < 15.0, f"Feature extraction median latency too high: {median_ms:.2f} ms"


def test_end_to_end_predict_latency_under_30ms(tmp_path: Path) -> None:
    runtime.store = SaaSStore(db_path=tmp_path / "lat.db", redis_url="", seed_demo=True)
    if not runtime.loaded:
        runtime.load()
    client = TestClient(app)
    payload = {
        "repo": "demo-org/payments-api",
        "branch": "feat/latency",
        "author": "alice",
        "files_changed": ["src/auth/tokens.py", "tests/auth/test_tokens.py"],
        "lines_added": 30,
        "lines_deleted": 8,
    }
    # Warm-up
    client.post("/predict", headers={"X-API-Key": DEMO_API_KEY}, json=payload)

    reported_latencies = []
    for _ in range(20):
        resp = client.post("/predict", headers={"X-API-Key": DEMO_API_KEY}, json=payload)
        assert resp.status_code == 200
        reported_latencies.append(float(resp.json()["latency_ms"]))
    p50 = float(np.median(reported_latencies))
    assert p50 < 30.0, f"End-to-end /predict p50 latency too high: {p50:.2f} ms"


def test_synthetic_generator_seed_42_reproducibility(tmp_path: Path) -> None:
    df1 = generate_synthetic_builds(n_rows=120, seed=42, output_path=tmp_path / "a.csv")
    df2 = generate_synthetic_builds(n_rows=120, seed=42, output_path=tmp_path / "b.csv")
    pd.testing.assert_frame_equal(df1, df2)


def test_synthetic_dataset_scale_and_all_four_classes(syn_df: pd.DataFrame) -> None:
    assert len(syn_df) >= 15000
    assert set(CLASSES).issubset(set(syn_df["outcome"].unique()))


def test_real_dataset_file_exists_and_non_empty() -> None:
    assert REAL_GITHUB_CSV_PATH.exists()
    df = pd.read_csv(REAL_GITHUB_CSV_PATH)
    assert len(df) >= 100
    assert "data_source" in df.columns


def test_deterministic_repeated_predictions(tmp_path: Path) -> None:
    runtime.store = SaaSStore(db_path=tmp_path / "det.db", redis_url="", seed_demo=True)
    if not runtime.loaded:
        runtime.load()
    client = TestClient(app)
    payload = {
        "repo": "demo-org/payments-api",
        "branch": "main",
        "author": "alice",
        "timestamp": "2026-12-01T12:00:00+00:00",
        "files_changed": ["src/api/routes.py"],
        "lines_added": 22,
        "lines_deleted": 4,
    }
    r1 = client.post("/predict", headers={"X-API-Key": DEMO_API_KEY}, json=payload).json()
    r2 = client.post("/predict", headers={"X-API-Key": DEMO_API_KEY}, json=payload).json()
    assert r1["outcome_probabilities"] == r2["outcome_probabilities"]
    assert r1["routing_tier"] == r2["routing_tier"]


def test_required_project_deliverables_exist() -> None:
    expected = [
        BASE_DIR / ".github/workflows/pre_merge_gate.yml",
        BASE_DIR / "Dockerfile",
        BASE_DIR / "docker-compose.yml",
        BASE_DIR / "requirements.txt",
        BASE_DIR / "Makefile",
        BASE_DIR / "README.md",
        BASE_DIR / "static/index.html",
        MODEL_PATH,
        SYNTHETIC_CSV_PATH,
        DETAILED_REPORT_MD_PATH,
    ]
    for path in expected:
        assert path.exists(), f"Missing required deliverable: {path}"
