"""Anti-leakage & chronological split verification tests."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import ALL_FEATURES
from src.features import LeakFreeFeatureState, build_feature_matrix, parse_timestamp_utc
from src.recommender import TestImpactRecommender
from src.train_and_eval import chronological_split


def test_chronological_split_strict_boundaries(small_df: pd.DataFrame) -> None:
    tr, va, te, meta = chronological_split(small_df)
    assert len(tr) + len(va) + len(te) == len(small_df)
    assert parse_timestamp_utc(meta["train_end"]) <= parse_timestamp_utc(meta["val_start"])
    assert parse_timestamp_utc(meta["val_end"]) <= parse_timestamp_utc(meta["test_start"])


def test_chronological_split_proportions(small_df: pd.DataFrame) -> None:
    tr, va, te, _ = chronological_split(small_df)
    n = len(small_df)
    assert abs(len(tr) / n - 0.70) < 0.02
    assert abs(len(va) / n - 0.15) < 0.02
    assert abs(len(te) / n - 0.15) < 0.02


def test_future_label_perturbation_zero_leakage(small_df: pd.DataFrame) -> None:
    """Flipping ALL labels in the second half must produce bit-identical features in the first half."""
    cutoff = len(small_df) // 2
    base_feats = build_feature_matrix(small_df)

    mutated = small_df.copy()
    mutated.loc[cutoff:, "outcome"] = "DETERMINISTIC_FAIL"
    mut_feats = build_feature_matrix(mutated)

    pd.testing.assert_frame_equal(
        base_feats.iloc[:cutoff][ALL_FEATURES],
        mut_feats.iloc[:cutoff][ALL_FEATURES],
        rtol=0.0,
        atol=0.0,
    )


def test_appending_future_builds_does_not_alter_past_features(small_df: pd.DataFrame) -> None:
    prefix = small_df.iloc[:150].copy()
    feats_prefix = build_feature_matrix(prefix)
    feats_full = build_feature_matrix(small_df)

    pd.testing.assert_frame_equal(
        feats_prefix[ALL_FEATURES],
        feats_full.iloc[:150][ALL_FEATURES],
        rtol=0.0,
        atol=0.0,
    )


def test_same_timestamp_builds_cannot_leak_into_each_other() -> None:
    """Two simultaneous builds at timestamp T must NOT see each other's outcomes."""
    rows = [
        {
            "tenant_id": "t1",
            "repo": "org/repo",
            "branch": "main",
            "author": "alice",
            "timestamp": "2026-09-01T12:00:00+00:00",
            "outcome": "DETERMINISTIC_FAIL",
            "files_changed": json.dumps(["src/auth/tokens.py"]),
            "lines_added": 10,
            "lines_deleted": 2,
        },
        {
            "tenant_id": "t1",
            "repo": "org/repo",
            "branch": "main",
            "author": "alice",
            "timestamp": "2026-09-01T12:00:00+00:00",
            "outcome": "PASS",
            "files_changed": json.dumps(["src/auth/tokens.py"]),
            "lines_added": 12,
            "lines_deleted": 3,
        },
    ]
    df = pd.DataFrame(rows)
    feats = build_feature_matrix(df)
    assert feats.loc[0, "author_consecutive_failures"] == 0.0
    assert feats.loc[1, "author_consecutive_failures"] == 0.0
    assert feats.loc[0, "consecutive_red_builds_on_branch"] == 0.0
    assert feats.loc[1, "consecutive_red_builds_on_branch"] == 0.0


def test_unsorted_input_produces_same_chronological_features(small_df: pd.DataFrame) -> None:
    shuffled = small_df.sample(frac=1.0, random_state=7).copy()
    feats_sorted = build_feature_matrix(small_df)
    feats_shuffled = build_feature_matrix(shuffled)
    # Re-align by original index order
    realigned = feats_shuffled.copy()
    realigned["_orig"] = shuffled.index.values
    realigned = realigned.sort_values("_orig").drop(columns=["_orig"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(feats_sorted, realigned, rtol=1e-12, atol=1e-12)


def test_tia_recommender_ignores_future_co_failures() -> None:
    rec = TestImpactRecommender()
    rec.record_build(
        tenant_id="t1",
        files_changed=["src/payments/checkout.py"],
        failing_test_ids=["tests/secret/test_future_only.py::test_x"],
        timestamp="2026-12-01T00:00:00+00:00",
        outcome="DETERMINISTIC_FAIL",
    )
    recs = rec.recommend(
        tenant_id="t1",
        files_changed=["src/payments/checkout.py"],
        reference_timestamp="2026-10-01T00:00:00+00:00",
        top_k=10,
    )
    assert "tests/secret/test_future_only.py::test_x" not in recs


def test_window_stats_ignores_current_timestamp_entry() -> None:
    state = LeakFreeFeatureState()
    rec = {
        "tenant_id": "t1",
        "repo": "r1",
        "branch": "main",
        "author": "bob",
        "timestamp": "2026-08-10T10:00:00+00:00",
        "outcome": "DETERMINISTIC_FAIL",
        "files_changed": ["src/api/routes.py"],
        "lines_added": 20,
        "lines_deleted": 5,
    }
    state.commit_record(rec)
    # Query at EXACT same timestamp -> should not see the committed build in rolling windows
    t_epoch = parse_timestamp_utc(rec["timestamp"]).timestamp()
    entries = state.file_history[("t1", "r1", "src/api/routes.py")]
    total, fails, flaky = state._window_stats(entries, t_epoch, 86400.0)
    assert total == 0 and fails == 0 and flaky == 0


def test_benchmark_audit_marks_zero_leakage(benchmark_data: dict) -> None:
    for key, audit in benchmark_data["dataset_audits"].items():
        assert audit["zero_leakage_verified"] is True, f"Leakage audit failed for {key}"
