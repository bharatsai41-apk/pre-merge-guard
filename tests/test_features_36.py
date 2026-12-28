"""Unit tests verifying all 36 leak-free feature definitions and edge cases."""

from __future__ import annotations

import numpy as np

from src.config import (
    ALL_FEATURES,
    GROUP_BAYESIAN_ENCODINGS,
    GROUP_CODE_AST,
    GROUP_DEP_ENV,
    GROUP_HISTORY_AUTHOR,
    GROUP_INTERACTIONS,
    GROUP_TEMPORAL_TOPOLOGY,
)
from src.features import LeakFreeFeatureState, compute_single_pr_features


def test_exact_45_feature_counts_by_group() -> None:
    assert len(GROUP_CODE_AST) == 10
    assert len(GROUP_DEP_ENV) == 9
    assert len(GROUP_HISTORY_AUTHOR) == 9
    assert len(GROUP_TEMPORAL_TOPOLOGY) == 8
    assert len(GROUP_INTERACTIONS) == 6
    assert len(GROUP_BAYESIAN_ENCODINGS) == 3
    assert len(ALL_FEATURES) == 45
    assert len(set(ALL_FEATURES)) == 45


def test_compute_single_pr_returns_all_45_finite_floats() -> None:
    feats = compute_single_pr_features({"files_changed": ["src/api/routes.py"], "lines_added": 15, "lines_deleted": 5})
    assert set(feats.keys()) == set(ALL_FEATURES)
    assert all(isinstance(v, float) and np.isfinite(v) for v in feats.values())


def test_bayesian_entity_target_encodings_m10_causal() -> None:
    state = LeakFreeFeatureState()
    pr = {
        "tenant_id": "t1",
        "repo": "org/app",
        "branch": "main",
        "author": "alice",
        "files_changed": ["src/payments/checkout.py"],
        "outcome": "DETERMINISTIC_FAIL",
        "timestamp": "2026-10-01T10:00:00+00:00",
    }
    before = state.compute_features(pr)
    # Cold start prior = (0 + 1) / (0 + 5) = 0.2
    assert abs(before["smoothed_repo_dir_fail_rate"] - 0.2) < 1e-6
    assert abs(before["smoothed_author_ext_fail_rate"] - 0.2) < 1e-6
    assert abs(before["smoothed_hour_bucket_fail_rate"] - 0.2) < 1e-6
    for _ in range(10):
        state.commit_record(pr)
    after = state.compute_features({**pr, "timestamp": "2026-10-02T10:00:00+00:00"})
    assert after["smoothed_repo_dir_fail_rate"] > before["smoothed_repo_dir_fail_rate"] + 0.3
    assert after["smoothed_author_ext_fail_rate"] > before["smoothed_author_ext_fail_rate"] + 0.3
    assert after["smoothed_hour_bucket_fail_rate"] > before["smoothed_hour_bucket_fail_rate"] + 0.3


def test_interaction_features_math() -> None:
    feats = compute_single_pr_features(
        {
            "files_changed": ["Dockerfile", "src/api/schemas.py"],
            "file_additions": {"Dockerfile": 20, "src/api/schemas.py": 20},
            "file_deletions": {"Dockerfile": 10, "src/api/schemas.py": 10},
            "lines_added": 40,
            "lines_deleted": 20,
            "reviewer_approval_count": 0,
        }
    )
    assert abs(feats["churn_per_touched_file"] - 30.0) < 1e-6
    assert feats["unfamiliar_author_high_churn_risk"] > 0.0
    assert feats["recent_to_baseline_fail_spike"] > 0.0
    assert feats["unreviewed_high_entropy_risk"] == feats["file_shannon_entropy"]
    assert feats["env_drift_x_no_tests"] > 0.0
    assert feats["flaky_vs_deterministic_ratio"] >= 0.0


def test_churn_and_deleted_ratio_math() -> None:
    feats = compute_single_pr_features(
        {
            "files_changed": ["src/a/x.py", "src/a/y.py"],
            "file_additions": {"src/a/x.py": 20, "src/a/y.py": 10},
            "file_deletions": {"src/a/x.py": 10, "src/a/y.py": 5},
            "lines_added": 30,
            "lines_deleted": 15,
        }
    )
    assert feats["churn"] == 45.0
    assert abs(feats["deleted_to_added_ratio"] - (15.0 / 31.0)) < 1e-6
    assert feats["max_single_file_churn"] == 30.0


def test_shannon_entropy_bounds() -> None:
    single = compute_single_pr_features({"files_changed": ["src/a/x.py"], "file_additions": {"src/a/x.py": 50}})
    balanced = compute_single_pr_features(
        {
            "files_changed": ["src/a/x.py", "src/a/y.py", "src/a/z.py"],
            "file_additions": {"src/a/x.py": 20, "src/a/y.py": 20, "src/a/z.py": 20},
        }
    )
    assert single["file_shannon_entropy"] == 0.0
    assert abs(balanced["file_shannon_entropy"] - 1.0) < 1e-6


def test_lockfile_only_change_flag() -> None:
    only_lock = compute_single_pr_features({"files_changed": ["poetry.lock"]})
    mixed = compute_single_pr_features({"files_changed": ["poetry.lock", "src/api/routes.py"]})
    assert only_lock["lockfile_only_change_flag"] == 1.0
    assert mixed["lockfile_only_change_flag"] == 0.0


def test_dockerfile_and_ci_workflow_flags() -> None:
    feats = compute_single_pr_features(
        {"files_changed": ["Dockerfile", ".github/workflows/ci.yml", "config/settings.yaml"]}
    )
    assert feats["dockerfile_or_base_image_changed"] == 1.0
    assert feats["container_layer_or_entrypoint_modified"] == 1.0
    assert feats["ci_workflow_yaml_modified"] == 1.0
    assert feats["env_or_config_schema_changed"] == 1.0


def test_cross_package_and_test_ratio() -> None:
    feats = compute_single_pr_features(
        {"files_changed": ["src/auth/tokens.py", "src/payments/checkout.py", "tests/auth/test_tokens.py"]}
    )
    assert feats["cross_package_coupling_count"] == 1.0
    assert abs(feats["test_to_code_edit_ratio"] - 0.5) < 1e-6


def test_friday_evening_and_late_night_detection() -> None:
    # 2026-10-02 is a Friday
    fri_evening = compute_single_pr_features({"timestamp": "2026-10-02T19:30:00+00:00"})
    tue_morning = compute_single_pr_features({"timestamp": "2026-10-06T10:30:00+00:00"})
    late_night = compute_single_pr_features({"timestamp": "2026-10-06T23:15:00+00:00"})
    assert fri_evening["is_friday_evening_or_late_night"] == 1.0
    assert tue_morning["is_friday_evening_or_late_night"] == 0.0
    assert late_night["is_friday_evening_or_late_night"] == 1.0


def test_rolling_history_and_familiarity_update_after_commit() -> None:
    state = LeakFreeFeatureState()
    base = {
        "tenant_id": "t1",
        "repo": "org/app",
        "branch": "main",
        "author": "alice",
        "files_changed": ["src/db/models.py"],
        "outcome": "DETERMINISTIC_FAIL",
        "timestamp": "2026-09-01T10:00:00+00:00",
    }
    before = state.compute_features(base)
    state.commit_record(base)
    later = dict(base, timestamp="2026-09-01T12:00:00+00:00")
    after = state.compute_features(later)
    assert after["author_consecutive_failures"] == before["author_consecutive_failures"] + 1.0
    assert after["consecutive_red_builds_on_branch"] == before["consecutive_red_builds_on_branch"] + 1.0
    assert after["author_file_familiarity_score"] > before["author_file_familiarity_score"]
    assert after["file_rolling_24h_fail_rate"] > before["file_rolling_24h_fail_rate"]


def test_co_change_violation_detected_from_prior_builds() -> None:
    state = LeakFreeFeatureState()
    for d in range(1, 8):
        state.commit_record(
            {
                "tenant_id": "t1",
                "repo": "org/app",
                "branch": "main",
                "author": "bob",
                "files_changed": ["src/db/models.py", "src/db/migrations.py"],
                "outcome": "PASS",
                "timestamp": f"2026-09-0{d}T10:00:00+00:00",
            }
        )
    # Editing only one partner should trigger co-change violation
    viol = state.compute_features(
        {
            "tenant_id": "t1",
            "repo": "org/app",
            "branch": "main",
            "author": "bob",
            "files_changed": ["src/db/models.py"],
            "timestamp": "2026-09-10T10:00:00+00:00",
        }
    )
    ok = state.compute_features(
        {
            "tenant_id": "t1",
            "repo": "org/app",
            "branch": "main",
            "author": "bob",
            "files_changed": ["src/db/models.py", "src/db/migrations.py"],
            "timestamp": "2026-09-10T10:00:00+00:00",
        }
    )
    assert viol["co_change_violation_score"] >= 0.9
    assert ok["co_change_violation_score"] == 0.0


def test_empty_cold_start_pr_has_zero_nans() -> None:
    feats = compute_single_pr_features({})
    assert len(feats) == 45
    assert all(np.isfinite(v) for v in feats.values())
