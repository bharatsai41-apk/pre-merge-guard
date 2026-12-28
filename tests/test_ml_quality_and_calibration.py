"""ML quality, probability calibration, utility threshold, and metamorphic tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ALL_FEATURES, CLASSES
from src.features import build_feature_matrix
from src.train_and_eval import (
    compute_multiclass_brier,
    evaluate_policy_utility,
    explain_prediction_contributions,
    predict_calibrated_proba,
)


def _baseline_row() -> dict[str, float]:
    return {
        "churn": 30.0,
        "deleted_to_added_ratio": 0.2,
        "max_single_file_churn": 20.0,
        "file_shannon_entropy": 0.3,
        "cross_package_coupling_count": 0.0,
        "test_to_code_edit_ratio": 1.0,
        "public_api_or_schema_touched": 0.0,
        "concurrency_keyword_delta": 0.0,
        "serialization_or_query_diff_flag": 0.0,
        "error_handling_block_delta": 0.0,
        "lockfile_only_change_flag": 0.0,
        "semver_major_jump_count": 0.0,
        "transitive_dependency_count_delta": 0.0,
        "pinned_vs_floating_version_ratio": 0.95,
        "dockerfile_or_base_image_changed": 0.0,
        "container_layer_or_entrypoint_modified": 0.0,
        "ci_workflow_yaml_modified": 0.0,
        "build_script_or_compiler_flag_changed": 0.0,
        "env_or_config_schema_changed": 0.0,
        "file_rolling_24h_fail_rate": 0.05,
        "file_rolling_7d_fail_rate": 0.05,
        "file_rolling_30d_fail_rate": 0.05,
        "author_overall_fail_rate": 0.05,
        "author_consecutive_failures": 0.0,
        "author_file_familiarity_score": 0.85,
        "consecutive_red_builds_on_branch": 0.0,
        "time_since_last_green_build_hours": 1.0,
        "reviewer_approval_count": 2.0,
        "is_friday_evening_or_late_night": 0.0,
        "branch_commits_behind_main": 0.0,
        "co_change_violation_score": 0.0,
        "pr_commit_burst_rate": 1.0,
        "module_flaky_flip_rate": 0.02,
        "linked_test_avg_duration_sec": 2.0,
        "touched_module_flaky_cluster_density": 0.02,
        "recent_test_flakiness_trend_7d_vs_30d": 0.0,
        "churn_per_touched_file": 30.0,
        "unfamiliar_author_high_churn_risk": 0.15 * np.log1p(30.0),
        "recent_to_baseline_fail_spike": 1.0,
        "unreviewed_high_entropy_risk": 0.0,
        "env_drift_x_no_tests": 0.0,
        "flaky_vs_deterministic_ratio": 0.02 / 0.06,
        "smoothed_repo_dir_fail_rate": 0.12,
        "smoothed_author_ext_fail_rate": 0.10,
        "smoothed_hour_bucket_fail_rate": 0.15,
    }


def test_calibrated_probabilities_valid_simplex(prod_booster, prod_calibrator, prod_hgb, prod_stage2, prod_thresholds, small_df: pd.DataFrame) -> None:
    X = build_feature_matrix(small_df.head(50))[ALL_FEATURES]
    w = float(prod_thresholds.get("blend_weight_lgb", 1.0))
    probs = predict_calibrated_proba(prod_booster, prod_calibrator, X, hgb_model=prod_hgb, blend_weight=w, stage2_booster=prod_stage2)
    assert probs.shape == (50, 4)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_gold_model_beats_trivial_prior_pr_auc(benchmark_data: dict) -> None:
    ev = benchmark_data["synthetic_gold_eval"]["tiered_policy"]
    pass_rate = benchmark_data["dataset_audits"]["synthetic_gold_500"]["class_pct"]["PASS"] / 100.0
    dummy_fail_pr_auc = 1.0 - pass_rate
    assert ev["failure_pr_auc"] > dummy_fail_pr_auc + 0.15


def test_gold_model_beats_prior_brier_score(benchmark_data: dict) -> None:
    ev = benchmark_data["synthetic_gold_eval"]["tiered_policy"]
    pcts = benchmark_data["dataset_audits"]["synthetic_gold_500"]["class_pct"]
    p_vec = np.array([pcts[c] / 100.0 for c in CLASSES])
    prior_brier = float(1.0 - np.sum(p_vec ** 2))
    assert ev["brier_score"] < prior_brier


def test_thresholds_valid_ordering(prod_thresholds: dict) -> None:
    assert 0.0 < prod_thresholds["tau_low"] < prod_thresholds["tau_high"] < 1.0
    assert prod_thresholds["beta"] == 12.0 * prod_thresholds["alpha"]


def test_utility_penalizes_escaped_deterministic_12x() -> None:
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    # All low risk -> routes everything to FAST_TRACK -> escapes deterministic failures
    p_low = np.tile(np.array([0.96, 0.02, 0.01, 0.01]), (8, 1))
    # All high risk -> routes everything to STANDARD -> zero escaped det failures
    p_mid = np.tile(np.array([0.65, 0.25, 0.05, 0.05]), (8, 1))
    m_low = evaluate_policy_utility(y, p_low, tau_low=0.15, tau_high=0.60, alpha=1.0, beta=12.0)
    m_mid = evaluate_policy_utility(y, p_mid, tau_low=0.15, tau_high=0.60, alpha=1.0, beta=12.0)
    assert m_low["escaped_deterministic_failures"] > 0
    assert m_mid["escaped_deterministic_failures"] == 0
    assert m_low["utility"] == m_low["compute_minutes_saved"] - 12.0 * m_low["escaped_deterministic_failures"]


def test_feature_importance_exports_all_45(feature_importance_data: dict) -> None:
    feats = feature_importance_data["features"]
    assert len(feats) == 45
    names = {f["feature"] for f in feats}
    assert names == set(ALL_FEATURES)
    gains = [f["gain"] for f in feats]
    assert gains == sorted(gains, reverse=True)


def test_treeshap_contributions_structure(prod_booster) -> None:
    row = pd.DataFrame([_baseline_row()], columns=ALL_FEATURES)
    factors = explain_prediction_contributions(prod_booster, row, predicted_class_idx=1, top_k=5)
    assert len(factors) == 5
    for f in factors:
        assert f["feature"] in ALL_FEATURES
        assert f["direction"] in {"increases_risk", "reduces_risk"}
        assert np.isfinite(f["contribution"])


def test_metamorphic_churn_increases_deterministic_risk(prod_booster, prod_calibrator, prod_hgb, prod_stage2, prod_thresholds) -> None:
    low = _baseline_row()
    low["churn"] = 10.0
    low["max_single_file_churn"] = 10.0
    low["author_file_familiarity_score"] = 0.35
    low["reviewer_approval_count"] = 1.0
    low["file_rolling_7d_fail_rate"] = 0.14
    high = dict(low)
    high["churn"] = 850.0
    high["max_single_file_churn"] = 500.0
    high["cross_package_coupling_count"] = 3.0
    high["churn_per_touched_file"] = 425.0
    high["unfamiliar_author_high_churn_risk"] = 0.65 * np.log1p(850.0)
    df = pd.DataFrame([low, high], columns=ALL_FEATURES)
    w = float(prod_thresholds.get("blend_weight_lgb", 1.0))
    raw_probs = predict_calibrated_proba(prod_booster, None, df, hgb_model=prod_hgb, blend_weight=w, stage2_booster=prod_stage2)
    cal_probs = predict_calibrated_proba(prod_booster, prod_calibrator, df, hgb_model=prod_hgb, blend_weight=w, stage2_booster=prod_stage2)
    assert raw_probs[1, 1] > raw_probs[0, 1]
    assert cal_probs[1, 1] >= cal_probs[0, 1]


def test_metamorphic_semver_and_docker_increase_env_drift_risk(prod_booster, prod_calibrator, prod_hgb, prod_stage2, prod_thresholds) -> None:
    clean = _baseline_row()
    risky = _baseline_row()
    risky["semver_major_jump_count"] = 3.0
    risky["dockerfile_or_base_image_changed"] = 1.0
    risky["ci_workflow_yaml_modified"] = 1.0
    risky["pinned_vs_floating_version_ratio"] = 0.2
    risky["env_drift_x_no_tests"] = 20.0
    df = pd.DataFrame([clean, risky], columns=ALL_FEATURES)
    w = float(prod_thresholds.get("blend_weight_lgb", 1.0))
    probs = predict_calibrated_proba(prod_booster, prod_calibrator, df, hgb_model=prod_hgb, blend_weight=w, stage2_booster=prod_stage2)
    assert probs[1, 2] > probs[0, 2]


def test_multiclass_brier_perfect_prediction_is_zero() -> None:
    y = np.array([0, 1, 2, 3])
    p = np.eye(4)
    assert compute_multiclass_brier(y, p) == 0.0
