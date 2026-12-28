"""Stress slice tests: S1 Cold-Start, S2 Flaky Storm, S3 Silent Dependency Bumps & Ablation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ALL_FEATURES
from src.features import LeakFreeFeatureState
from src.train_and_eval import predict_calibrated_proba


def _base_feats() -> dict[str, float]:
    return {name: 0.0 for name in ALL_FEATURES} | {
        "churn": 40.0,
        "pinned_vs_floating_version_ratio": 0.9,
        "reviewer_approval_count": 1.0,
        "pr_commit_burst_rate": 1.0,
        "linked_test_avg_duration_sec": 2.5,
        "author_file_familiarity_score": 0.5,
    }


def test_s1_cold_start_onboarding_zero_nans_and_valid_probs(prod_booster, prod_calibrator) -> None:
    state = LeakFreeFeatureState()
    unseen_pr = {
        "tenant_id": "brand-new-org",
        "repo": "new-org/new-service",
        "branch": "feat/first-pr",
        "author": "first-time-contributor",
        "files_changed": ["src/newpkg/handler.py"],
        "lines_added": 25,
        "lines_deleted": 5,
    }
    feats = state.compute_features(unseen_pr)
    row = pd.DataFrame([[feats[k] for k in ALL_FEATURES]], columns=ALL_FEATURES)
    assert not row.isna().any().any()
    probs = predict_calibrated_proba(prod_booster, prod_calibrator, row)
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_s2_flaky_storm_increases_flaky_probability(prod_booster, prod_calibrator, prod_hgb, prod_stage2, prod_thresholds) -> None:
    calm = _base_feats()
    calm["module_flaky_flip_rate"] = 0.01
    calm["touched_module_flaky_cluster_density"] = 0.01
    storm = _base_feats()
    storm["module_flaky_flip_rate"] = 0.75
    storm["touched_module_flaky_cluster_density"] = 0.55
    storm["recent_test_flakiness_trend_7d_vs_30d"] = 0.35
    storm["concurrency_keyword_delta"] = 4.0
    w = float(prod_thresholds.get("blend_weight_lgb", 1.0))
    probs = predict_calibrated_proba(prod_booster, prod_calibrator, pd.DataFrame([calm, storm], columns=ALL_FEATURES), hgb_model=prod_hgb, blend_weight=w, stage2_booster=prod_stage2)
    assert probs[1, 3] > probs[0, 3]


def test_s3_silent_dependency_bump_increases_env_drift_prob(prod_booster, prod_calibrator, prod_hgb, prod_stage2, prod_thresholds) -> None:
    normal = _base_feats()
    bump = _base_feats()
    bump["lockfile_only_change_flag"] = 1.0
    bump["semver_major_jump_count"] = 2.0
    bump["transitive_dependency_count_delta"] = 35.0
    bump["pinned_vs_floating_version_ratio"] = 0.25
    bump["env_or_config_schema_changed"] = 1.0
    bump["env_drift_x_no_tests"] = 10.0
    w = float(prod_thresholds.get("blend_weight_lgb", 1.0))
    probs = predict_calibrated_proba(prod_booster, prod_calibrator, pd.DataFrame([normal, bump], columns=ALL_FEATURES), hgb_model=prod_hgb, blend_weight=w, stage2_booster=prod_stage2)
    assert probs[1, 2] > probs[0, 2]


def test_extreme_feature_values_produce_finite_probs(prod_booster, prod_calibrator) -> None:
    extreme = _base_feats()
    extreme["churn"] = 50000.0
    extreme["error_handling_block_delta"] = -50.0
    extreme["transitive_dependency_count_delta"] = 500.0
    extreme["time_since_last_green_build_hours"] = 9999.0
    probs = predict_calibrated_proba(prod_booster, prod_calibrator, pd.DataFrame([extreme], columns=ALL_FEATURES))
    assert np.all(np.isfinite(probs))
    assert abs(float(probs.sum()) - 1.0) < 1e-5


def test_benchmark_contains_all_three_stress_slices(benchmark_data: dict) -> None:
    stress = benchmark_data["stress_slices"]
    for key in ("S1_cold_start_onboarding", "S2_flaky_test_storm_30pct", "S3_silent_dependency_bumps"):
        assert key in stress
    assert stress["S1_cold_start_onboarding"]["nan_count"] == 0


def test_ablation_full_45_outperforms_code_diff_only(benchmark_data: dict) -> None:
    ab = benchmark_data["ablation_4_group"]
    assert ab["D_full_45_parameters"]["failure_pr_auc"] > ab["A_code_diff_only"]["failure_pr_auc"]
    assert ab["D_full_45_parameters"]["feature_count"] == 45
    assert ab["A_code_diff_only"]["feature_count"] == 10
    assert ab["B_history_familiarity_only"]["feature_count"] == 9
    assert ab["C_code_plus_history"]["feature_count"] == 19
