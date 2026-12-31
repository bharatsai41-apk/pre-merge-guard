"""Central configuration, unified schema, and 45-parameter feature definitions."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
LOGS_DIR = BASE_DIR / "logs"
REPORTS_DIR = BASE_DIR / "reports"
STATIC_DIR = BASE_DIR / "static"

SYNTHETIC_CSV_PATH = DATA_DIR / "synthetic_builds.csv"
REAL_GITHUB_CSV_PATH = DATA_DIR / "real_github_builds.csv"


def _resolve_default_db_path() -> Path:
    """Prefer explicit PREMERGE_DB_PATH or writable persistent volume (/data or /var/data)."""
    explicit = os.getenv("PREMERGE_DB_PATH", "").strip()
    if explicit:
        return Path(explicit)
    for persistent_dir in (Path("/data"), Path("/var/data")):
        try:
            if persistent_dir.is_dir() and os.access(persistent_dir, os.W_OK):
                return persistent_dir / "saas.db"
        except OSError:
            continue
    return DATA_DIR / "saas.db"


SAAS_DB_PATH = _resolve_default_db_path()
DEFAULT_PUBLIC_URL = os.getenv("PUBLIC_BASE_URL", "https://pre-merge-guard.onrender.com").strip().rstrip("/")

MODEL_PATH = ARTIFACTS_DIR / "model.txt"
STAGE1_MODEL_PATH = ARTIFACTS_DIR / "stage1_lgb.txt"
STAGE1_HGB_PATH = ARTIFACTS_DIR / "stage1_hgb.joblib"
STAGE2_MODEL_PATH = ARTIFACTS_DIR / "stage2_lgb.txt"
CALIBRATOR_PATH = ARTIFACTS_DIR / "calibrator.joblib"
THRESHOLDS_PATH = ARTIFACTS_DIR / "thresholds.json"

MODEL_REAL_PATH = ARTIFACTS_DIR / "model_real.txt"
STAGE1_MODEL_REAL_PATH = ARTIFACTS_DIR / "stage1_lgb_real.txt"
STAGE1_HGB_REAL_PATH = ARTIFACTS_DIR / "stage1_hgb_real.joblib"
STAGE2_MODEL_REAL_PATH = ARTIFACTS_DIR / "stage2_lgb_real.txt"
CALIBRATOR_REAL_PATH = ARTIFACTS_DIR / "calibrator_real.joblib"
THRESHOLDS_REAL_PATH = ARTIFACTS_DIR / "thresholds_real.json"

FEATURE_IMPORTANCE_PATH = ARTIFACTS_DIR / "feature_importance.json"
TRAINING_LOG_PATH = LOGS_DIR / "training_and_eval.log"

BENCHMARK_RESULTS_PATH = REPORTS_DIR / "benchmark_results.json"
SUMMARY_MD_PATH = REPORTS_DIR / "summary.md"
DETAILED_REPORT_MD_PATH = REPORTS_DIR / "detailed_ml_report.md"

RANDOM_SEED = 42

CLASSES: list[str] = [
    "PASS",
    "DETERMINISTIC_FAIL",
    "ENV_DRIFT_FAIL",
    "FLAKY_FAIL",
]
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(CLASSES)}

GROUP_CODE_AST: list[str] = [
    "churn",
    "deleted_to_added_ratio",
    "max_single_file_churn",
    "file_shannon_entropy",
    "cross_package_coupling_count",
    "test_to_code_edit_ratio",
    "public_api_or_schema_touched",
    "concurrency_keyword_delta",
    "serialization_or_query_diff_flag",
    "error_handling_block_delta",
]

GROUP_DEP_ENV: list[str] = [
    "lockfile_only_change_flag",
    "semver_major_jump_count",
    "transitive_dependency_count_delta",
    "pinned_vs_floating_version_ratio",
    "dockerfile_or_base_image_changed",
    "container_layer_or_entrypoint_modified",
    "ci_workflow_yaml_modified",
    "build_script_or_compiler_flag_changed",
    "env_or_config_schema_changed",
]

GROUP_HISTORY_AUTHOR: list[str] = [
    "file_rolling_24h_fail_rate",
    "file_rolling_7d_fail_rate",
    "file_rolling_30d_fail_rate",
    "author_overall_fail_rate",
    "author_consecutive_failures",
    "author_file_familiarity_score",
    "consecutive_red_builds_on_branch",
    "time_since_last_green_build_hours",
    "reviewer_approval_count",
]

GROUP_TEMPORAL_TOPOLOGY: list[str] = [
    "is_friday_evening_or_late_night",
    "branch_commits_behind_main",
    "co_change_violation_score",
    "pr_commit_burst_rate",
    "module_flaky_flip_rate",
    "linked_test_avg_duration_sec",
    "touched_module_flaky_cluster_density",
    "recent_test_flakiness_trend_7d_vs_30d",
]

GROUP_INTERACTIONS: list[str] = [
    "churn_per_touched_file",
    "unfamiliar_author_high_churn_risk",
    "recent_to_baseline_fail_spike",
    "unreviewed_high_entropy_risk",
    "env_drift_x_no_tests",
    "flaky_vs_deterministic_ratio",
]

GROUP_BAYESIAN_ENCODINGS: list[str] = [
    "smoothed_repo_dir_fail_rate",
    "smoothed_author_ext_fail_rate",
    "smoothed_hour_bucket_fail_rate",
]

ALL_FEATURES: list[str] = (
    GROUP_CODE_AST
    + GROUP_DEP_ENV
    + GROUP_HISTORY_AUTHOR
    + GROUP_TEMPORAL_TOPOLOGY
    + GROUP_INTERACTIONS
    + GROUP_BAYESIAN_ENCODINGS
)

FEATURE_GROUPS: dict[str, list[str]] = {
    "code_ast": GROUP_CODE_AST,
    "dep_env": GROUP_DEP_ENV,
    "history_author": GROUP_HISTORY_AUTHOR,
    "temporal_topology": GROUP_TEMPORAL_TOPOLOGY,
    "interactions": GROUP_INTERACTIONS,
    "bayesian_encodings": GROUP_BAYESIAN_ENCODINGS,
}

# Precomputed ablation subsets matching benchmark specification
ABLATION_GROUPS: dict[str, list[str]] = {
    "A_code_diff_only": list(GROUP_CODE_AST),
    "B_history_familiarity_only": list(GROUP_HISTORY_AUTHOR),
    "C_code_plus_history": list(GROUP_CODE_AST + GROUP_HISTORY_AUTHOR),
    "D_full_45_parameters": list(ALL_FEATURES),
}

# Secondary ensemble model paths
HGB_MODEL_PATH = ARTIFACTS_DIR / "hgb_model.joblib"
HGB_MODEL_REAL_PATH = ARTIFACTS_DIR / "hgb_model_real.joblib"

# Default compute economics (minutes) for utility optimization
AVG_FULL_SUITE_MINUTES = 18.0
FAST_TRACK_MINUTES = 3.5
FAIL_FAST_TIA_MINUTES = 4.5
UTILITY_ALPHA = 1.0
UTILITY_BETA = 12.0  # Recall-constrained penalty: beta = 12 * alpha


def ensure_dirs() -> None:
    """Create all project runtime directories if they do not exist."""
    for d in (DATA_DIR, RAW_DATA_DIR, ARTIFACTS_DIR, LOGS_DIR, REPORTS_DIR, STATIC_DIR):
        d.mkdir(parents=True, exist_ok=True)


assert len(ALL_FEATURES) == 45, f"Expected 45 features, got {len(ALL_FEATURES)}"
assert len(set(ALL_FEATURES)) == 45, "Duplicate feature names detected"
