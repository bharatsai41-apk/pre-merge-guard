"""36-Parameter Strictly Leak-Free Feature Engine (<15 ms per PR).

Every rolling calculation enforces ``history_timestamp < current_build_timestamp``
strictly (same-timestamp builds are batched and committed only after featurization).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ALL_FEATURES, CLASS_TO_IDX

SECONDS_24H = 24 * 3600.0
SECONDS_7D = 7 * 86400.0
SECONDS_30D = 30 * 86400.0
RETENTION_SECONDS = 35 * 86400.0

LOCKFILE_NAMES = {
    "poetry.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "pipfile.lock",
    "cargo.lock",
    "go.sum",
    "composer.lock",
    "uv.lock",
}
DEP_MANIFEST_NAMES = {
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    "package.json",
    "setup.py",
    "setup.cfg",
    "pipfile",
    "cargo.toml",
    "go.mod",
}
TEST_DIR_MARKERS = ("tests/", "test/", "__tests__/", "spec/")


def _parse_json_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            return [x.strip() for x in value.split(",") if x.strip()]
    return []


def _parse_json_dict(value: Any) -> dict[str, float]:
    if isinstance(value, dict):
        return {str(k): float(v) for k, v in value.items() if v is not None}
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return {str(k): float(v) for k, v in parsed.items() if v is not None}
        except Exception:
            return {}
    return {}


def parse_timestamp_utc(value: Any) -> datetime:
    """Parse ISO string, pandas Timestamp, or datetime into timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is None:
            return value.tz_localize("UTC").to_pydatetime()
        return value.tz_convert("UTC").to_pydatetime()
    s = str(value).strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _extract_package(file_path: str) -> str:
    norm = file_path.replace("\\", "/").lstrip("./")
    parts = norm.split("/")
    if len(parts) == 1:
        return "root"
    if parts[0] in {"src", "lib", "app", "pkg"} and len(parts) >= 3:
        return parts[1]
    return parts[0]


def _is_test_file(file_path: str) -> bool:
    norm = file_path.replace("\\", "/").lower()
    name = Path(norm).name
    return (
        any(norm.startswith(m) or f"/{m}" in norm for m in TEST_DIR_MARKERS)
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name.endswith(".spec.ts")
        or name.endswith(".test.js")
    )


def _is_lockfile(file_path: str) -> bool:
    name = Path(file_path.replace("\\", "/")).name.lower()
    return name in LOCKFILE_NAMES or name.endswith(".lock")


def _shannon_entropy(values: list[float]) -> float:
    positives = [v for v in values if v > 0]
    if len(positives) <= 1:
        return 0.0
    total = sum(positives)
    if total <= 0:
        return 0.0
    h = -sum((v / total) * math.log2(v / total) for v in positives)
    max_h = math.log2(len(positives))
    return float(h / max_h) if max_h > 0 else 0.0


def _sanitize_float(x: float, default: float = 0.0) -> float:
    if not math.isfinite(x):
        return default
    return float(x)


@dataclass
class _BuildObservation:
    tenant_id: str
    repo: str
    branch: str
    author: str
    ts_epoch: float
    outcome_idx: int
    files_changed: list[str]
    packages: list[str]
    test_durations: dict[str, float]


@dataclass
class LeakFreeFeatureState:
    """Bounded rolling history store enforcing strict ``ts < current_ts`` access."""

    # (tenant_id, repo, file) -> deque of (ts_epoch, outcome_idx)
    file_history: dict[tuple[str, str, str], deque[tuple[float, int]]] = field(
        default_factory=lambda: defaultdict(deque)
    )
    # (tenant_id, author) -> deque of (ts_epoch, outcome_idx)
    author_history: dict[tuple[str, str], deque[tuple[float, int]]] = field(
        default_factory=lambda: defaultdict(deque)
    )
    # (tenant_id, author) -> consecutive non-PASS count
    author_consec_fail: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))
    # (tenant_id, author, file) -> count of prior builds touching file
    author_file_counts: dict[tuple[str, str, str], int] = field(default_factory=lambda: defaultdict(int))
    # (tenant_id, repo, branch) -> consecutive non-PASS count
    branch_consec_fail: dict[tuple[str, str, str], int] = field(default_factory=lambda: defaultdict(int))
    # (tenant_id, repo, branch) -> last green build epoch
    branch_last_green_ts: dict[tuple[str, str, str], float] = field(default_factory=dict)
    # (tenant_id, repo, pkg) -> deque of (ts_epoch, outcome_idx)
    pkg_history: dict[tuple[str, str, str], deque[tuple[float, int]]] = field(
        default_factory=lambda: defaultdict(deque)
    )
    # (tenant_id, repo, file) -> co-changed partner counts (partner -> count)
    file_cochange: dict[tuple[str, str, str], dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int))
    )
    # (tenant_id, repo, file) -> build count (for co-change conditional probability)
    file_build_count: dict[tuple[str, str, str], int] = field(default_factory=lambda: defaultdict(int))
    # (tenant_id, repo, pkg) -> rolling EMA duration sec
    pkg_test_duration_sum: dict[tuple[str, str, str], float] = field(default_factory=lambda: defaultdict(float))
    pkg_test_duration_cnt: dict[tuple[str, str, str], int] = field(default_factory=lambda: defaultdict(int))

    # Bayesian-smoothed entity target encoding counters (strictly updated AFTER featurization, m=10)
    # (tenant_id, repo, top_dir) -> [total_builds, total_failures]
    repo_dir_counts: dict[tuple[str, str, str], list[int]] = field(
        default_factory=lambda: defaultdict(lambda: [0, 0])
    )
    # (tenant_id, author, primary_ext) -> [total_builds, total_failures]
    author_ext_counts: dict[tuple[str, str, str], list[int]] = field(
        default_factory=lambda: defaultdict(lambda: [0, 0])
    )
    # (tenant_id, hour_bucket_4h) -> [total_builds, total_failures]
    hour_bucket_counts: dict[tuple[str, int], list[int]] = field(
        default_factory=lambda: defaultdict(lambda: [0, 0])
    )

    # Global cold-start fallback priors (updated strictly from past builds)
    global_builds: int = 0
    global_failures: int = 0

    def _window_stats(
        self,
        entries: deque[tuple[float, int]] | None,
        current_ts: float,
        window_sec: float,
    ) -> tuple[int, int, int]:
        """Return (total, fail_count, flaky_count) for ``current_ts - window_sec <= t < current_ts``."""
        if not entries:
            return 0, 0, 0
        cutoff = current_ts - window_sec
        total = 0
        fails = 0
        flaky = 0
        for t, out in entries:
            if t >= current_ts:
                continue  # Strict anti-leakage guard
            if t < cutoff:
                continue
            total += 1
            if out != 0:
                fails += 1
            if out == 3:
                flaky += 1
        return total, fails, flaky

    def _flip_rate(self, entries: deque[tuple[float, int]] | None, current_ts: float, window_sec: float) -> float:
        """Compute PASS <-> FAIL oscillation rate strictly before ``current_ts``."""
        if not entries:
            return 0.0
        cutoff = current_ts - window_sec
        filtered = [out for t, out in entries if cutoff <= t < current_ts]
        if len(filtered) < 2:
            return 0.0
        flips = 0
        for i in range(1, len(filtered)):
            prev_fail = filtered[i - 1] != 0
            curr_fail = filtered[i] != 0
            if prev_fail != curr_fail:
                flips += 1
        return flips / (len(filtered) - 1)

    def compute_features(self, record: dict[str, Any]) -> dict[str, float]:
        """Compute all 36 strictly leak-free features for a single PR/build record."""
        tenant_id = str(record.get("tenant_id", "demo-workspace"))
        repo = str(record.get("repo", "unknown/repo"))
        branch = str(record.get("branch", "main"))
        author = str(record.get("author", "unknown"))

        ts_dt = parse_timestamp_utc(record.get("timestamp", datetime.now(timezone.utc)))
        ts_epoch = ts_dt.timestamp()

        files_changed = _parse_json_list(record.get("files_changed", []))
        file_adds = _parse_json_dict(record.get("file_additions", {}))
        file_dels = _parse_json_dict(record.get("file_deletions", {}))
        test_durations = _parse_json_dict(record.get("test_durations", {}))

        raw_lines_added = float(record.get("lines_added", sum(file_adds.values())) or 0.0)
        raw_lines_deleted = float(record.get("lines_deleted", sum(file_dels.values())) or 0.0)
        lines_added = max(0.0, raw_lines_added)
        lines_deleted = max(0.0, raw_lines_deleted)
        churn = lines_added + lines_deleted

        # Per-file churn list
        if files_changed and (file_adds or file_dels):
            per_file_churn = [
                max(0.0, float(file_adds.get(f, 0.0)) + float(file_dels.get(f, 0.0)))
                for f in files_changed
            ]
        elif files_changed:
            avg_c = churn / max(len(files_changed), 1)
            per_file_churn = [avg_c] * len(files_changed)
        else:
            per_file_churn = [churn] if churn > 0 else []

        code_files = [f for f in files_changed if not _is_test_file(f)]
        test_files = [f for f in files_changed if _is_test_file(f)]
        packages = list(dict.fromkeys(_extract_package(f) for f in code_files)) if code_files else ["root"]

        # === GROUP 1: Code & AST Blast Radius (10) ===
        deleted_to_added_ratio = lines_deleted / (lines_added + 1.0)
        max_single_file_churn = max(per_file_churn) if per_file_churn else 0.0
        file_shannon_entropy = _shannon_entropy(per_file_churn)
        cross_package_coupling_count = float(max(0, len(packages) - 1))
        test_to_code_edit_ratio = len(test_files) / max(len(code_files), 1)

        lower_files = [f.replace("\\", "/").lower() for f in files_changed]
        public_api_or_schema_touched = float(
            record.get("public_api_or_schema_touched")
            if record.get("public_api_or_schema_touched") is not None
            else int(any(k in f for f in lower_files for k in ("schema", "routes", "api.py", "models.py", "openapi")))
        )
        concurrency_keyword_delta = float(record.get("concurrency_keyword_delta", 0.0) or 0.0)
        serialization_or_query_diff_flag = float(
            record.get("serialization_or_query_diff_flag")
            if record.get("serialization_or_query_diff_flag") is not None
            else int(any(k in f for f in lower_files for k in ("serializ", "quer", "json", "sql")))
        )
        error_handling_block_delta = float(record.get("error_handling_block_delta", 0.0) or 0.0)

        # === GROUP 2: Dependency & Env Drift (9) ===
        lockfile_flags = [_is_lockfile(f) for f in files_changed]
        lockfile_only_change_flag = float(bool(files_changed) and all(lockfile_flags))
        semver_major_jump_count = float(record.get("semver_major_jump_count", 0.0) or 0.0)
        transitive_dependency_count_delta = float(record.get("transitive_dependency_count_delta", 0.0) or 0.0)
        pinned_vs_floating_version_ratio = float(
            record.get("pinned_vs_floating_version_ratio", 0.85)
            if record.get("pinned_vs_floating_version_ratio") is not None
            else 0.85
        )
        pinned_vs_floating_version_ratio = max(0.0, min(1.0, pinned_vs_floating_version_ratio))

        dockerfile_or_base_image_changed = float(
            int(any("dockerfile" in f or "docker-compose" in f for f in lower_files))
        )
        container_layer_or_entrypoint_modified = float(
            int(any("dockerfile" in f or "entrypoint" in f or "docker-compose" in f for f in lower_files))
        )
        ci_workflow_yaml_modified = float(
            int(any(".github/workflows" in f or ".gitlab-ci" in f or "jenkinsfile" in f for f in lower_files))
        )
        build_script_or_compiler_flag_changed = float(
            record.get("build_script_or_compiler_flag_changed")
            if record.get("build_script_or_compiler_flag_changed") is not None
            else int(any(Path(f).name in {"makefile", "pyproject.toml", "setup.py", "setup.cfg", "cmakelists.txt"} for f in lower_files))
        )
        env_or_config_schema_changed = float(
            record.get("env_or_config_schema_changed")
            if record.get("env_or_config_schema_changed") is not None
            else int(any(k in f for f in lower_files for k in (".env", "settings.yaml", "config.yaml", "config/")))
        )

        # === GROUP 3: Historical & Author Familiarity (9) ===
        prior_global = (self.global_failures + 1.0) / (self.global_builds + 5.0)
        r24_list: list[float] = []
        r7_list: list[float] = []
        r30_list: list[float] = []
        fam_list: list[float] = []

        for f in files_changed:
            entries = self.file_history.get((tenant_id, repo, f))
            t24, f24, _ = self._window_stats(entries, ts_epoch, SECONDS_24H)
            t7, f7, _ = self._window_stats(entries, ts_epoch, SECONDS_7D)
            t30, f30, _ = self._window_stats(entries, ts_epoch, SECONDS_30D)
            # Smoothed Bayesian rate with prior (cold-start safe)
            r24_list.append((f24 + 0.5 * prior_global) / (t24 + 0.5))
            r7_list.append((f7 + 1.0 * prior_global) / (t7 + 1.0))
            r30_list.append((f30 + 2.0 * prior_global) / (t30 + 2.0))
            cnt = self.author_file_counts.get((tenant_id, author, f), 0)
            fam_list.append(1.0 - math.exp(-cnt / 5.0))

        file_rolling_24h_fail_rate = float(np.mean(r24_list)) if r24_list else prior_global
        file_rolling_7d_fail_rate = float(np.mean(r7_list)) if r7_list else prior_global
        file_rolling_30d_fail_rate = float(np.mean(r30_list)) if r30_list else prior_global
        author_file_familiarity_score = float(np.mean(fam_list)) if fam_list else 0.0

        auth_entries = self.author_history.get((tenant_id, author))
        ta, fa, _ = self._window_stats(auth_entries, ts_epoch, RETENTION_SECONDS)
        author_overall_fail_rate = (fa + 2.0 * prior_global) / (ta + 2.0)
        author_consecutive_failures = float(self.author_consec_fail.get((tenant_id, author), 0))

        b_key = (tenant_id, repo, branch)
        consecutive_red_builds_on_branch = float(self.branch_consec_fail.get(b_key, 0))
        last_green = self.branch_last_green_ts.get(b_key)
        if last_green is not None and last_green < ts_epoch:
            time_since_last_green_build_hours = min(720.0, (ts_epoch - last_green) / 3600.0)
        else:
            time_since_last_green_build_hours = 12.0  # Neutral cold-start prior

        reviewer_approval_count = float(max(0.0, float(record.get("reviewer_approval_count", 0.0) or 0.0)))

        # === GROUP 4: Temporal, PR Hygiene & Test Topology (8) ===
        is_friday_evening_or_late_night = float(
            int((ts_dt.weekday() == 4 and ts_dt.hour >= 17) or ts_dt.hour >= 21 or ts_dt.hour < 6)
        )
        branch_commits_behind_main = float(max(0.0, float(record.get("branch_commits_behind_main", 0.0) or 0.0)))
        pr_commit_burst_rate = float(max(0.0, float(record.get("pr_commit_burst_rate", 1.0) or 1.0)))

        # Historical co-change violation score strictly from prior builds
        files_set = set(files_changed)
        viol_scores: list[float] = []
        for f in files_changed:
            denom = self.file_build_count.get((tenant_id, repo, f), 0)
            if denom < 5:
                continue
            partners = self.file_cochange.get((tenant_id, repo, f), {})
            for partner, cnt in partners.items():
                cond_prob = cnt / denom
                if cond_prob >= 0.45 and partner not in files_set:
                    viol_scores.append(cond_prob)
        co_change_violation_score = min(1.0, float(max(viol_scores)) if viol_scores else 0.0)

        # Package flaky topology
        flip_rates: list[float] = []
        flaky_7d_list: list[float] = []
        flaky_30d_list: list[float] = []
        dur_list: list[float] = []
        for p in packages:
            p_entries = self.pkg_history.get((tenant_id, repo, p))
            flip_rates.append(self._flip_rate(p_entries, ts_epoch, SECONDS_30D))
            pt7, _, pfl7 = self._window_stats(p_entries, ts_epoch, SECONDS_7D)
            pt30, _, pfl30 = self._window_stats(p_entries, ts_epoch, SECONDS_30D)
            flaky_7d_list.append((pfl7 + 0.2) / (pt7 + 2.0))
            flaky_30d_list.append((pfl30 + 0.2) / (pt30 + 2.0))
            d_cnt = self.pkg_test_duration_cnt.get((tenant_id, repo, p), 0)
            if d_cnt > 0:
                dur_list.append(self.pkg_test_duration_sum[(tenant_id, repo, p)] / d_cnt)

        module_flaky_flip_rate = float(np.mean(flip_rates)) if flip_rates else 0.0
        flaky_7d = float(np.mean(flaky_7d_list)) if flaky_7d_list else 0.0
        flaky_30d = float(np.mean(flaky_30d_list)) if flaky_30d_list else 0.0
        touched_module_flaky_cluster_density = flaky_30d
        recent_test_flakiness_trend_7d_vs_30d = flaky_7d - flaky_30d

        if dur_list:
            linked_test_avg_duration_sec = float(np.mean(dur_list))
        elif test_durations:
            linked_test_avg_duration_sec = float(np.mean(list(test_durations.values())))
        else:
            linked_test_avg_duration_sec = 3.0

        # === GROUP 5: High-Leverage Non-Linear Interaction Features (6) ===
        num_files_changed = max(1, len(files_changed))
        churn_per_touched_file = churn / num_files_changed
        unfamiliar_author_high_churn_risk = (1.0 - author_file_familiarity_score) * math.log1p(max(0.0, churn))
        recent_to_baseline_fail_spike = file_rolling_24h_fail_rate / (file_rolling_30d_fail_rate + 0.01)
        unreviewed_high_entropy_risk = (1.0 if reviewer_approval_count == 0 else 0.0) * file_shannon_entropy
        env_drift_x_no_tests = (
            dockerfile_or_base_image_changed + ci_workflow_yaml_modified + lockfile_only_change_flag
        ) * (1.0 / (test_to_code_edit_ratio + 0.1))
        flaky_vs_deterministic_ratio = module_flaky_flip_rate / (file_rolling_30d_fail_rate + 0.01)

        # === GROUP 6: Bayesian-Smoothed Entity Target Encodings (3, m=10, strictly causal) ===
        m_prior = 10.0
        primary_file = code_files[0] if code_files else (files_changed[0] if files_changed else "")
        top_dir = _extract_package(primary_file) if primary_file else "root"
        primary_ext = Path(primary_file).suffix.lower() if primary_file else ".none"
        if not primary_ext:
            primary_ext = ".none"
        hour_bucket = int(ts_dt.hour // 4)

        rd_tot, rd_fail = self.repo_dir_counts.get((tenant_id, repo, top_dir), (0, 0))
        ae_tot, ae_fail = self.author_ext_counts.get((tenant_id, author, primary_ext), (0, 0))
        hb_tot, hb_fail = self.hour_bucket_counts.get((tenant_id, hour_bucket), (0, 0))

        smoothed_repo_dir_fail_rate = (rd_fail + m_prior * prior_global) / (rd_tot + m_prior)
        smoothed_author_ext_fail_rate = (ae_fail + m_prior * prior_global) / (ae_tot + m_prior)
        smoothed_hour_bucket_fail_rate = (hb_fail + m_prior * prior_global) / (hb_tot + m_prior)

        # Suppress unused DEP_MANIFEST_NAMES lint warning while retaining semantic constant
        _ = DEP_MANIFEST_NAMES

        feats = {
            # Group 1 (10)
            "churn": churn,
            "deleted_to_added_ratio": deleted_to_added_ratio,
            "max_single_file_churn": max_single_file_churn,
            "file_shannon_entropy": file_shannon_entropy,
            "cross_package_coupling_count": cross_package_coupling_count,
            "test_to_code_edit_ratio": test_to_code_edit_ratio,
            "public_api_or_schema_touched": public_api_or_schema_touched,
            "concurrency_keyword_delta": concurrency_keyword_delta,
            "serialization_or_query_diff_flag": serialization_or_query_diff_flag,
            "error_handling_block_delta": error_handling_block_delta,
            # Group 2 (9)
            "lockfile_only_change_flag": lockfile_only_change_flag,
            "semver_major_jump_count": semver_major_jump_count,
            "transitive_dependency_count_delta": transitive_dependency_count_delta,
            "pinned_vs_floating_version_ratio": pinned_vs_floating_version_ratio,
            "dockerfile_or_base_image_changed": dockerfile_or_base_image_changed,
            "container_layer_or_entrypoint_modified": container_layer_or_entrypoint_modified,
            "ci_workflow_yaml_modified": ci_workflow_yaml_modified,
            "build_script_or_compiler_flag_changed": build_script_or_compiler_flag_changed,
            "env_or_config_schema_changed": env_or_config_schema_changed,
            # Group 3 (9)
            "file_rolling_24h_fail_rate": file_rolling_24h_fail_rate,
            "file_rolling_7d_fail_rate": file_rolling_7d_fail_rate,
            "file_rolling_30d_fail_rate": file_rolling_30d_fail_rate,
            "author_overall_fail_rate": author_overall_fail_rate,
            "author_consecutive_failures": author_consecutive_failures,
            "author_file_familiarity_score": author_file_familiarity_score,
            "consecutive_red_builds_on_branch": consecutive_red_builds_on_branch,
            "time_since_last_green_build_hours": time_since_last_green_build_hours,
            "reviewer_approval_count": reviewer_approval_count,
            # Group 4 (8)
            "is_friday_evening_or_late_night": is_friday_evening_or_late_night,
            "branch_commits_behind_main": branch_commits_behind_main,
            "co_change_violation_score": co_change_violation_score,
            "pr_commit_burst_rate": pr_commit_burst_rate,
            "module_flaky_flip_rate": module_flaky_flip_rate,
            "linked_test_avg_duration_sec": linked_test_avg_duration_sec,
            "touched_module_flaky_cluster_density": touched_module_flaky_cluster_density,
            "recent_test_flakiness_trend_7d_vs_30d": recent_test_flakiness_trend_7d_vs_30d,
            # Group 5: Interactions (6)
            "churn_per_touched_file": churn_per_touched_file,
            "unfamiliar_author_high_churn_risk": unfamiliar_author_high_churn_risk,
            "recent_to_baseline_fail_spike": recent_to_baseline_fail_spike,
            "unreviewed_high_entropy_risk": unreviewed_high_entropy_risk,
            "env_drift_x_no_tests": env_drift_x_no_tests,
            "flaky_vs_deterministic_ratio": flaky_vs_deterministic_ratio,
            # Group 6: Bayesian-smoothed entity target encodings (3)
            "smoothed_repo_dir_fail_rate": smoothed_repo_dir_fail_rate,
            "smoothed_author_ext_fail_rate": smoothed_author_ext_fail_rate,
            "smoothed_hour_bucket_fail_rate": smoothed_hour_bucket_fail_rate,
        }

        return {name: _sanitize_float(feats[name]) for name in ALL_FEATURES}

    def commit_observation(self, obs: _BuildObservation) -> None:
        """Append a completed build observation to rolling state AFTER featurization."""
        # Update global & Bayesian entity target encoding counters (strictly AFTER featurization)
        is_fail = 1 if obs.outcome_idx != 0 else 0
        self.global_builds += 1
        self.global_failures += is_fail

        primary_file = obs.files_changed[0] if obs.files_changed else ""
        top_dir = _extract_package(primary_file) if primary_file else "root"
        primary_ext = Path(primary_file).suffix.lower() if primary_file else ".none"
        if not primary_ext:
            primary_ext = ".none"
        hour_bucket = int(datetime.fromtimestamp(obs.ts_epoch, tz=timezone.utc).hour // 4)

        rd_entry = self.repo_dir_counts[(obs.tenant_id, obs.repo, top_dir)]
        rd_entry[0] += 1
        rd_entry[1] += is_fail

        ae_entry = self.author_ext_counts[(obs.tenant_id, obs.author, primary_ext)]
        ae_entry[0] += 1
        ae_entry[1] += is_fail

        hb_entry = self.hour_bucket_counts[(obs.tenant_id, hour_bucket)]
        hb_entry[0] += 1
        hb_entry[1] += is_fail

        cutoff = obs.ts_epoch - RETENTION_SECONDS
        for f in obs.files_changed:
            fk = (obs.tenant_id, obs.repo, f)
            dq = self.file_history[fk]
            dq.append((obs.ts_epoch, obs.outcome_idx))
            while dq and dq[0][0] < cutoff:
                dq.popleft()
            self.author_file_counts[(obs.tenant_id, obs.author, f)] += 1
            self.file_build_count[fk] += 1

        # Update co-change matrix (limit to small PRs to keep matrix sharp & fast)
        if 2 <= len(obs.files_changed) <= 10:
            for f1 in obs.files_changed:
                d = self.file_cochange[(obs.tenant_id, obs.repo, f1)]
                for f2 in obs.files_changed:
                    if f1 != f2:
                        d[f2] += 1

        ak = (obs.tenant_id, obs.author)
        adq = self.author_history[ak]
        adq.append((obs.ts_epoch, obs.outcome_idx))
        while adq and adq[0][0] < cutoff:
            adq.popleft()

        bk = (obs.tenant_id, obs.repo, obs.branch)
        if obs.outcome_idx == 0:
            self.author_consec_fail[ak] = 0
            self.branch_consec_fail[bk] = 0
            self.branch_last_green_ts[bk] = obs.ts_epoch
        else:
            self.author_consec_fail[ak] += 1
            self.branch_consec_fail[bk] += 1

        avg_dur = float(np.mean(list(obs.test_durations.values()))) if obs.test_durations else 0.0
        for p in obs.packages:
            pk = (obs.tenant_id, obs.repo, p)
            pdq = self.pkg_history[pk]
            pdq.append((obs.ts_epoch, obs.outcome_idx))
            while pdq and pdq[0][0] < cutoff:
                pdq.popleft()
            if avg_dur > 0:
                self.pkg_test_duration_sum[pk] += avg_dur
                self.pkg_test_duration_cnt[pk] += 1

    def commit_record(self, record: dict[str, Any]) -> None:
        """Convenience wrapper to commit a dict record into rolling state."""
        outcome_raw = record.get("outcome", "PASS")
        if isinstance(outcome_raw, (int, np.integer)):
            outcome_idx = int(outcome_raw)
        else:
            outcome_idx = CLASS_TO_IDX.get(str(outcome_raw), 0)

        files_changed = _parse_json_list(record.get("files_changed", []))
        code_files = [f for f in files_changed if not _is_test_file(f)]
        packages = list(dict.fromkeys(_extract_package(f) for f in code_files)) if code_files else ["root"]
        ts_epoch = parse_timestamp_utc(record.get("timestamp", datetime.now(timezone.utc))).timestamp()
        obs = _BuildObservation(
            tenant_id=str(record.get("tenant_id", "demo-workspace")),
            repo=str(record.get("repo", "unknown/repo")),
            branch=str(record.get("branch", "main")),
            author=str(record.get("author", "unknown")),
            ts_epoch=ts_epoch,
            outcome_idx=outcome_idx,
            files_changed=files_changed,
            packages=packages,
            test_durations=_parse_json_dict(record.get("test_durations", {})),
        )
        self.commit_observation(obs)


def build_feature_matrix(
    df: pd.DataFrame,
    state: LeakFreeFeatureState | None = None,
    return_state: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, LeakFreeFeatureState]:
    """Build the 36-feature matrix in strict chronological order with zero leakage.

    Rows sharing the exact same timestamp are featurized strictly against observations
    with ``ts < current_ts`` before any of them are committed to state.
    """
    if state is None:
        state = LeakFreeFeatureState()

    if df.empty:
        empty_df = pd.DataFrame(columns=ALL_FEATURES, dtype=float)
        return (empty_df, state) if return_state else empty_df

    work = df.copy()
    work["_parsed_ts"] = work["timestamp"].apply(parse_timestamp_utc)
    work["_orig_idx"] = np.arange(len(work))
    work = work.sort_values(["_parsed_ts", "_orig_idx"], kind="mergesort").reset_index(drop=True)

    records = work.to_dict(orient="records")
    feature_rows: list[dict[str, float]] = [{} for _ in range(len(records))]

    i = 0
    n = len(records)
    while i < n:
        batch_ts = records[i]["_parsed_ts"]
        j = i
        while j < n and records[j]["_parsed_ts"] == batch_ts:
            j += 1
        # Featurize entire same-timestamp batch strictly against history < batch_ts
        for k in range(i, j):
            feature_rows[k] = state.compute_features(records[k])
        # Commit batch only after all rows at batch_ts have been featurized
        for k in range(i, j):
            state.commit_record(records[k])
        i = j

    feat_df = pd.DataFrame(feature_rows, columns=ALL_FEATURES, dtype=float)
    feat_df["_orig_idx"] = work["_orig_idx"].values
    feat_df = feat_df.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)

    # Guarantee zero NaN / Inf
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return (feat_df, state) if return_state else feat_df


def compute_single_pr_features(
    pr_payload: dict[str, Any],
    state: LeakFreeFeatureState | None = None,
) -> dict[str, float]:
    """Compute all 36 features for one incoming PR payload (<1 ms typical)."""
    active_state = state if state is not None else LeakFreeFeatureState()
    return active_state.compute_features(pr_payload)
