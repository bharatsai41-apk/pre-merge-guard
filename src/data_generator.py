"""Deterministic synthetic CI/CD build & commit dataset generator (Gold 500)."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED, SYNTHETIC_CSV_PATH, ensure_dirs

TENANTS = {
    "demo-workspace": ["demo-org/payments-api", "demo-org/web-gateway"],
    "acme-fintech": ["acme/ledger-core", "acme/risk-engine"],
    "cloudscale-ml": ["cloudscale/feature-store", "cloudscale/serving-runtime"],
}

PACKAGES: dict[str, list[str]] = {
    "auth": [
        "src/auth/tokens.py",
        "src/auth/oauth.py",
        "src/auth/permissions.py",
    ],
    "payments": [
        "src/payments/checkout.py",
        "src/payments/stripe_client.py",
        "src/payments/ledger.py",
        "src/payments/webhooks.py",
    ],
    "api": [
        "src/api/routes.py",
        "src/api/schemas.py",
        "src/api/middleware.py",
        "src/api/serializers.py",
    ],
    "db": [
        "src/db/models.py",
        "src/db/queries.py",
        "src/db/migrations.py",
        "src/db/pool.py",
    ],
    "worker": [
        "src/worker/tasks.py",
        "src/worker/scheduler.py",
        "src/worker/retry.py",
    ],
    "infra": [
        "Dockerfile",
        "docker-compose.yml",
        ".github/workflows/ci.yml",
        "Makefile",
        "pyproject.toml",
        "requirements.txt",
        "poetry.lock",
        "package-lock.json",
        "config/settings.yaml",
        ".env.example",
    ],
}

ALL_CODE_FILES = [
    f for pkg, files in PACKAGES.items() if pkg != "infra" for f in files
]
INFRA_FILES = list(PACKAGES["infra"])

TESTS_BY_PACKAGE: dict[str, list[tuple[str, float]]] = {
    "auth": [
        ("tests/auth/test_tokens.py::test_jwt_expiry", 1.8),
        ("tests/auth/test_tokens.py::test_refresh_race", 3.2),
        ("tests/auth/test_oauth.py::test_callback_flow", 2.6),
        ("tests/auth/test_permissions.py::test_rbac_matrix", 1.4),
    ],
    "payments": [
        ("tests/payments/test_checkout.py::test_charge_idempotency", 2.9),
        ("tests/payments/test_checkout.py::test_refund_flow", 2.4),
        ("tests/payments/test_stripe_client.py::test_retry_backoff", 4.5),
        ("tests/payments/test_ledger.py::test_double_entry_balance", 1.9),
        ("tests/payments/test_webhooks.py::test_signature_verify", 1.2),
    ],
    "api": [
        ("tests/api/test_routes.py::test_health_and_auth", 0.9),
        ("tests/api/test_schemas.py::test_openapi_contract", 1.6),
        ("tests/api/test_middleware.py::test_rate_limiter", 3.8),
        ("tests/api/test_serializers.py::test_decimal_json", 1.1),
    ],
    "db": [
        ("tests/db/test_models.py::test_constraints", 2.1),
        ("tests/db/test_queries.py::test_query_plan_latency", 5.2),
        ("tests/db/test_migrations.py::test_upgrade_downgrade", 6.5),
        ("tests/db/test_pool.py::test_concurrent_connections", 4.9),
    ],
    "worker": [
        ("tests/worker/test_tasks.py::test_async_pipeline", 4.1),
        ("tests/worker/test_scheduler.py::test_cron_jitter", 5.8),
        ("tests/worker/test_retry.py::test_dead_letter_queue", 3.4),
    ],
    "infra": [
        ("tests/integration/test_docker_build.py::test_image_boot", 9.5),
        ("tests/integration/test_env_config.py::test_settings_schema", 1.5),
        ("tests/integration/test_deps_compat.py::test_imports_smoke", 2.2),
    ],
}

# Known co-change pairs for realistic co-change violation signal
CO_CHANGE_PAIRS = [
    ("src/api/schemas.py", "src/api/serializers.py"),
    ("src/db/models.py", "src/db/migrations.py"),
    ("src/payments/checkout.py", "src/payments/ledger.py"),
    ("src/auth/tokens.py", "src/auth/oauth.py"),
]

# Modules prone to flakiness (concurrency / timing / network)
FLAKY_PRONE_PACKAGES = {"worker", "db"}
FLAKY_TEST_IDS = {
    "tests/auth/test_tokens.py::test_refresh_race",
    "tests/payments/test_stripe_client.py::test_retry_backoff",
    "tests/api/test_middleware.py::test_rate_limiter",
    "tests/db/test_pool.py::test_concurrent_connections",
    "tests/worker/test_tasks.py::test_async_pipeline",
    "tests/worker/test_scheduler.py::test_cron_jitter",
}

AUTHORS = [
    ("alice", 0.05),
    ("bob", 0.08),
    ("carol", 0.12),
    ("dave", 0.16),
    ("eve", 0.07),
    ("frank", 0.22),
    ("grace", 0.06),
    ("heidi", 0.11),
    ("ivan", 0.19),
    ("judy", 0.09),
    ("mallory", 0.25),
    ("trent", 0.14),
]

FILE_TO_PKG: dict[str, str] = {}
for _pkg, _files in PACKAGES.items():
    for _f in _files:
        FILE_TO_PKG[_f] = _pkg


def _test_file_for_code_file(code_file: str) -> str:
    stem = Path(code_file).stem
    pkg = FILE_TO_PKG.get(code_file, "api")
    return f"tests/{pkg}/test_{stem}.py"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _shannon_entropy(counts: list[int]) -> float:
    total = sum(counts)
    if total <= 0 or len(counts) <= 1:
        return 0.0
    probs = [c / total for c in counts if c > 0]
    h = -sum(p * math.log2(p) for p in probs)
    return h / math.log2(len(probs)) if len(probs) > 1 else 0.0


def generate_synthetic_builds(
    n_rows: int = 16000,
    seed: int = RANDOM_SEED,
    output_path: Path = SYNTHETIC_CSV_PATH,
) -> pd.DataFrame:
    """Generate a deterministic, chronologically ordered CI/CD build dataset."""
    ensure_dirs()
    rng = np.random.default_rng(seed)

    start_time = datetime(2026, 6, 1, 8, 0, 0, tzinfo=timezone.utc)
    end_time = datetime(2026, 12, 1, 20, 0, 0, tzinfo=timezone.utc)
    total_seconds = (end_time - start_time).total_seconds()

    # Generate strictly non-decreasing timestamps across 6 months with workday skew
    raw_offsets = np.sort(rng.uniform(0.0, total_seconds, size=n_rows))
    timestamps = [start_time + timedelta(seconds=float(s)) for s in raw_offsets]

    # Stateful past-only trackers (strictly updated AFTER generating build i)
    file_history: dict[str, deque[tuple[float, int]]] = defaultdict(deque)
    author_history: dict[str, list[int]] = defaultdict(list)
    author_file_counts: dict[tuple[str, str], int] = defaultdict(int)
    author_streak: dict[str, int] = defaultdict(int)
    branch_streak: dict[str, int] = defaultdict(int)
    branch_last_green: dict[str, float] = {}
    pkg_flaky_history: dict[str, deque[tuple[float, int]]] = defaultdict(deque)

    tenant_list = list(TENANTS.keys())
    rows: list[dict[str, Any]] = []

    for i in range(n_rows):
        ts = timestamps[i]
        ts_epoch = ts.timestamp()
        progress = i / max(n_rows - 1, 1)

        tenant_id = tenant_list[int(rng.choice(len(tenant_list), p=[0.45, 0.30, 0.25]))]
        repo = str(rng.choice(TENANTS[tenant_id]))
        branch_roll = rng.random()
        if branch_roll < 0.35:
            branch = "main"
        elif branch_roll < 0.70:
            branch = f"feat/mod-{int(rng.integers(1, 25))}"
        elif branch_roll < 0.90:
            branch = f"fix/bug-{int(rng.integers(1, 20))}"
        else:
            branch = f"deps/bump-{int(rng.integers(1, 12))}"

        author, author_base_risk = AUTHORS[int(rng.integers(0, len(AUTHORS)))]

        # Periodic stress-like patterns embedded naturally in timeline
        in_flaky_wave = (0.42 <= progress <= 0.46) or (0.78 <= progress <= 0.81)
        in_dep_wave = (0.25 <= progress <= 0.28) or (0.62 <= progress <= 0.65)

        # Decide change archetype
        archetype_roll = rng.random()
        is_dep_bump = archetype_roll < (0.22 if in_dep_wave else 0.08)
        is_infra_change = (not is_dep_bump) and (archetype_roll < 0.14)
        is_flaky_area_edit = (not is_dep_bump and not is_infra_change) and (
            archetype_roll < (0.40 if in_flaky_wave else 0.24)
        )

        files_changed: list[str] = []
        file_additions: dict[str, int] = {}
        file_deletions: dict[str, int] = {}

        semver_major_jump_count = 0
        transitive_dep_delta = 0
        pinned_ratio = float(np.clip(rng.normal(0.88, 0.10), 0.1, 1.0))
        build_script_changed = 0
        env_schema_changed = 0
        concurrency_delta = 0
        serialization_flag = 0
        error_handling_delta = 0
        public_api_touched = 0

        if is_dep_bump:
            lock_only = rng.random() < 0.55
            chosen = ["poetry.lock"] if lock_only else ["requirements.txt", "poetry.lock"]
            if rng.random() < 0.35:
                chosen.append("pyproject.toml")
            if rng.random() < 0.30:
                chosen.append("package-lock.json")
            files_changed = list(dict.fromkeys(chosen))
            semver_major_jump_count = int(rng.choice([0, 1, 2, 3], p=[0.45, 0.32, 0.16, 0.07]))
            transitive_dep_delta = int(rng.integers(2, 55)) if semver_major_jump_count > 0 else int(rng.integers(-5, 18))
            pinned_ratio = float(np.clip(rng.normal(0.58 if semver_major_jump_count > 0 else 0.86, 0.18), 0.05, 1.0))
            for f in files_changed:
                file_additions[f] = int(rng.integers(5, 140))
                file_deletions[f] = int(rng.integers(3, 120))
        elif is_infra_change:
            infra_pick = rng.choice(
                ["Dockerfile", "docker-compose.yml", ".github/workflows/ci.yml", "Makefile", "config/settings.yaml", ".env.example"],
                size=int(rng.integers(1, 3)),
                replace=False,
            )
            files_changed = [str(x) for x in infra_pick]
            if rng.random() < 0.4:
                files_changed.append(str(rng.choice(ALL_CODE_FILES)))
            if "Makefile" in files_changed or "pyproject.toml" in files_changed:
                build_script_changed = 1
            if "config/settings.yaml" in files_changed or ".env.example" in files_changed:
                env_schema_changed = 1
            for f in files_changed:
                file_additions[f] = int(rng.integers(4, 90))
                file_deletions[f] = int(rng.integers(2, 65))
        else:
            if is_flaky_area_edit:
                candidate_pool = PACKAGES["worker"] + PACKAGES["db"] + ["src/auth/tokens.py", "src/payments/stripe_client.py"]
            else:
                candidate_pool = ALL_CODE_FILES
            n_code_files = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.28, 0.28, 0.20, 0.12, 0.08, 0.04]))
            picked = rng.choice(candidate_pool, size=min(n_code_files, len(candidate_pool)), replace=False)
            files_changed = [str(x) for x in picked]

            # Sometimes also add matching test file
            if rng.random() < 0.58:
                n_tests = int(rng.integers(1, min(3, len(files_changed) + 1)))
                for tf_src in files_changed[:n_tests]:
                    files_changed.append(_test_file_for_code_file(tf_src))

            # Sometimes violate co-change pair; sometimes respect it
            for a, b in CO_CHANGE_PAIRS:
                if a in files_changed and b not in files_changed and rng.random() < 0.32:
                    files_changed.append(b)

            files_changed = list(dict.fromkeys(files_changed))

            is_big_pr = rng.random() < 0.18
            for f in files_changed:
                scale = rng.integers(80, 420) if is_big_pr else rng.integers(4, 85)
                add_lines = int(scale)
                del_lines = int(max(0, rng.normal(add_lines * 0.45, add_lines * 0.30)))
                file_additions[f] = add_lines
                file_deletions[f] = del_lines

            if any(f in {"src/api/schemas.py", "src/api/routes.py", "src/db/models.py"} for f in files_changed):
                public_api_touched = int(rng.random() < 0.72)
            if any(f in {"src/db/queries.py", "src/api/serializers.py"} for f in files_changed):
                serialization_flag = int(rng.random() < 0.70)
            if any(FILE_TO_PKG.get(f) in {"worker", "db"} for f in files_changed):
                concurrency_delta = int(rng.choice([0, 1, 2, 3, 5], p=[0.42, 0.22, 0.16, 0.12, 0.08]))
            if rng.random() < 0.30:
                error_handling_delta = int(rng.integers(-3, 6))
            if rng.random() < 0.06:
                env_schema_changed = 1

        lines_added = int(sum(file_additions.values()))
        lines_deleted = int(sum(file_deletions.values()))
        churn = lines_added + lines_deleted
        file_churns = [file_additions[f] + file_deletions[f] for f in files_changed]
        max_single_churn = max(file_churns) if file_churns else 0
        entropy = _shannon_entropy(file_churns)

        touched_pkgs = {FILE_TO_PKG.get(f, "other") for f in files_changed if not f.startswith("tests/")}
        code_count = sum(1 for f in files_changed if not f.startswith("tests/"))
        test_count = sum(1 for f in files_changed if f.startswith("tests/"))
        test_to_code = test_count / max(code_count, 1)

        # Past-only state snapshots for generating realistic failure outcomes
        file_7d_rates = []
        fam_scores = []
        for f in files_changed:
            hist = [out for t, out in file_history[f] if 0 < ts_epoch - t <= 7 * 86400]
            file_7d_rates.append(sum(1 for o in hist if o != 0) / len(hist) if hist else 0.08)
            cnt = author_file_counts[(author, f)]
            fam_scores.append(1.0 - math.exp(-cnt / 5.0))
        avg_file_7d_fail = float(np.mean(file_7d_rates)) if file_7d_rates else 0.08
        avg_familiarity = float(np.mean(fam_scores)) if fam_scores else 0.0

        auth_hist = author_history[author]
        auth_fail_rate = (sum(1 for o in auth_hist if o != 0) / len(auth_hist)) if auth_hist else author_base_risk
        auth_consec = author_streak[author]
        b_key = f"{repo}:{branch}"
        br_consec = branch_streak[b_key]
        last_g = branch_last_green.get(b_key, ts_epoch - 4 * 3600)
        hours_since_green = max(0.0, (ts_epoch - last_g) / 3600.0)

        reviewer_approvals = int(rng.choice([0, 1, 2, 3], p=[0.24, 0.36, 0.28, 0.12]))
        branch_behind = int(rng.exponential(5.0 if branch != "main" else 0.5))
        commit_burst = float(np.round(rng.lognormal(mean=0.2, sigma=0.7), 3))

        is_late_or_fri = int((ts.weekday() == 4 and ts.hour >= 17) or ts.hour >= 21 or ts.hour < 6)

        co_change_viol = 0.0
        for a, b in CO_CHANGE_PAIRS:
            if (a in files_changed) != (b in files_changed):
                co_change_viol += 1.0
        co_change_viol = min(co_change_viol / 2.0, 1.0)

        # Past flaky flip rate for touched packages
        flaky_rates = []
        for p in touched_pkgs:
            ph = [o for t, o in pkg_flaky_history[p] if 0 < ts_epoch - t <= 30 * 86400]
            flaky_rates.append(sum(1 for o in ph if o == 3) / len(ph) if ph else (0.14 if p in FLAKY_PRONE_PACKAGES else 0.02))
        avg_pkg_flaky = float(np.mean(flaky_rates)) if flaky_rates else 0.03

        has_docker = int(any(f in {"Dockerfile", "docker-compose.yml"} for f in files_changed))
        has_ci_yaml = int(any(".github/workflows" in f for f in files_changed))
        has_lock = int(any(f.endswith(".lock") or f == "package-lock.json" for f in files_changed))

        # Calibrated 4-class logits (PASS, DETERMINISTIC_FAIL, ENV_DRIFT_FAIL, FLAKY_FAIL)
        # Centered so typical healthy PRs pass (~67-72% PASS, ~15-18% DET, ~7-9% ENV, ~7-9% FLAKY)
        logit_pass = 4.05
        logit_det = (
            -1.15
            + 0.0028 * min(churn, 600)
            + 0.75 * max(0.0, entropy - 0.40)
            + 0.42 * max(0, len(touched_pkgs) - 1)
            - 0.60 * min(test_to_code, 1.5)
            + 0.75 * public_api_touched
            + 0.55 * serialization_flag
            + 0.16 * min(max(0, concurrency_delta), 4)
            - 0.14 * max(-3, min(error_handling_delta, 4))
            + 1.65 * min(avg_file_7d_fail, 0.55)
            + 1.85 * min(auth_fail_rate, 0.50)
            + 0.34 * min(auth_consec, 3)
            - 0.75 * avg_familiarity
            + 0.28 * min(br_consec, 3)
            + 0.012 * min(hours_since_green, 48.0)
            - 0.42 * reviewer_approvals
            + 0.48 * is_late_or_fri
            + 0.036 * min(branch_behind, 20)
            + 0.95 * co_change_viol
            + 0.14 * min(commit_burst, 4.0)
        )
        logit_env = (
            -0.05
            + 2.05 * has_docker
            + 1.90 * has_ci_yaml
            + 1.60 * has_lock
            + 1.30 * min(semver_major_jump_count, 3)
            + 0.050 * min(max(0, transitive_dep_delta), 45)
            + 2.40 * max(0.0, 0.78 - pinned_ratio)
            + 1.60 * build_script_changed
            + 1.75 * env_schema_changed
            + 0.55 * (1 if in_dep_wave else 0)
            + 0.25 * min(br_consec, 3) * (has_docker or has_lock)
        )
        logit_flaky = (
            -0.65
            + 0.62 * min(max(0, concurrency_delta), 5)
            + 3.40 * min(avg_pkg_flaky, 0.45)
            + 1.15 * (1 if any(p in FLAKY_PRONE_PACKAGES for p in touched_pkgs) else 0)
            + 1.10 * (1 if in_flaky_wave else 0)
            + 0.45 * is_late_or_fri
            + 0.12 * min(commit_burst, 4.0)
            + 0.0015 * min(max_single_churn, 300)
        )

        # Anchor baseline class balance realistic (~68-73% PASS, ~13-17% DET, ~7-9% ENV, ~6-9% FLAKY)
        probs = _softmax(np.array([logit_pass, logit_det, logit_env, logit_flaky], dtype=float))
        outcome_idx = int(rng.choice(4, p=probs))
        outcome = ["PASS", "DETERMINISTIC_FAIL", "ENV_DRIFT_FAIL", "FLAKY_FAIL"][outcome_idx]

        # Select failing tests and durations consistent with touched packages
        candidate_tests: list[tuple[str, float]] = []
        for p in (touched_pkgs or {"api"}):
            candidate_tests.extend(TESTS_BY_PACKAGE.get(p, TESTS_BY_PACKAGE["api"]))
        if not candidate_tests:
            candidate_tests = TESTS_BY_PACKAGE["api"]

        test_durations: dict[str, float] = {}
        for tid, base_dur in candidate_tests:
            test_durations[tid] = round(float(max(0.3, rng.normal(base_dur, base_dur * 0.12))), 2)

        failing_tests: list[str] = []
        if outcome_idx == 1:  # DETERMINISTIC_FAIL
            n_fail = int(rng.choice([1, 2, 3], p=[0.60, 0.30, 0.10]))
            pool_ids = [t[0] for t in candidate_tests]
            chosen_f = rng.choice(pool_ids, size=min(n_fail, len(pool_ids)), replace=False)
            failing_tests = [str(x) for x in chosen_f]
        elif outcome_idx == 2:  # ENV_DRIFT_FAIL
            env_tests = [t[0] for t in TESTS_BY_PACKAGE["infra"]]
            n_fail = int(rng.choice([1, 2], p=[0.65, 0.35]))
            chosen_f = rng.choice(env_tests, size=min(n_fail, len(env_tests)), replace=False)
            failing_tests = [str(x) for x in chosen_f]
            for tid, dur in TESTS_BY_PACKAGE["infra"]:
                test_durations.setdefault(tid, round(dur, 2))
        elif outcome_idx == 3:  # FLAKY_FAIL
            flaky_pool = [t[0] for t in candidate_tests if t[0] in FLAKY_TEST_IDS]
            if not flaky_pool:
                flaky_pool = [t[0] for t in candidate_tests]
            failing_tests = [str(rng.choice(flaky_pool))]

        # Build duration in seconds (realistic CI runtime)
        if outcome_idx == 0:
            duration_sec = float(np.clip(rng.normal(1050, 210), 240, 2400))
        elif outcome_idx == 1:
            duration_sec = float(np.clip(rng.normal(640, 220), 120, 1800))
        elif outcome_idx == 2:
            duration_sec = float(np.clip(rng.normal(420, 150), 90, 1200))
        else:
            duration_sec = float(np.clip(rng.normal(920, 260), 180, 2100))

        sha = f"{rng.integers(0, 2**32):08x}{i:08x}"
        rows.append(
            {
                "build_id": f"SYN-{i + 1:06d}",
                "tenant_id": tenant_id,
                "repo": repo,
                "branch": branch,
                "commit_sha": sha,
                "timestamp": ts.isoformat(),
                "author": author,
                "outcome": outcome,
                "duration_sec": round(duration_sec, 1),
                "files_changed": json.dumps(files_changed),
                "file_additions": json.dumps(file_additions),
                "file_deletions": json.dumps(file_deletions),
                "lines_added": lines_added,
                "lines_deleted": lines_deleted,
                "failing_test_ids": json.dumps(failing_tests),
                "test_durations": json.dumps(test_durations),
                "reviewer_approval_count": reviewer_approvals,
                "branch_commits_behind_main": branch_behind,
                "pr_commit_burst_rate": commit_burst,
                "concurrency_keyword_delta": concurrency_delta,
                "serialization_or_query_diff_flag": serialization_flag,
                "error_handling_block_delta": error_handling_delta,
                "public_api_or_schema_touched": public_api_touched,
                "semver_major_jump_count": semver_major_jump_count,
                "transitive_dependency_count_delta": transitive_dep_delta,
                "pinned_vs_floating_version_ratio": round(pinned_ratio, 4),
                "build_script_or_compiler_flag_changed": build_script_changed,
                "env_or_config_schema_changed": env_schema_changed,
                "data_source": "synthetic",
            }
        )

        # Update rolling state AFTER emitting row i (zero leakage!)
        for f in files_changed:
            file_history[f].append((ts_epoch, outcome_idx))
            while file_history[f] and ts_epoch - file_history[f][0][0] > 35 * 86400:
                file_history[f].popleft()
            author_file_counts[(author, f)] += 1
        author_history[author].append(outcome_idx)
        if outcome_idx == 0:
            author_streak[author] = 0
            branch_streak[b_key] = 0
            branch_last_green[b_key] = ts_epoch
        else:
            author_streak[author] += 1
            branch_streak[b_key] += 1
        for p in touched_pkgs:
            pkg_flaky_history[p].append((ts_epoch, outcome_idx))
            while pkg_flaky_history[p] and ts_epoch - pkg_flaky_history[p][0][0] > 35 * 86400:
                pkg_flaky_history[p].popleft()

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Gold 500 CI/CD dataset.")
    parser.add_argument("--rows", type=int, default=16000, help="Number of builds to generate (>=15000).")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Deterministic random seed.")
    parser.add_argument("--output", type=str, default=str(SYNTHETIC_CSV_PATH), help="Output CSV path.")
    args = parser.parse_args()

    df = generate_synthetic_builds(n_rows=args.rows, seed=args.seed, output_path=Path(args.output))
    dist = df["outcome"].value_counts().to_dict()
    print(f"Generated {len(df)} synthetic builds -> {args.output}")
    print(f"Class distribution: {dist}")


if __name__ == "__main__":
    main()
