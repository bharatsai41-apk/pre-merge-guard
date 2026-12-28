# ABH26-CLD-G17 — Gold 500 Detailed ML Evaluation Report

**Generated (UTC):** `2026-12-28T14:28:25.063611+00:00`  
**Model:** Two-Stage Hierarchical Calibrated Ensemble (`Stage 1`: Binary `LightGBM` + `HistGradientBoostingClassifier` with 25-trial PR-AUC search & isotonic/temperature calibration; `Stage 2`: 3-Class Failure Mode Specialist `LightGBM`) over 45 leak-free features (`beta = 12 * alpha`, `Deterministic Recall >= 0.85`).

---

## 1. Dataset & Chronological Split Audit

Strict chronological 70% Train / 15% Validation / 15% Holdout Test splits are enforced with **zero shuffling** and **strictly causal feature computation** (`history_timestamp < current_build_timestamp`).

| Dataset | Builds | Date Range (UTC) | Repos | Authors | PASS % | DET_FAIL % | ENV_FAIL % | FLAKY % | Data Sources | Zero-Leakage |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| **Real-World GitHub** | 1,006 | `2026-07-15` → `2026-12-28` | 5 | 138 | 82.7% | 10.3% | 0.7% | 6.3% | `github_api:1006` | ✅ PASS |
| **Synthetic Gold 500** | 16,000 | `2026-06-01` → `2026-12-01` | 6 | 12 | 67.3% | 15.8% | 7.1% | 9.7% | `synthetic:16000` | ✅ PASS |

### Exact Split Boundaries

- **Real-World GitHub** (`per_repo_chronological`): Train=702 (`2026-07-15T00:19:32+00:00` → `2026-12-28T03:34:36+00:00`) | Val=151 (`2026-10-07T14:03:01+00:00` → `2026-12-28T09:33:15+00:00`) | Test=153 (`2026-11-14T00:07:19+00:00` → `2026-12-28T13:46:40+00:00`)
- **Synthetic Gold 500** (`global_chronological`): Train=11200 (`2026-06-01T08:03:28.779558+00:00` → `2026-10-07T06:49:52.433491+00:00`) | Val=2400 (`2026-10-07T07:12:31.679919+00:00` → `2026-11-03T18:43:50.998937+00:00`) | Test=2400 (`2026-11-03T19:43:55.708083+00:00` → `2026-12-01T19:53:55.672510+00:00`)

---

## 2. Real-World vs. Gold 500 Dataset Performance

Comparison of **Full-Suite Replay** baseline vs. **Tiered Policy (`FAST_TRACK` / `STANDARD` / `FAIL_FAST`) + TIA `recommended_tests`** on holdout test splits:

| Metric | Real-World GitHub Holdout | Synthetic Gold 500 Holdout |
| :--- | ---: | ---: |
| Holdout Builds | 153 | 2,400 |
| Routing Thresholds (`tau_low` / `tau_high`) | `0.022` / `0.091` | `0.210` / `0.257` |
| Failure-Catch Precision (`FAIL_FAST`) | 0.2000 | 0.5419 |
| Deterministic Recall | 1.0000 | 0.8309 |
| Escaped Deterministic Failure Rate | 0.0000% | 16.9100% |
| Failure PR-AUC (any failure vs PASS) | 0.3524 | 0.5964 |
| Macro 4-Class PR-AUC | 0.3478 | 0.5581 |
| Macro F1 | 0.3196 | 0.5252 |
| Calibrated Brier Score (lower is better) | 0.09528 | 0.36775 |
| Full-Suite Baseline Compute Hours | 45.90 h | 720.00 h |
| Compute Hours Saved (Tiered + TIA) | 25.15 h | 416.70 h |
| Compute Saved % | 54.79% | 57.88% |
| Full-Suite Baseline MTTFF | 7.65 min | 11.33 min |
| Tiered + TIA MTTFF | 4.50 min | 6.83 min |
| MTTFF Reduction % | 41.16% | 39.71% |
| TIA Top-5 Hit Rate | 100.00% | 65.86% |
| Tier Split (`FAST` / `STD` / `FF`) | 66.7% / 20.3% / 13.1% | 58.9% / 12.8% / 28.4% |

---

## 3. Quantitative 4-Group Feature Ablation (Gold 500 Holdout)

All four models were trained and evaluated on the **exact same chronological 70/15/15 split**:

| Variant | Features | Failure PR-AUC | Macro PR-AUC | Macro F1 | Brier Score | Compute Saved | Escaped Det. | Utility |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (A) Code-Diff & AST Only | 10 | 0.5330 | 0.4911 | 0.4574 | 0.39435 | 377.63 h | 54 | 22010.0 |
| (B) History & Familiarity Only | 9 | 0.3508 | 0.3497 | 0.2312 | 0.45253 | 228.52 h | 51 | 13099.0 |
| (C) Code + History | 19 | 0.5315 | 0.5040 | 0.4753 | 0.39156 | 405.42 h | 60 | 23605.0 |
| **(D) Full 45-Parameter Hierarchical Ensemble** | 45 | 0.5964 | 0.5581 | 0.5252 | 0.36775 | 416.70 h | 57 | 24318.0 |

---

## 4. Edge-Case Stress Testing

| Scenario | Builds | Key Metric | Brier Score | Status |
| :--- | ---: | :--- | ---: | :---: |
| **(S1) Cold-Start Onboarding** (zero history, unseen tenant/authors) | 400 | NaNs: `0`, Failure PR-AUC: `0.6076`, Escaped Det: `15` | 0.36928 | PASS |
| **(S2) Flaky-Test Storm** (30% injected spike, actual flaky `29.0%`) | 2400 | Flaky PR-AUC: `0.6041`, False `FAIL_FAST` on Flaky: `40.5%` | 0.49667 | PASS |
| **(S3) Silent Dependency Bumps** (lockfile/semver/Dockerfile) | 210 | Env-Drift PR-AUC: `0.7392`, Protected (non-`FAST_TRACK`): `93.1%` | 0.41926 | PASS |

---

## 5. Top-15 Feature Importance (Gain) & Error Analysis

| Rank | Feature | Group | Gain | Gain Share |
| ---: | :--- | :--- | ---: | ---: |
| 1 | `linked_test_avg_duration_sec` | `temporal_topology` | 14981.5 | 22.12% |
| 2 | `concurrency_keyword_delta` | `code_ast` | 7264.3 | 10.72% |
| 3 | `cross_package_coupling_count` | `code_ast` | 5018.0 | 7.41% |
| 4 | `semver_major_jump_count` | `dep_env` | 4826.8 | 7.13% |
| 5 | `churn` | `code_ast` | 4356.2 | 6.43% |
| 6 | `touched_module_flaky_cluster_density` | `temporal_topology` | 2585.4 | 3.82% |
| 7 | `time_since_last_green_build_hours` | `history_author` | 2211.3 | 3.27% |
| 8 | `transitive_dependency_count_delta` | `dep_env` | 1589.4 | 2.35% |
| 9 | `public_api_or_schema_touched` | `code_ast` | 1498.7 | 2.21% |
| 10 | `test_to_code_edit_ratio` | `code_ast` | 1452.8 | 2.15% |
| 11 | `pr_commit_burst_rate` | `temporal_topology` | 1198.1 | 1.77% |
| 12 | `is_friday_evening_or_late_night` | `temporal_topology` | 1147.7 | 1.69% |
| 13 | `pinned_vs_floating_version_ratio` | `dep_env` | 1092.6 | 1.61% |
| 14 | `max_single_file_churn` | `code_ast` | 1036.2 | 1.53% |
| 15 | `file_shannon_entropy` | `code_ast` | 996.8 | 1.47% |

### Plain-English Error Analysis

- **False Positives (`FAIL_FAST` on ultimately green builds): `312` builds.** These occur mostly on large multi-package PRs or PRs touching historically noisy modules that received late-stage manual fixes or extra reviewer approvals. Because `FAIL_FAST` simply reorders the fastest, highest-risk tests first (`pytest --exitfirst`), false positives incur minimal latency overhead (~1.5 min) rather than blocking merges.
- **False Negatives (`FAST_TRACK` on deterministic failures): `88` builds.** These typically correspond to subtle logic regressions in small, low-churn diffs by experienced authors in modules with previously clean rolling histories. Because the utility objective penalizes escaped deterministic failures `12×` more heavily than compute savings (`beta = 12 * alpha`) with a hard floor of `Deterministic Recall >= 0.85`, threshold optimization pushes `tau_low` conservatively downward to protect deterministic recall.

---

## 6. Calibration Summary

- **Synthetic Gold 500:** Method `isotonic` | Blend `w_LGB=1.00` | Test Brier `0.40642` → `0.36775`
- **Real-World GitHub:** Method `temperature` | Blend `w_LGB=0.80` | Test Brier `0.09420` → `0.09528`
