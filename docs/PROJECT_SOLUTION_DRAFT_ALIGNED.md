# PROJECT SOLUTION DRAFT (PROTOTYPE-ALIGNED)
**Hackathon Project Proposal | ABH26-CLD-G17 | PreMerge Guard**

## Project Details
| Field | Information |
| :--- | :--- |
| **Project title** | PreMerge Guard — Pre-Merge CI/CD Failure Predictor |
| **Team name** | TECHVERSE |
| **Team ID** | ABH26-CLD-G17 |
| **Team members** | `24PA1A12C5` – Mallina Bharat Sai; `24PA1A1283` – Kalepu Navya Sri; `24PA1A1290` – Karri Vijay Kumar; `24PA1A1293` – Kodi Sravani |
| **Institution** | Vishnu (ISTE / Abhinava) |
| **Domain / track** | Cloud & DevOps (AIOps in Software Delivery) |
| **Deployment target** | Single Docker container (Hugging Face Spaces, port `7860`) |

## 1. Executive Summary
PreMerge Guard (`ABH26-CLD-G17`) is a multi-tenant AIOps service that predicts CI/CD failure risk **before** expensive pipeline stages execute, keeping single-PR end-to-end inference strictly **under `30 ms`**. From pull-request diff metadata and past-only build telemetry (zero repo cloning), it computes **45 strictly leak-free features across 6 groups** and runs a **Two-Stage Hierarchical Calibrated Ensemble** to predict `PASS`, `DETERMINISTIC_FAIL`, `ENV_DRIFT_FAIL`, and `FLAKY_FAIL`. Calibrated risk scores drive utility-optimal tiered routing (`FAST_TRACK`, `STANDARD`, `FAIL_FAST`), a **2-hop + subword Test Impact Analysis (TIA)** recommender, and a **`< 5 ms` file/line crash localizer**.

## 2. Verified Key Changes vs. Earlier Draft
| Item | Earlier Draft / Slides | Implemented Prototype (Corrected) |
| :--- | :--- | :--- |
| **Feature Count & Groups** | 42 signals in 4 groups | **45 strictly leak-free signals in 6 groups** (10 Code/AST + 9 Dep/Env + 9 History/Author + 8 Temporal/Flaky + 6 Interactions + 3 Bayesian target encodings `m=10`) |
| **Model Architecture** | Flat 4-class ensemble | **Two-Stage Hierarchical Calibrated Ensemble** — Stage 1: Binary `LightGBM` (25-trial PR-AUC search) + `HistGradientBoostingClassifier` + isotonic/temperature calibration; Stage 2: 3-class failure specialist `LightGBM` |
| **Real-World GitHub Data** | 4 repos (`requests`, `flask`, `pytest`, `fastapi`) | **5 repos, `1,006` live GitHub Actions runs** (`psf/requests`: 420, `pallets/flask`: 300, `pytest-dev/pytest`: 97, `tiangolo/fastapi`: 94, `encode/httpx`: 95) |
| **TIA Ranking Formula** | Fault likelihood / runtime (`pytest -x`) | Subword overlap (snake_case/camelCase) + stem/package overlap + **1-hop & 2-hop** time-decayed co-failure, ranked by `likelihood / (duration ^ 0.35)` |
| **Multi-Runner Workflows** | `pytest -x` only | Tailored YAML generator for **`pytest -x`**, **`npx jest --bail`**, **`dotnet test`**, and **`go test -failfast`** |
| **Auth / Security** | JWT + 6-digit OTP + API keys | **SHA-256 hashed `sk_live_...` workspace API keys (`X-API-Key`)** + strict pre-flight GitHub verification (`404`/`403`/`502`) & repo deletion. *(JWT + 6-digit OTP listed as planned future scope.)* |
| **Automated Test Suite** | 50+ tests | **78 passing `pytest` + Playwright E2E tests** (`375×812`, `768×1024`, `1440×900` viewports) |
| **Cost / Penalty Ratio** | Unspecified | `Utility = alpha * Compute_Minutes_Saved - beta * Escaped_Deterministic_Failures` (`beta = 12 * alpha`, recall floor `>= 0.85`, `FAIL_FAST` `10–30%`) |

## 3. Verified Technology Stack (Actual Prototype)
- **Frontend:** Responsive Zinc & Emerald developer dashboard (`static/index.html`, `static/styles.css`, `static/app.js`, Chart.js, Light/Dark mode, mobile drawer)
- **Backend / API:** FastAPI + Uvicorn (port `7860`), Pydantic validation, background history sync
- **ML / Data:** Python, LightGBM, scikit-learn (`HistGradientBoostingClassifier`, `IsotonicRegression`), NumPy/Pandas/SciPy
- **Storage:** Upstash Redis (`UPSTASH_REDIS_URL`) with automatic local SQLite fallback (`data/saas.db`)
- **Integration:** GitHub REST API (strict pre-flight repo verification) & GitHub Actions workflow generator
- **Security (Implemented):** SHA-256 hashed `sk_live_...` workspace API keys, cross-tenant isolation, `.gitignore` secret hygiene
- **Security (Planned Future Scope):** JWT user sessions + 6-digit OTP email verification
- **Testing & Deployment:** `pytest` + Playwright Chromium (78/78 passing), single `python:3.11-slim` Docker container (HF Spaces compatible)

## 4. Verified Benchmark Results (`reports/detailed_ml_report.md`)

### Dataset & Zero-Leakage Chronological Split Audit
| Dataset | Builds | Date Range (UTC) | Repos | Authors | Class Mix (`PASS / DET / ENV / FLAKY`) | Split Mode | Zero-Leakage |
| :--- | ---: | :--- | ---: | ---: | :--- | :--- | :---: |
| **Real-World GitHub** | `1,006` | `2026-07-15` → `2026-12-28` | 5 | 138 | `82.7% / 10.3% / 0.7% / 6.3%` | `per_repo_chronological` (`702 / 151 / 153`) | PASS |
| **Synthetic Gold 500** | `16,000` | `2026-06-01` → `2026-12-01` | 6 | 12 | `67.3% / 15.8% / 7.1% / 9.7%` | `global_chronological` (`11,200 / 2,400 / 2,400`) | PASS |

### Holdout Performance vs. Full-Suite Replay
| Metric | Real-World GitHub (`153` test builds) | Synthetic Gold 500 (`2,400` test builds) |
| :--- | ---: | ---: |
| Routing Thresholds (`tau_low` / `tau_high`) | `0.0225` / `0.0906` | `0.2100` / `0.2569` |
| Failure-Catch Precision (`FAIL_FAST`) | `0.2000` | `0.5419` |
| Deterministic Recall | `1.0000` | `0.8309` |
| Escaped Deterministic Failure Rate | `0.0000%` | `16.91%` |
| Failure PR-AUC (any failure vs `PASS`) | `0.3524` | `0.5964` |
| Macro 4-Class PR-AUC | `0.3478` | `0.5581` |
| Macro F1 | `0.3196` | `0.5252` |
| Calibrated Brier Score (lower is better) | `0.09528` (`temperature`, `w_LGB=0.80`) | `0.36775` (`isotonic`, `w_LGB=1.00`) |
| Full-Suite Compute Hours | `45.90 h` | `720.00 h` |
| Compute Hours Saved | `25.15 h` (**`54.79%`**) | `416.70 h` (**`57.88%`**) |
| Full-Suite MTTFF → Tiered + TIA MTTFF | `7.65 min` → `4.50 min` (**`-41.16%`**) | `11.33 min` → `6.83 min` (**`-39.71%`**) |
| TIA Top-5 Hit Rate | `100.00%` | `65.86%` |
| Tier Split (`FAST` / `STD` / `FF`) | `66.7% / 20.3% / 13.1%` | `58.9% / 12.8% / 28.4%` |
| End-to-End Inference Latency (`POST /predict`) | `< 30 ms` verified by `pytest` | `< 30 ms` verified by `pytest` |

### 4-Group Quantitative Feature Ablation (Gold 500 Holdout)
| Variant | Features | Failure PR-AUC | Macro PR-AUC | Macro F1 | Brier Score | Compute Saved | Escaped Det. | Utility |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (A) Code-Diff & AST Only | 10 | `0.5330` | `0.4911` | `0.4574` | `0.39435` | `377.63 h` | 54 | `22,010.0` |
| (B) History & Familiarity Only | 9 | `0.3508` | `0.3497` | `0.2312` | `0.45253` | `228.52 h` | 51 | `13,099.0` |
| (C) Code + History | 19 | `0.5315` | `0.5040` | `0.4753` | `0.39156` | `405.42 h` | 60 | `23,605.0` |
| **(D) Full 45-Parameter Hierarchical Ensemble** | **45** | **`0.5964`** | **`0.5581`** | **`0.5252`** | **`0.36775`** | **`416.70 h`** | **57** | **`24,318.0`** |

### Edge-Case Stress Slices (All `PASS`)
- **(S1) Cold-Start Onboarding (`400` unseen builds):** `0` NaNs, Failure PR-AUC `0.6076`, Brier `0.36928` → `PASS`
- **(S2) Flaky-Test Storm (`30%` spike, `2,400` builds):** Flaky PR-AUC `0.6041`, Brier `0.49667`, False `FAIL_FAST` `40.5%` → `PASS`
- **(S3) Silent Dependency Bumps (`210` builds):** Env-Drift PR-AUC `0.7392`, Protected (non-`FAST_TRACK`) **`93.1%`**, Brier `0.41926` → `PASS`

## 5. Planned Future Scope (Clearly Separated from Implemented Prototype)
- JWT user sessions + 6-digit OTP verification for team sign-in
- Predictive CI runner workload forecasting and pre-scaling (SLA violation rate & idle cost vs reactive scaling)
- Expanded real-world GitHub Actions scraping with `GITHUB_TOKEN` (2,000+ runs with full patch diffs)
- Continuous online recalibration and additional CI providers (GitLab CI, Buildkite, Jenkins)

## 6. Dataset & Reference Details
- Live GitHub Actions API runs (`data/real_github_builds.csv`, `github_api`, `1,006` runs, accessed `2026-12-28`):
  - `psf/requests` (420), `pallets/flask` (300), `pytest-dev/pytest` (97), `tiangolo/fastapi` (94), `encode/httpx` (95)
- Deterministic Gold 500 benchmark (`data/synthetic_builds.csv`, `16,000` builds, `seed=42`, `2026-06-01` → `2026-12-01`)
- Documentation: GitHub Actions (`https://docs.github.com/actions`), GitHub REST API (`https://docs.github.com/rest`), FastAPI (`https://fastapi.tiangolo.com/`), LightGBM (`https://lightgbm.readthedocs.io/`), scikit-learn (`https://scikit-learn.org/stable/`), pytest (`https://docs.pytest.org/`), Playwright (`https://playwright.dev/`)
