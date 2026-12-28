---
title: PreMerge Guard - CI/CD Failure Predictor
emoji: ⚡
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# PreMerge Guard — Pre-Merge CI/CD Failure Predictor (`ABH26-CLD-G17`)

**Team:** TECHVERSE · **Domain:** Cloud & DevOps · **Institution:** Vishnu (ISTE / Abhinava)  
**Members:** `24PA1A12C5` Mallina Bharat Sai · `24PA1A1283` Kalepu Navya Sri · `24PA1A1290` Karri Vijay Kumar · `24PA1A1293` Kodi Sravani

A multi-tenant AIOps SaaS application and Gold 500 benchmark repository predicting pre-merge CI/CD outcomes (`PASS`, `DETERMINISTIC_FAIL`, `ENV_DRIFT_FAIL`, `FLAKY_FAIL`) in **`< 30 ms`** per PR without cloning repositories:

- **45-Parameter Strictly Leak-Free Feature Engine** (`src/features.py`) enforcing `history_timestamp < current_build_timestamp` across 6 groups: Code/AST blast radius (10), Dependency/Env drift (9), Historical/Author familiarity (9), Temporal/Flaky topology (8), Non-linear interactions (6), and Bayesian-smoothed entity target encodings (`m=10`) (3).
- **Dual-Dataset Ingestion** (`src/dataset_fetcher.py` mining live GitHub Actions runs across 5 repos — `psf/requests`, `pallets/flask`, `pytest-dev/pytest`, `tiangolo/fastapi`, `encode/httpx` — `1,006` genuine runs captured, plus TravisTorrent/Mendeley CSV adapter; and `src/data_generator.py` generating a deterministic `16,000`-build synthetic Gold 500 dataset, seed `42`).
- **Two-Stage Hierarchical Calibrated Ensemble** (`src/train_and_eval.py`, `src/model_wrapper.py`):
  - **Stage 1 (Binary Failure Detector):** 25-trial PR-AUC hyperparameter search (LightGBM) blended with `HistGradientBoostingClassifier` + isotonic/temperature calibration.
  - **Stage 2 (Failure Mode Specialist):** 3-class LightGBM trained on historical failures splitting `P(Any_Failure)` into `DETERMINISTIC_FAIL`, `ENV_DRIFT_FAIL`, and `FLAKY_FAIL`.
  - **Recall-Constrained Routing:** `Utility = alpha * Compute_Minutes_Saved - beta * Escaped_Deterministic_Failures` (`beta = 12 * alpha`, target `Deterministic Recall >= 0.85`, `FAIL_FAST` in `10–30%`).
- **2-Hop + Subword TIA Test Recommender** (`src/recommender.py`) combining snake_case/camelCase subword token overlap, exact stem/package overlap, 1-hop time-decayed co-failure, and 2-hop transitive co-change graphs (`likelihood / duration^0.35`).
- **File & Line-Level Crash Localization** (`src/localizer.py`) parsing unified git diff hunks in `< 5 ms` with tenant-scoped `(repo_slug, file_path, line_bucket_25)` failure heatmaps reinforced via `POST /feedback`.
- **Multi-Repo Onboarding & Strict GitHub Verification** (`src/saas_store.py`, `src/api.py`) supporting `UPSTASH_REDIS_URL` with SQLite fallback (`data/saas.db`), SHA-256 hashed `sk_live_...` workspace API keys, strict pre-flight GitHub verification (`404 REPO_NOT_FOUND`, `403 REPO_ACCESS_DENIED`, `502 GITHUB_UNREACHABLE`, optional `github_token`), repository deletion (`DELETE`), and runner-tailored GitHub Actions YAML generation (`pytest -x`, `npx jest --bail`, `dotnet test`, `go test -failfast`).
- **Zinc & Emerald Responsive SaaS UI** (`static/index.html`, `static/styles.css`, `static/app.js`) with Light/Dark toggle, desktop sidebar / mobile drawer, PR diff simulator, slide-over hotspot drawer, and Gold 500 benchmark/log viewer.

## Verified Holdout Benchmark Highlights (`reports/detailed_ml_report.md`)

| Metric | Real-World GitHub Holdout (`153` builds / `1,006` live runs) | Synthetic Gold 500 Holdout (`2,400` builds / `16,000` rows) |
| :--- | ---: | ---: |
| Failure PR-AUC | `0.3524` | `0.5964` |
| Macro 4-Class PR-AUC | `0.3478` | `0.5581` |
| Macro F1 | `0.3196` | `0.5252` |
| Failure-Catch Precision (`FAIL_FAST`) | `0.2000` | `0.5419` |
| Deterministic Recall | `1.0000` | `0.8309` |
| Calibrated Brier Score | `0.09528` (`temperature`) | `0.36775` (`isotonic`) |
| Compute Saved | `25.15 h` (`54.79%`) | `416.70 h` (`57.88%`) |
| MTTFF Reduction | `41.16%` | `39.71%` |
| TIA Top-5 Hit Rate | `100.00%` | `65.86%` |

## Quickstart

```bash
# 1. Install dependencies
make install

# 2. Fetch real GitHub Actions history (set GITHUB_TOKEN for 2,000+ runs)
python -m src.dataset_fetcher --repos psf/requests pallets/flask pytest-dev/pytest tiangolo/fastapi encode/httpx --limit 2100

# 3. Generate Gold 500 synthetic dataset (16,000 builds, seed 42)
python -m src.data_generator --rows 16000 --seed 42

# 4. Train two-stage ensembles, calibrate & generate Gold 500 benchmarks
make benchmark

# 5. Run all 78 unit, ML leakage, API, latency & Playwright E2E tests
pytest -v

# 6. Start SaaS API & Web Dashboard on port 7860
make serve
```

## Demo Credentials

- **Pre-seeded Workspace:** `demo-workspace`
- **Demo API Key:** `sk_live_demo_abh26_cld_g17_0001` (stored strictly as SHA-256 hash)

*Note: Multi-tenant authentication currently uses SHA-256 hashed workspace API keys (`X-API-Key`). JWT + 6-digit OTP user auth and predictive runner pre-scaling are planned future-scope enhancements.*

## Docker / Hugging Face Spaces

```bash
docker compose up --build
```
Dashboard & API available at `http://localhost:7860`.
