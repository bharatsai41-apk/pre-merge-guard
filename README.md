---
title: PreMerge Guard - CI/CD Failure Predictor
emoji: ⚡
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# ABH26-CLD-G17: Pre-Merge CI/CD Failure Predictor (AIOps in Software Delivery)

A complete, multi-tenant SaaS application and Gold 500 benchmark repository predicting pre-merge CI/CD failure outcomes (`PASS`, `DETERMINISTIC_FAIL`, `ENV_DRIFT_FAIL`, `FLAKY_FAIL`) with:

- **36-Parameter Strictly Leak-Free Feature Engine** (`src/features.py`) enforcing `history_timestamp < current_build_timestamp` (<15 ms per PR).
- **Dual-Dataset Ingestion** (`src/dataset_fetcher.py` for GitHub Actions REST API + TravisTorrent/Mendeley CSV dumps, and `src/data_generator.py` for deterministic 16,000-build synthetic Gold 500 dataset).
- **4-Class Calibrated LightGBM + Utility-Optimal Tiered Routing** (`src/train_and_eval.py`) optimizing `Utility = alpha * Compute_Minutes_Saved - beta * Escaped_Deterministic_Failures` (`beta = 10 * alpha`).
- **Tenant-Scoped TIA Test Recommender** (`src/recommender.py`) combining path matching with a time-decayed file-to-test co-failure graph for `pytest --exitfirst`.
- **Gold 500 Benchmark Suite** (`src/benchmarks.py`) generating `reports/benchmark_results.json`, `reports/summary.md`, and `reports/detailed_ml_report.md`.
- **Multi-Tenant FastAPI SaaS Backend + Tailwind/Chart.js Dashboard** (`src/saas_store.py`, `src/api.py`, `static/index.html`) supporting `UPSTASH_REDIS_URL` with local SQLite fallback (`data/saas.db`).

## Quickstart

```bash
# 1. Install dependencies
make install

# 2. Fetch real GitHub Actions history (with graceful offline/rate-limit fallback)
python -m src.dataset_fetcher --repos psf/requests pallets/flask --limit 600

# 3. Generate Gold 500 synthetic dataset (16,000 builds, seed 42)
python -m src.data_generator --rows 16000 --seed 42

# 4. Train dual models, calibrate, optimize thresholds & build benchmark reports
make benchmark

# 5. Run 50+ ML & engineering self-audit tests
pytest -v

# 6. Start SaaS API & Web Dashboard on port 7860
make serve
```

## Demo Credentials

- **Pre-seeded Workspace:** `demo-workspace`
- **Demo API Key:** `sk_live_demo_abh26_cld_g17_0001` (stored strictly as SHA-256 hash)

## Docker

```bash
docker compose up --build
```
Dashboard & API available at `http://localhost:7860`.
