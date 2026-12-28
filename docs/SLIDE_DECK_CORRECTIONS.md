# Slide Deck Corrections — Team TECHVERSE (`ABH26-CLD-G17`)

Exact find-and-replace updates so your presentation matches the live prototype in `c:\Users\Bhara\ci-cd-project` with zero judge-QA contradictions:

## Slide 1 — Title (OK ✅)
- Already accurate: `TECHVERSE`, `Pre-Merge CI/CD Failure Predictor (ABH26-CLD-G17)`, `Cloud & DevOps`, and all 4 member IDs/names.

## Slide 3 — `THE CHOICE`
- **Replace:** `42 signals from diff metadata and history, with no repo cloning.`
- **With:** `45 leak-free signals (6 groups) from diff metadata and history, with no repo cloning.`

## Slide 4 — `THE ENGINE`
- **Replace:** `2. Features: 42 leak-free signals in 4 groups`
- **With:** `2. Features: 45 leak-free signals in 6 groups`
- **Add to Feature groups:** `Non-linear interactions (6)` and `Bayesian-smoothed entity encodings (3, m=10)`
- **Replace:** `4-class calibrated ML ensemble`
- **With:** `Two-Stage Hierarchical calibrated ensemble (LightGBM + HistGradientBoosting)`
- **Replace:** `Test Impact Analysis: co-failure graph feeds pytest -x`
- **With:** `2-hop + subword TIA graph feeds pytest -x / jest --bail / dotnet / go test`
- **Replace:** `JWT, OTP, workspace API keys`
- **With:** `SHA-256 workspace API keys (JWT + OTP planned)`
- **Replace:** `Data: psf/requests, pallets/flask, pytest, fastapi histories + 16,000-build Gold 500 benchmark`
- **With:** `Data: 1,006 live runs (requests, flask, pytest, fastapi, httpx) + 16,000-build Gold 500 benchmark`
- **Optional highlight to add:** `Strict pre-flight GitHub repo verification (404/403/502) + 1-click workflow YAML`

## Slide 6 — `THE BREACH`
- **Replace:** `Reproducibility: 50+ automated pytest and Playwright tests`
- **With:** `Reproducibility: 78 passing pytest and Playwright E2E tests (Mobile/Tablet/Desktop)`
- **Optional verified numbers strip (from `reports/detailed_ml_report.md`):**
  - `Gold 500:` `57.9%` compute saved (`416.7 h`) · `39.7%` MTTFF cut · `0.596` Failure PR-AUC · `0.368` Brier · `93.1%` silent dep-bump protection
  - `Real GitHub (1,006 runs):` `54.8%` compute saved · `41.2%` MTTFF cut · `100%` Det Recall · `100%` TIA Top-5
- **Keep clearly labeled as planned:** `Next: workload forecasting and pre-scaling (planned)` and `JWT + 6-digit OTP auth (planned)`.
