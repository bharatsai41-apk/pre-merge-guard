"""FastAPI multi-tenant SaaS backend for ABH26-CLD-G17 Pre-Merge CI/CD Failure Predictor."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    ALL_FEATURES,
    AVG_FULL_SUITE_MINUTES,
    BENCHMARK_RESULTS_PATH,
    CALIBRATOR_PATH,
    CLASSES,
    DEFAULT_PUBLIC_URL,
    FAIL_FAST_TIA_MINUTES,
    FAST_TRACK_MINUTES,
    HGB_MODEL_PATH,
    MODEL_PATH,
    STAGE1_HGB_PATH,
    STAGE1_MODEL_PATH,
    STAGE2_MODEL_PATH,
    STATIC_DIR,
    SYNTHETIC_CSV_PATH,
    THRESHOLDS_PATH,
    TRAINING_LOG_PATH,
)
from src.dataset_fetcher import (
    GitHubVerificationError,
    extract_diff_signals_from_text,
    fetch_github_repo_runs,
    normalize_github_token,
    normalize_repo_slug,
    verify_github_repo,
)
from src.features import LeakFreeFeatureState, compute_single_pr_features
from src.github_webhook import (
    DEFAULT_WORKFLOW_FILE,
    dispatch_ci_workflow,
    fetch_pr_files_from_github,
    format_pr_status_description,
    post_github_commit_status,
    verify_webhook_signature,
)
from src.localizer import localize_crash_hotspots
from src.recommender import TestImpactRecommender
from src.saas_store import DEMO_TENANT_ID, SaaSStore
from src.train_and_eval import compute_risk_score, explain_prediction_contributions, predict_calibrated_proba

logger = logging.getLogger("abh26.api")


class AppState:
    """In-memory ML runtime state loaded once during lifespan for <30 ms inference."""

    def __init__(self) -> None:
        self.booster: lgb.Booster | None = None
        self.stage2_booster: lgb.Booster | None = None
        self.hgb_model: Any | None = None
        self.blend_weight_lgb: float = 1.0
        self.calibrator: Any | None = None
        self.thresholds: dict[str, Any] = {"tau_low": 0.22, "tau_high": 0.32}
        self.feature_state: LeakFreeFeatureState = LeakFreeFeatureState()
        self.recommender: TestImpactRecommender = TestImpactRecommender()
        self.store: SaaSStore = SaaSStore()
        self.loaded: bool = False

    def load(self) -> None:
        s1_path = STAGE1_MODEL_PATH if STAGE1_MODEL_PATH.exists() else MODEL_PATH
        if s1_path.exists():
            self.booster = lgb.Booster(model_file=str(s1_path))
        if STAGE2_MODEL_PATH.exists():
            self.stage2_booster = lgb.Booster(model_file=str(STAGE2_MODEL_PATH))
        h_path = STAGE1_HGB_PATH if STAGE1_HGB_PATH.exists() else HGB_MODEL_PATH
        if h_path.exists():
            self.hgb_model = joblib.load(h_path)
        if CALIBRATOR_PATH.exists():
            self.calibrator = joblib.load(CALIBRATOR_PATH)
        if THRESHOLDS_PATH.exists():
            self.thresholds = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
            self.blend_weight_lgb = float(self.thresholds.get("blend_weight_lgb", 1.0))
        if SYNTHETIC_CSV_PATH.exists() and self.feature_state.global_builds == 0:
            try:
                warm_df = pd.read_csv(SYNTHETIC_CSV_PATH).tail(2000)
                self.recommender.fit_from_dataframe(warm_df)
                for rec in warm_df.to_dict(orient="records"):
                    self.feature_state.commit_record(rec)
            except Exception as exc:
                logger.warning("State warm-up skipped: %s", exc)
        self.store.ensure_demo_workspace(
            tau_low=float(self.thresholds.get("tau_low", 0.22)),
            tau_high=float(self.thresholds.get("tau_high", 0.32)),
        )
        self.loaded = self.booster is not None


runtime = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.load()
    yield


app = FastAPI(
    title="ABH26-CLD-G17 Pre-Merge CI/CD Failure Predictor",
    description="Multi-tenant AIOps SaaS with 4-class calibrated LightGBM, file/line crash localization, multi-repo onboarding, and TIA ranking.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _require_tenant(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> str:
    if not runtime.loaded:
        runtime.load()
    # Allow keyless requests (no CI_PREDICTOR_API_KEY secret required) to route to demo-workspace.
    # Still reject explicitly invalid non-empty keys and preserve multi-tenant isolation when keys are used.
    if x_api_key is None or not x_api_key.strip():
        return DEMO_TENANT_ID
    tenant_id = runtime.store.resolve_tenant_by_api_key(x_api_key)
    if tenant_id is None:
        raise HTTPException(status_code=401, detail="Invalid X-API-Key header")
    return tenant_id


def _ingest_repo_history_background(
    tenant_id: str,
    repo_id: str,
    repo_slug: str,
    github_token: str | None = None,
) -> None:
    """Background task fetching historical GitHub Actions runs to seed rolling rates & TIA map."""
    try:
        rows = fetch_github_repo_runs(
            repo=repo_slug,
            limit=80,
            timeout=8,
            fetch_commit_diffs=False,
            github_token=github_token,
        )
        ingested = 0
        for row in rows:
            rec = dict(row)
            rec["tenant_id"] = tenant_id
            runtime.feature_state.commit_record(rec)
            try:
                files = json.loads(rec.get("files_changed", "[]"))
                failing = json.loads(rec.get("failing_test_ids", "[]"))
                durs = json.loads(rec.get("test_durations", "{}"))
            except Exception:
                files, failing, durs = [], [], {}
            runtime.recommender.record_build(
                tenant_id=tenant_id,
                files_changed=files,
                failing_test_ids=failing,
                timestamp=rec.get("timestamp"),
                test_durations=durs,
                outcome=str(rec.get("outcome", "PASS")),
            )
            if rec.get("outcome") != "PASS" and files:
                runtime.store.reinforce_line_heatmap(
                    tenant_id=tenant_id,
                    repo_slug=repo_slug,
                    file_path=files[0],
                    line_number=12,
                    outcome=str(rec.get("outcome", "DETERMINISTIC_FAIL")),
                )
            ingested += 1
        runtime.store.update_repo_sync_status(tenant_id=tenant_id, repo_id=repo_id, builds_ingested=ingested, status="READY")
    except Exception as exc:
        logger.warning("Background sync for %s encountered error: %s", repo_slug, exc)
        runtime.store.update_repo_sync_status(tenant_id=tenant_id, repo_id=repo_id, builds_ingested=0, status="READY")


def _generate_tailored_workflow_yaml(repo_slug: str, test_runner: str, mode: str = "pull_request") -> str:
    """Generate a copy-ready ``.github/workflows/pre_merge_gate.yml`` tailored to the repo's runner.

    Modes:
      - ``pull_request`` (default, simplest): Native 2-job GitHub Actions workflow — NO webhook or PAT required.
      - ``webhook`` (advanced): Zero-runner ``workflow_dispatch`` workflow triggered by ``POST /webhooks/github``.
    """
    runner_cmds = {
        "pytest": {
            "setup": (
                "      - uses: actions/setup-python@v5\n"
                "        with:\n"
                "          python-version: '3.11'\n"
                "      - name: Install Python dependencies\n"
                "        run: |\n"
                "          python -m pip install --upgrade pip pytest\n"
                "          [ -f requirements.txt ] && pip install -r requirements.txt || true"
            ),
            "fast": "if [ -n \"$EXISTING\" ]; then pytest -x -q $EXISTING || [ $? -eq 5 ]; else pytest -x -q || [ $? -eq 5 ]; fi",
            "fail_fast": "if [ -n \"$EXISTING\" ]; then pytest -x -q $EXISTING || [ $? -eq 5 ]; else pytest -x -q || [ $? -eq 5 ]; fi",
            "full": "pytest -v || [ $? -eq 5 ]",
        },
        "jest": {
            "setup": (
                "      - uses: actions/setup-node@v4\n"
                "        with:\n"
                "          node-version: '20'\n"
                "      - name: Install Node dependencies\n"
                "        run: |\n"
                "          if [ -f package-lock.json ]; then npm ci; elif [ -f package.json ]; then npm install; fi"
            ),
            "fast": "if [ -f package.json ]; then if [ -n \"$EXISTING\" ]; then npx jest --bail --passWithNoTests $EXISTING; else npx jest --bail --passWithNoTests; fi; else echo 'No package.json found — skipping jest.'; fi",
            "fail_fast": "if [ -f package.json ]; then if [ -n \"$EXISTING\" ]; then npx jest --bail --passWithNoTests $EXISTING; else npx jest --bail --passWithNoTests; fi; else echo 'No package.json found — skipping jest.'; fi",
            "full": "if [ -f package.json ]; then npx jest --passWithNoTests; else echo 'No package.json found — skipping jest.'; fi",
        },
        "dotnet": {
            "setup": "      - uses: actions/setup-dotnet@v4\n        with:\n          dotnet-version: '8.0.x'",
            "fast": "if ls *.sln *.csproj **/*.csproj 1>/dev/null 2>&1; then dotnet test --verbosity minimal; else echo 'No .NET project/test file found — skipping dotnet test.'; fi",
            "fail_fast": "if ls *.sln *.csproj **/*.csproj 1>/dev/null 2>&1; then dotnet test --blame-hang-timeout 2m --verbosity normal; else echo 'No .NET project/test file found — skipping dotnet test.'; fi",
            "full": "if ls *.sln *.csproj **/*.csproj 1>/dev/null 2>&1; then dotnet test; else echo 'No .NET project/test file found — skipping dotnet test.'; fi",
        },
        "go": {
            "setup": "      - uses: actions/setup-go@v5\n        with:\n          go-version: '1.22'",
            "fast": "if [ -f go.mod ]; then go test -failfast -short ./...; else echo 'No go.mod found — skipping go test.'; fi",
            "fail_fast": "if [ -f go.mod ]; then go test -failfast -v ./...; else echo 'No go.mod found — skipping go test.'; fi",
            "full": "if [ -f go.mod ]; then go test ./...; else echo 'No go.mod found — skipping go test.'; fi",
        },
    }
    cfg = runner_cmds.get(test_runner, runner_cmds["pytest"])

    if mode == "webhook":
        return f"""name: Pre-Merge CI/CD Failure Gate ({repo_slug})

# Advanced zero-runner pre-build architecture:
# Configure a GitHub pull_request webhook pointing to:
#   POST {DEFAULT_PUBLIC_URL}/webhooks/github
# PreMerge Guard scores the PR via GitHub REST API diffs in <30 ms BEFORE any
# runner starts, posts a commit status check, and dispatches this workflow
# with the chosen routing_tier, recommended_tests, prediction_id, pr_number, and pr_sha.
on:
  workflow_dispatch:
    inputs:
      routing_tier:
        description: "Pre-build routing tier (FAST_TRACK, STANDARD, FAIL_FAST)"
        required: true
        type: choice
        options: [FAST_TRACK, STANDARD, FAIL_FAST]
      recommended_tests:
        description: "Space-separated TIA tests selected before runner startup"
        required: false
        default: ""
        type: string
      prediction_id:
        description: "PreMerge Guard prediction ID for feedback loop"
        required: true
        type: string
      pr_number:
        description: "Pull request number (supports fork PR checkouts)"
        required: false
        default: ""
        type: string
      pr_sha:
        description: "Pull request head commit SHA to test"
        required: false
        default: ""
        type: string

jobs:
  execute-routed-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Switch to PR head commit (supports fork PRs)
        if: inputs.pr_number != '' || inputs.pr_sha != ''
        run: |
          if [ -n "${{{{ inputs.pr_number }}}}" ]; then
            git fetch origin "refs/pull/${{{{ inputs.pr_number }}}}/head:pr-head" && git checkout pr-head
          elif [ -n "${{{{ inputs.pr_sha }}}}" ]; then
            git checkout "${{{{ inputs.pr_sha }}}}"
          fi

{cfg["setup"]}

      - name: Resolve existing TIA test targets
        id: tia
        run: |
          EXISTING=""
          for t in ${{{{ inputs.recommended_tests }}}}; do
            FILE_PART="${{t%%::*}}"
            [ -e "$FILE_PART" ] && EXISTING="$EXISTING $t"
          done
          echo "targets=$(echo "$EXISTING" | xargs)" >> "$GITHUB_OUTPUT"

      - name: FAST_TRACK targeted verification ({test_runner})
        if: inputs.routing_tier == 'FAST_TRACK'
        run: |
          EXISTING="${{{{ steps.tia.outputs.targets }}}}"
          {cfg["fast"]}

      - name: FAIL_FAST high-risk execution ({test_runner})
        if: inputs.routing_tier == 'FAIL_FAST'
        run: |
          EXISTING="${{{{ steps.tia.outputs.targets }}}}"
          {cfg["fail_fast"]}

      - name: STANDARD full test suite ({test_runner})
        if: inputs.routing_tier == 'STANDARD'
        run: |
          {cfg["full"]}

      - name: Report outcome & update PR commit status
        if: always()
        env:
          PREDICTOR_URL: ${{{{ vars.PREDICTOR_URL || '{DEFAULT_PUBLIC_URL}' }}}}
          RUN_URL: ${{{{ github.server_url }}}}/${{{{ github.repository }}}}/actions/runs/${{{{ github.run_id }}}}
        run: |
          OUTCOME="PASS"
          [ "${{{{ job.status }}}}" != "success" ] && OUTCOME="DETERMINISTIC_FAIL"
          curl -sf -X POST "${{PREDICTOR_URL}}/feedback" \\
            -H "Content-Type: application/json" \\
            -d "{{\\"prediction_id\\":\\"${{{{ inputs.prediction_id }}}}\\",\\"actual_outcome\\":\\"$OUTCOME\\",\\"run_url\\":\\"$RUN_URL\\"}}" || true
"""

    return f"""name: PreMerge Guard — PR Risk Gate ({repo_slug})

# Single self-contained workflow file (NO webhook, NO PAT, NO API key needed):
#   Commit ONLY this file to .github/workflows/pre_merge_gate.yml on main/master.
#   (Optional repo variable: PREMERGE_SKIP_FAST_TRACK=true to skip Job 2 on FAST_TRACK PRs)
on:
  pull_request:
    branches: [main, master]
    types: [opened, synchronize, reopened]

permissions:
  contents: read
  pull-requests: read

env:
  PREDICTOR_URL: ${{{{ vars.PREDICTOR_URL || '{DEFAULT_PUBLIC_URL}' }}}}

jobs:
  risk-gate:
    name: 1. PreMerge Risk Gate
    runs-on: ubuntu-latest
    timeout-minutes: 5
    outputs:
      routing_tier: ${{{{ steps.predict.outputs.routing_tier }}}}
      recommended_tests: ${{{{ steps.predict.outputs.recommended_tests }}}}
      prediction_id: ${{{{ steps.predict.outputs.prediction_id }}}}

    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Score PR & localize crash hotspots
        id: predict
        run: |
          BASE="${{{{ github.event.pull_request.base.sha }}}}"
          HEAD="${{{{ github.event.pull_request.head.sha }}}}"
          git fetch --no-tags origin "$BASE" "$HEAD" 2>/dev/null || true

          DIFF=$(git diff -U3 "$BASE" "$HEAD" 2>/dev/null | tr -d '\\000' | head -c 60000 | jq -Rs .)
          FILES=$(git diff --name-only "$BASE" "$HEAD" 2>/dev/null | jq -R -s -c 'split("\\n") | map(select(length > 0))')
          [ -z "$FILES" ] && FILES='[]'
          ADD=$(git diff --numstat "$BASE" "$HEAD" 2>/dev/null | awk '$1 ~ /^[0-9]+$/ {{s+=$1}} END {{print s+0}}')
          DEL=$(git diff --numstat "$BASE" "$HEAD" 2>/dev/null | awk '$2 ~ /^[0-9]+$/ {{s+=$2}} END {{print s+0}}')
          PAYLOAD=$(jq -n \\
            --arg repo "{repo_slug}" \\
            --arg branch "${{{{ github.head_ref }}}}" \\
            --arg author "${{{{ github.actor }}}}" \\
            --arg sha "$HEAD" \\
            --argjson files "$FILES" \\
            --argjson adds "${{ADD:-0}}" \\
            --argjson dels "${{DEL:-0}}" \\
            --argjson diff "${{DIFF:-\\"\\"}}" \\
            '{{repo_slug:$repo, branch:$branch, author:$author, commit_sha:$sha, files_changed:$files, lines_added:$adds, lines_deleted:$dels, diff:$diff}}')

          # Retries automatically to handle Render free-tier cold starts
          RESP=$(curl -sS --retry 4 --retry-delay 5 --retry-all-errors --max-time 60 \\
            -X POST "${{PREDICTOR_URL}}/predict" \\
            -H "Content-Type: application/json" \\
            -d "$PAYLOAD" || true)

          echo "$RESP" | jq . 2>/dev/null || echo "$RESP"

          TIER=$(echo "$RESP" | jq -r '.routing_tier // "STANDARD"' 2>/dev/null || echo "STANDARD")
          TESTS=$(echo "$RESP" | jq -r '(.recommended_tests // []) | join(" ")' 2>/dev/null || echo "")
          PRED_ID=$(echo "$RESP" | jq -r '.prediction_id // ""' 2>/dev/null || echo "")
          RISK=$(echo "$RESP" | jq -r 'if .risk_score != null then ((.risk_score * 1000 | round) / 10 | tostring) else "N/A" end' 2>/dev/null || echo "N/A")
          SAVED=$(echo "$RESP" | jq -r '.estimated_minutes_saved // 0' 2>/dev/null || echo "0")
          echo "routing_tier=$TIER" >> "$GITHUB_OUTPUT"
          echo "recommended_tests=$TESTS" >> "$GITHUB_OUTPUT"
          echo "prediction_id=$PRED_ID" >> "$GITHUB_OUTPUT"
          {{
            echo "### PreMerge Guard Prediction"
            echo "| Metric | Value |"
            echo "| :--- | :--- |"
            echo "| **Routing Tier** | $TIER |"
            echo "| **Failure Risk** | ${{RISK}}% |"
            echo "| **Est. Minutes Saved** | ${{SAVED}} min |"
            echo ""
            echo "#### Suspected Crash Hotspots"
            echo "$RESP" | jq -r '(.suspected_hotspots // []) | if length == 0 then "- None flagged" else map("- \\(.file) : L\\(.start_line)–L\\(.end_line) — **\\(.line_risk_score)/100** (\\(.crash_category)): \\(.reason)") | join("\\n") end' 2>/dev/null || echo "- Unavailable"
          }} >> "$GITHUB_STEP_SUMMARY"

  execute-routed-tests:
    name: 2. Execute Routed Tests (${{{{ needs.risk-gate.outputs.routing_tier }}}})
    needs: risk-gate
    if: needs.risk-gate.outputs.routing_tier != 'FAST_TRACK' || vars.PREMERGE_SKIP_FAST_TRACK != 'true'
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4

{cfg["setup"]}

      - name: Resolve existing TIA test targets
        id: tia
        run: |
          EXISTING=""
          for t in ${{{{ needs.risk-gate.outputs.recommended_tests }}}}; do
            FILE_PART="${{t%%::*}}"
            [ -e "$FILE_PART" ] && EXISTING="$EXISTING $t"
          done
          echo "targets=$(echo "$EXISTING" | xargs)" >> "$GITHUB_OUTPUT"

      - name: FAST_TRACK targeted verification ({test_runner})
        if: needs.risk-gate.outputs.routing_tier == 'FAST_TRACK'
        run: |
          EXISTING="${{{{ steps.tia.outputs.targets }}}}"
          {cfg["fast"]}

      - name: FAIL_FAST high-risk execution ({test_runner})
        if: needs.risk-gate.outputs.routing_tier == 'FAIL_FAST'
        run: |
          EXISTING="${{{{ steps.tia.outputs.targets }}}}"
          {cfg["fail_fast"]}

      - name: STANDARD full test suite ({test_runner})
        if: needs.risk-gate.outputs.routing_tier == 'STANDARD'
        run: |
          {cfg["full"]}

      - name: Report outcome feedback
        if: always() && needs.risk-gate.outputs.prediction_id != ''
        env:
          RUN_URL: ${{{{ github.server_url }}}}/${{{{ github.repository }}}}/actions/runs/${{{{ github.run_id }}}}
        run: |
          OUTCOME="PASS"
          [ "${{{{ job.status }}}}" != "success" ] && OUTCOME="DETERMINISTIC_FAIL"
          curl -sf --retry 3 --retry-delay 5 --max-time 30 \\
            -X POST "${{PREDICTOR_URL}}/feedback" \\
            -H "Content-Type: application/json" \\
            -d "{{\\"prediction_id\\":\\"${{{{ needs.risk-gate.outputs.prediction_id }}}}\\",\\"actual_outcome\\":\\"$OUTCOME\\",\\"run_url\\":\\"$RUN_URL\\"}}" || true
"""


# === Request Schemas ===


class CreateWorkspaceRequest(BaseModel):
    tenant_id: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(..., min_length=2, max_length=120)
    tau_low: float = Field(default=0.12, ge=0.0, le=0.9)
    tau_high: float = Field(default=0.55, ge=0.05, le=1.0)
    avg_suite_minutes: float = Field(default=AVG_FULL_SUITE_MINUTES, gt=0.0, le=240.0)
    cost_per_compute_hour: float = Field(default=1.20, gt=0.0, le=500.0)


class UpdateWorkspaceSettingsRequest(BaseModel):
    name: str | None = None
    tau_low: float | None = Field(default=None, ge=0.0, le=0.95)
    tau_high: float | None = Field(default=None, ge=0.05, le=1.0)
    avg_suite_minutes: float | None = Field(default=None, gt=0.0, le=240.0)
    cost_per_compute_hour: float | None = Field(default=None, gt=0.0, le=500.0)


class CreateApiKeyRequest(BaseModel):
    label: str = Field(default="ci-runner-key", min_length=1, max_length=64)


class ConnectRepoRequest(BaseModel):
    repo_slug: str = Field(..., min_length=3, max_length=256)
    test_runner: str = Field(default="pytest")
    run_sync: bool = Field(default=True)
    github_token: str | None = Field(default=None, max_length=512)


class PredictRequest(BaseModel):
    repo: str = Field(default="demo-org/payments-api")
    repo_slug: str | None = Field(default=None)
    branch: str = Field(default="feat/pr-check")
    author: str = Field(default="alice")
    commit_sha: str = Field(default="head")
    timestamp: str | None = None
    diff: str | None = Field(default=None, description="Optional unified git diff for line-level crash localization")
    files_changed: list[str] = Field(default_factory=list)
    file_additions: dict[str, int] = Field(default_factory=dict)
    file_deletions: dict[str, int] = Field(default_factory=dict)
    lines_added: int = Field(default=0, ge=0)
    lines_deleted: int = Field(default=0, ge=0)
    reviewer_approval_count: int = Field(default=0, ge=0)
    branch_commits_behind_main: int = Field(default=0, ge=0)
    pr_commit_burst_rate: float = Field(default=1.0, ge=0.0)
    concurrency_keyword_delta: int = Field(default=0)
    serialization_or_query_diff_flag: int | None = None
    error_handling_block_delta: int = Field(default=0)
    public_api_or_schema_touched: int | None = None
    semver_major_jump_count: int = Field(default=0, ge=0)
    transitive_dependency_count_delta: int = Field(default=0)
    pinned_vs_floating_version_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    build_script_or_compiler_flag_changed: int | None = None
    env_or_config_schema_changed: int | None = None
    feature_overrides: dict[str, float] | None = None


class FeedbackRequest(BaseModel):
    prediction_id: str
    actual_outcome: str = Field(..., pattern=r"^(PASS|DETERMINISTIC_FAIL|ENV_DRIFT_FAIL|FLAKY_FAIL)$")
    actual_duration_sec: float | None = Field(default=None, ge=0.0)
    files_changed: list[str] = Field(default_factory=list)
    failing_test_ids: list[str] = Field(default_factory=list)
    failed_file: str | None = Field(default=None)
    failed_line: int | None = Field(default=None, ge=1)
    run_url: str | None = Field(default=None, max_length=512)


# === Endpoints ===


@app.get("/", include_in_schema=False)
def serve_dashboard():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "Dashboard not found; static/index.html missing."}, status_code=404)
    return FileResponse(str(index_path))


@app.get("/health")
def health_check() -> dict[str, Any]:
    if not runtime.loaded:
        runtime.load()
    return {
        "status": "ok" if runtime.booster is not None else "degraded",
        "model_loaded": runtime.booster is not None,
        "calibrator_loaded": runtime.calibrator is not None,
        "storage_backend": runtime.store.backend_mode,
        "storage_durable": runtime.store.storage_durable,
        "feature_count": len(ALL_FEATURES),
        "default_thresholds": {
            "tau_low": runtime.thresholds.get("tau_low", 0.22),
            "tau_high": runtime.thresholds.get("tau_high", 0.32),
        },
        "demo_tenant": DEMO_TENANT_ID,
    }


@app.post("/api/workspaces", status_code=201)
def create_workspace(payload: CreateWorkspaceRequest) -> dict[str, Any]:
    try:
        return runtime.store.create_workspace(
            tenant_id=payload.tenant_id,
            name=payload.name,
            tau_low=payload.tau_low,
            tau_high=payload.tau_high,
            avg_suite_minutes=payload.avg_suite_minutes,
            cost_per_compute_hour=payload.cost_per_compute_hour,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/workspaces/{tenant_id}/overview")
def get_workspace_overview(
    tenant_id: str,
    limit: int = Query(default=30, ge=1, le=5000),
    repo_slug: str | None = Query(default=None),
) -> dict[str, Any]:
    try:
        return runtime.store.get_workspace_overview(tenant_id=tenant_id, limit=limit, repo_slug=repo_slug)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.patch("/api/workspaces/{tenant_id}/settings")
def update_workspace_settings(tenant_id: str, payload: UpdateWorkspaceSettingsRequest) -> dict[str, Any]:
    try:
        ws = runtime.store.update_workspace_settings(
            tenant_id=tenant_id,
            tau_low=payload.tau_low,
            tau_high=payload.tau_high,
            avg_suite_minutes=payload.avg_suite_minutes,
            cost_per_compute_hour=payload.cost_per_compute_hour,
            name=payload.name,
        )
        return {"workspace": ws}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/workspaces/{tenant_id}/keys", status_code=201)
def create_workspace_key(tenant_id: str, payload: CreateApiKeyRequest) -> dict[str, Any]:
    try:
        return runtime.store.create_api_key(tenant_id=tenant_id, label=payload.label)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/workspaces/{tenant_id}/repos", status_code=201)
def connect_repository(
    tenant_id: str,
    payload: ConnectRepoRequest,
    background_tasks: BackgroundTasks,
):
    if runtime.store.get_workspace(tenant_id) is None:
        raise HTTPException(status_code=404, detail=f"Workspace '{tenant_id}' not found")

    slug = normalize_repo_slug(payload.repo_slug)
    # Strictly use user-supplied PAT (never fall back to any server GITHUB_TOKEN env var)
    token = normalize_github_token(payload.github_token) or None

    # Strict pre-flight GitHub verification (never persist non-existent/unreachable repos)
    try:
        verification = verify_github_repo(repo_slug=slug, github_token=token, timeout=8.0)
        canonical_slug = str(verification.get("repo_slug") or slug)
    except GitHubVerificationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error_code": exc.error_code, "message": exc.message},
        )

    try:
        repo_rec = runtime.store.create_connected_repo(
            tenant_id=tenant_id,
            repo_slug=canonical_slug,
            test_runner=payload.test_runner,
            github_token=token,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # If user re-synced an existing private repo without re-typing their PAT, reuse the repo's saved user PAT
    sync_token = token or runtime.store.get_repo_github_token(tenant_id, repo_rec["repo_id"])
    if payload.run_sync:
        background_tasks.add_task(
            _ingest_repo_history_background,
            tenant_id,
            repo_rec["repo_id"],
            repo_rec["repo_slug"],
            sync_token,
        )
    return repo_rec


@app.delete("/api/workspaces/{tenant_id}/repos/{repo_id}")
def delete_repository(tenant_id: str, repo_id: str) -> dict[str, Any]:
    removed = runtime.store.delete_connected_repo(tenant_id=tenant_id, repo_id=repo_id)
    if removed is None:
        raise HTTPException(
            status_code=404,
            detail=f"Connected repo '{repo_id}' not found for tenant '{tenant_id}'",
        )
    return {"status": "deleted", "repo_id": repo_id, "repo_slug": removed["repo_slug"]}


@app.get("/api/workspaces/{tenant_id}/repos")
def list_repositories(tenant_id: str):
    try:
        repos = runtime.store.list_connected_repos(tenant_id=tenant_id)
        return JSONResponse(
            content={
                "tenant_id": tenant_id,
                "repos": repos,
                "backend_mode": runtime.store.backend_mode,
                "storage_durable": runtime.store.storage_durable,
            },
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/workspaces/{tenant_id}/repos/{repo_id}/workflow")
def get_repo_workflow(
    tenant_id: str,
    repo_id: str,
    mode: str = Query(default="pull_request", pattern=r"^(pull_request|webhook)$"),
) -> dict[str, Any]:
    repo_rec = runtime.store.get_connected_repo(tenant_id=tenant_id, repo_id=repo_id)
    if repo_rec is None:
        raise HTTPException(status_code=404, detail=f"Connected repo '{repo_id}' not found for tenant '{tenant_id}'")
    yaml_content = _generate_tailored_workflow_yaml(
        repo_slug=repo_rec["repo_slug"],
        test_runner=repo_rec["test_runner"],
        mode=mode,
    )
    return {
        "repo_id": repo_id,
        "repo_slug": repo_rec["repo_slug"],
        "test_runner": repo_rec["test_runner"],
        "mode": mode,
        "filename": ".github/workflows/pre_merge_gate.yml",
        "yaml": yaml_content,
    }


def _infer_runner_from_files(files: list[str]) -> str:
    exts = {("." + f.rsplit(".", 1)[-1].lower()) for f in files if "." in f}
    if exts & {".cs", ".csproj", ".sln"}:
        return "dotnet"
    if exts & {".go"}:
        return "go"
    if exts & {".ts", ".tsx", ".js", ".jsx", ".mjs"}:
        return "jest"
    return "pytest"


def _run_prediction(payload: PredictRequest, tenant_id: str, *, mark_webhook: bool = True) -> dict[str, Any]:
    """Core <30 ms prediction pipeline shared by ``POST /predict`` and ``POST /webhooks/github``."""
    t0 = time.perf_counter()
    if runtime.booster is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded. Run training pipeline first.")

    ws = runtime.store.get_workspace(tenant_id)
    if ws is None:
        raise HTTPException(status_code=404, detail=f"Workspace '{tenant_id}' not found")

    effective_repo = (payload.repo_slug or payload.repo or "demo-org/payments-api").strip().strip("/")
    now_iso = payload.timestamp or datetime.now(timezone.utc).isoformat()
    record = payload.model_dump()
    record["tenant_id"] = tenant_id
    record["repo"] = effective_repo
    record["timestamp"] = now_iso

    # Auto-extract code/env/AST signals from raw unified diff whenever caller did not explicitly override them
    if payload.diff:
        diff_signals = extract_diff_signals_from_text(payload.diff)
        explicit_fields = payload.model_fields_set
        if not record.get("files_changed") and diff_signals.get("files_changed"):
            record["files_changed"] = diff_signals["files_changed"]
        for sig_key in (
            "concurrency_keyword_delta",
            "serialization_or_query_diff_flag",
            "error_handling_block_delta",
            "public_api_or_schema_touched",
            "semver_major_jump_count",
            "build_script_or_compiler_flag_changed",
            "env_or_config_schema_changed",
        ):
            if sig_key not in explicit_fields or record.get(sig_key) is None:
                record[sig_key] = diff_signals.get(sig_key, record.get(sig_key))

    feats = compute_single_pr_features(record, state=runtime.feature_state)
    if payload.feature_overrides:
        for k, v in payload.feature_overrides.items():
            if k in feats and np.isfinite(float(v)):
                feats[k] = float(v)

    feat_arr = np.array([[feats[name] for name in ALL_FEATURES]], dtype=float)
    probs = predict_calibrated_proba(
        runtime.booster,
        runtime.calibrator,
        feat_arr,
        hgb_model=runtime.hgb_model,
        blend_weight=runtime.blend_weight_lgb,
        stage2_booster=runtime.stage2_booster,
    )[0]
    risk = float(compute_risk_score(probs.reshape(1, -1))[0])

    tau_low = float(ws["tau_low"])
    tau_high = float(ws["tau_high"])
    avg_suite = float(ws["avg_suite_minutes"])

    if risk < tau_low:
        routing_tier = "FAST_TRACK"
        est_saved = max(0.0, avg_suite - FAST_TRACK_MINUTES)
    elif risk >= tau_high:
        routing_tier = "FAIL_FAST"
        est_saved = max(0.0, avg_suite - FAIL_FAST_TIA_MINUTES)
    else:
        routing_tier = "STANDARD"
        est_saved = 0.0

    prob_map = {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))}
    explain_cls = int(1 + np.argmax(probs[1:]))
    top_risk_factors = explain_prediction_contributions(
        runtime.booster, feat_arr, feature_names=ALL_FEATURES, predicted_class_idx=explain_cls, top_k=5
    )

    recommended_tests = runtime.recommender.recommend(
        tenant_id=tenant_id,
        files_changed=payload.files_changed,
        reference_timestamp=now_iso,
        top_k=8,
    )

    # Fast (<5 ms) file & line-level crash localization using in-memory tenant heatmap
    heatmap_lookup = runtime.store.get_line_heatmap_for_repo(tenant_id=tenant_id, repo_slug=effective_repo)
    suspected_hotspots = localize_crash_hotspots(
        diff_text=payload.diff,
        files_changed=payload.files_changed,
        heatmap_lookup=heatmap_lookup,
        co_failure_tests=recommended_tests,
        top_k=5,
    )

    # Mark connected repo webhook verified only when caller confirms delivery/ping succeeded.
    # Also auto-register explicit repo_slug on live PR diff pings so ephemeral restarts self-heal cleanly.
    if mark_webhook:
        webhook_activated = runtime.store.mark_repo_webhook_active(tenant_id=tenant_id, repo_slug=effective_repo)
        if not webhook_activated and "repo_slug" in payload.model_fields_set and payload.diff:
            inferred_runner = _infer_runner_from_files(record.get("files_changed") or [])
            ensured = runtime.store.ensure_repo_from_prediction(
                tenant_id=tenant_id,
                repo_slug=effective_repo,
                test_runner=inferred_runner,
            )
            webhook_activated = ensured is not None
    else:
        webhook_activated = False

    prediction_id = f"pred_{uuid.uuid4().hex[:12]}"
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    runtime.store.log_prediction(
        {
            "prediction_id": prediction_id,
            "tenant_id": tenant_id,
            "repo": effective_repo,
            "branch": payload.branch,
            "author": payload.author,
            "commit_sha": payload.commit_sha,
            "routing_tier": routing_tier,
            "outcome_probabilities": prob_map,
            "top_risk_factors": top_risk_factors,
            "recommended_tests": recommended_tests,
            "suspected_hotspots": suspected_hotspots,
            "estimated_minutes_saved": round(est_saved, 2),
            "latency_ms": latency_ms,
            "created_at": now_iso,
        }
    )

    return {
        "prediction_id": prediction_id,
        "tenant_id": tenant_id,
        "repo_slug": effective_repo,
        "webhook_verified": webhook_activated,
        "routing_tier": routing_tier,
        "risk_score": round(risk, 4),
        "thresholds_used": {"tau_low": tau_low, "tau_high": tau_high},
        "outcome_probabilities": prob_map,
        "top_risk_factors": top_risk_factors,
        "recommended_tests": recommended_tests,
        "suspected_hotspots": suspected_hotspots,
        "estimated_minutes_saved": round(est_saved, 2),
        "latency_ms": latency_ms,
        "features_computed_count": len(ALL_FEATURES),
    }


@app.post("/predict")
def predict_pre_merge(payload: PredictRequest, tenant_id: str = Depends(_require_tenant)) -> dict[str, Any]:
    return _run_prediction(payload, tenant_id=tenant_id)


@app.post("/webhooks/github")
async def github_pre_build_webhook(
    request: Request,
    x_github_event: str | None = Header(default=None, alias="X-GitHub-Event"),
    x_hub_signature_256: str | None = Header(default=None, alias="X-Hub-Signature-256"),
) -> dict[str, Any]:
    """Zero-runner pre-build gate triggered directly by GitHub ``pull_request`` webhooks.

    Scores the PR using GitHub REST API file diffs BEFORE any Actions runner starts,
    posts a ``premerge-guard/risk-gate`` commit status, and dispatches the downstream
    CI workflow only after prediction completes.
    """
    raw_body = await request.body()
    if not verify_webhook_signature(raw_body, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="Invalid X-Hub-Signature-256 webhook signature")

    event = (x_github_event or "").strip().lower()
    if event == "ping":
        return {"status": "pong", "mode": "pre_build_webhook"}

    try:
        body = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON webhook payload") from exc

    if event != "pull_request":
        return {"status": "ignored", "reason": f"unsupported_event:{event or 'none'}"}

    action = str(body.get("action") or "").lower()
    if action not in {"opened", "synchronize", "reopened"}:
        return {"status": "ignored", "reason": f"unsupported_action:{action or 'none'}"}

    repo_info = body.get("repository") or {}
    pr_info = body.get("pull_request") or {}
    repo_slug = str(repo_info.get("full_name") or "").strip().strip("/")
    pr_number = int(pr_info.get("number") or body.get("number") or 0)
    head_info = pr_info.get("head") or {}
    head_sha = str(head_info.get("sha") or "")
    head_ref = str(head_info.get("ref") or "main")
    author = str((pr_info.get("user") or {}).get("login") or "unknown")
    default_branch = str(repo_info.get("default_branch") or "main")

    if not repo_slug or pr_number <= 0:
        raise HTTPException(status_code=400, detail="Missing repository.full_name or pull_request.number")

    connected = runtime.store.find_connected_repo_by_slug(repo_slug)
    if connected is None:
        return JSONResponse(
            status_code=404,
            content={
                "error_code": "REPO_NOT_CONNECTED",
                "message": f"Repository '{repo_slug}' is not registered in any PreMerge Guard workspace.",
            },
        )
    tenant_id = str(connected["tenant_id"])
    # Strictly use the owning repo's encrypted user-generated PAT (never server GITHUB_TOKEN env var)
    user_pat = runtime.store.get_repo_github_token(tenant_id=tenant_id, repo_id=str(connected["repo_id"]))

    try:
        pr_diff = fetch_pr_files_from_github(
            repo_slug=repo_slug,
            pr_number=pr_number,
            github_token=user_pat,
        )
    except Exception as exc:
        logger.warning("Could not fetch PR #%d files for %s: %s", pr_number, repo_slug, exc)
        return JSONResponse(
            status_code=502,
            content={
                "error_code": "GITHUB_DIFF_FETCH_FAILED",
                "message": (
                    f"Failed to fetch PR #{pr_number} diffs from GitHub API before build startup. "
                    "For private repos, verify the user-generated PAT saved on this repo is valid."
                ),
            },
        )

    pred_payload = PredictRequest(
        repo=repo_slug,
        repo_slug=repo_slug,
        branch=head_ref,
        author=author,
        commit_sha=head_sha or f"pr-{pr_number}",
        files_changed=pr_diff["files_changed"] or ["README.md"],
        lines_added=int(pr_diff["lines_added"]),
        lines_deleted=int(pr_diff["lines_deleted"]),
        diff=pr_diff["diff"],
    )
    prediction = _run_prediction(pred_payload, tenant_id=tenant_id, mark_webhook=False)

    tier = str(prediction["routing_tier"])
    workflow_url = f"https://github.com/{repo_slug}/actions/workflows/{DEFAULT_WORKFLOW_FILE}"
    skip_fast_track = os.getenv("PREMERGE_SKIP_FAST_TRACK_DISPATCH", "0") == "1"

    # Never return a misleading 200 OK when no user PAT is configured to post status or trigger CI
    if not user_pat:
        return JSONResponse(
            status_code=422,
            content={
                "status": "pat_required",
                "error_code": "PAT_REQUIRED_FOR_DISPATCH",
                "message": (
                    f"PR #{pr_number} on '{repo_slug}' was scored ({tier}), but no user-generated PAT is saved on this repo. "
                    "Re-add this repository with a PAT having 'Actions: Read and write' and 'Commit statuses: Read and write' "
                    "to post PR status checks and trigger workflow_dispatch."
                ),
                "runner_started_for_analysis": False,
                "repo_slug": repo_slug,
                "pr_number": pr_number,
                "prediction": prediction,
                "commit_status": {"posted": False, "reason": "no_user_pat"},
                "workflow_dispatch": {"dispatched": False, "reason": "no_user_pat"},
            },
        )

    status_state = "success" if tier == "FAST_TRACK" else "pending"
    status_res = post_github_commit_status(
        repo_slug=repo_slug,
        sha=head_sha,
        state=status_state,
        description=format_pr_status_description(prediction),
        target_url=workflow_url,
        github_token=user_pat,
    )

    if tier == "FAST_TRACK" and skip_fast_track:
        dispatch_res: dict[str, Any] = {"dispatched": False, "reason": "skipped_fast_track_zero_runner"}
        dispatch_ok = True
    else:
        dispatch_res = dispatch_ci_workflow(
            repo_slug=repo_slug,
            ref=default_branch,
            inputs={
                "routing_tier": tier,
                "recommended_tests": " ".join(prediction["recommended_tests"]),
                "prediction_id": str(prediction["prediction_id"]),
                "pr_number": str(pr_number),
                "pr_sha": head_sha,
            },
            github_token=user_pat,
        )
        dispatch_ok = bool(dispatch_res.get("dispatched"))

    status_ok = bool(status_res.get("posted"))
    if status_ok and dispatch_ok:
        prediction["webhook_verified"] = runtime.store.mark_repo_webhook_active(tenant_id=tenant_id, repo_slug=repo_slug)
        return {
            "status": "scored_pre_build",
            "mode": "pre_build_webhook",
            "runner_started_for_analysis": False,
            "repo_slug": repo_slug,
            "pr_number": pr_number,
            "prediction": prediction,
            "commit_status": status_res,
            "workflow_dispatch": dispatch_res,
        }

    # Surface the real failure code/message in GitHub Webhook -> Recent Deliveries
    err_code = "WORKFLOW_DISPATCH_FAILED" if not dispatch_ok else "COMMIT_STATUS_FAILED"
    err_detail = (
        (dispatch_res.get("error") or dispatch_res.get("reason") or "Failed to dispatch workflow_dispatch")
        if not dispatch_ok
        else (status_res.get("error") or status_res.get("reason") or "Failed to post commit status")
    )
    return JSONResponse(
        status_code=502,
        content={
            "status": "dispatch_or_status_failed",
            "error_code": err_code,
            "message": f"PR #{pr_number} scored ({tier}), but GitHub rejected the next step: {err_detail}",
            "runner_started_for_analysis": False,
            "repo_slug": repo_slug,
            "pr_number": pr_number,
            "prediction": prediction,
            "commit_status": status_res,
            "workflow_dispatch": dispatch_res,
        },
    )


@app.post("/feedback")
def submit_feedback(payload: FeedbackRequest, tenant_id: str = Depends(_require_tenant)) -> dict[str, Any]:
    try:
        updated = runtime.store.record_feedback(
            tenant_id=tenant_id,
            prediction_id=payload.prediction_id,
            actual_outcome=payload.actual_outcome,
            actual_duration_sec=payload.actual_duration_sec,
            failed_file=payload.failed_file,
            failed_line=payload.failed_line,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    if payload.files_changed and payload.failing_test_ids:
        runtime.recommender.record_build(
            tenant_id=tenant_id,
            files_changed=payload.files_changed,
            failing_test_ids=payload.failing_test_ids,
            timestamp=datetime.now(timezone.utc),
            outcome=payload.actual_outcome,
        )

    # Close the loop on GitHub PR commit status: update pending -> success / failure with run URL
    github_status_update: dict[str, Any] | None = None
    repo_slug = str(updated.get("repo_slug") or "")
    commit_sha = str(updated.get("commit_sha") or "")
    if repo_slug and commit_sha and commit_sha not in {"head", ""}:
        connected = runtime.store.find_connected_repo_by_slug(repo_slug)
        if connected is not None and str(connected["tenant_id"]) == str(tenant_id):
            user_pat = runtime.store.get_repo_github_token(tenant_id=tenant_id, repo_id=str(connected["repo_id"]))
            if user_pat:
                final_state = "success" if payload.actual_outcome == "PASS" else "failure"
                dur_txt = f" in {payload.actual_duration_sec:.0f}s" if payload.actual_duration_sec else ""
                github_status_update = post_github_commit_status(
                    repo_slug=repo_slug,
                    sha=commit_sha,
                    state=final_state,
                    description=f"CI finished: {payload.actual_outcome}{dur_txt}",
                    target_url=payload.run_url,
                    github_token=user_pat,
                )

    return {"status": "recorded", **updated, "github_status_update": github_status_update}


@app.get("/api/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    if not BENCHMARK_RESULTS_PATH.exists():
        raise HTTPException(status_code=404, detail="Benchmark results not generated yet. Run make benchmark.")
    return json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))


@app.get("/api/logs")
def get_training_logs(lines: int = Query(default=120, ge=10, le=1000)) -> dict[str, Any]:
    if not TRAINING_LOG_PATH.exists():
        return {"log_path": str(TRAINING_LOG_PATH), "lines": []}
    all_lines = TRAINING_LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
    return {
        "log_path": str(TRAINING_LOG_PATH),
        "total_lines": len(all_lines),
        "lines": all_lines[-lines:],
    }
