"""Unit & API integration tests for file/line crash localization & multi-repo onboarding."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from src.api import app, runtime
from src.localizer import line_bucket_25, localize_crash_hotspots, parse_unified_diff
from src.saas_store import DEMO_API_KEY, SaaSStore

AUTH_DIFF = """diff --git a/src/auth/tokens.py b/src/auth/tokens.py
--- a/src/auth/tokens.py
+++ b/src/auth/tokens.py
@@ -26,9 +26,11 @@ def refresh_session_token(user_id, old_token):
-    try:
-        return _atomic_rotate(user_id, old_token)
-    except TokenExpiredError:
-        raise AuthError("Token expired")
+    async def _rotate_now():
+        await asyncio.gather(_write_token(user_id), _revoke_old(old_token))
+    lock = threading.Lock()
+    with lock:
+        return cursor.execute("UPDATE sessions SET token = %s WHERE id = %s", (old_token, user_id))
"""

DOCS_DIFF = """diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -10,2 +10,4 @@
 Intro text.
+## Setup
+Install deps with pip.
"""

DOCKER_SEMVER_DIFF = """diff --git a/Dockerfile b/Dockerfile
--- a/Dockerfile
+++ b/Dockerfile
@@ -1,4 +1,5 @@
-FROM python:3.11-slim
+FROM python:3.13-alpine
+ENV PYTHONUNBUFFERED=1
diff --git a/requirements.txt b/requirements.txt
--- a/requirements.txt
+++ b/requirements.txt
@@ -1,2 +1,2 @@
-pydantic==1.10.12
+pydantic==2.12.5
"""


def test_parse_unified_diff_line_numbers() -> None:
    hunks = parse_unified_diff(AUTH_DIFF)
    assert len(hunks) == 1
    h = hunks[0]
    assert h.file_path == "src/auth/tokens.py"
    assert len(h.added_lines) == 5
    assert h.added_lines[0][0] == 26
    assert h.added_lines[-1][0] == 30
    assert len(h.removed_lines) == 4


def test_risky_token_detection_auth_concurrency_and_removed_guard() -> None:
    hotspots = localize_crash_hotspots(diff_text=AUTH_DIFF, top_k=5)
    assert len(hotspots) == 1
    hs = hotspots[0]
    assert hs["file"] == "src/auth/tokens.py"
    assert hs["start_line"] == 26
    assert hs["end_line"] == 30
    assert hs["line_risk_score"] >= 70
    assert "Concurrency" in hs["reason"]
    assert "error-handling" in hs["reason"]
    assert "L26:" in hs["code_snippet_preview"]


def test_docs_pr_scores_low_risk_compared_to_auth_bug() -> None:
    docs_hs = localize_crash_hotspots(diff_text=DOCS_DIFF)
    auth_hs = localize_crash_hotspots(diff_text=AUTH_DIFF)
    assert docs_hs[0]["line_risk_score"] < 25
    assert docs_hs[0]["crash_category"] == "LOW_RISK"
    assert auth_hs[0]["line_risk_score"] > docs_hs[0]["line_risk_score"] + 45


def test_dockerfile_and_major_semver_jump_detected() -> None:
    hotspots = localize_crash_hotspots(diff_text=DOCKER_SEMVER_DIFF, top_k=5)
    assert len(hotspots) == 2
    by_file = {h["file"]: h for h in hotspots}
    assert by_file["Dockerfile"]["crash_category"] == "ENV_DRIFT_FAIL"
    assert by_file["requirements.txt"]["crash_category"] == "ENV_DRIFT_FAIL"
    assert "Major semver jump" in by_file["requirements.txt"]["reason"]


def test_heatmap_reinforcement_boosts_hotspot_score() -> None:
    clean_hs = localize_crash_hotspots(diff_text=DOCS_DIFF)
    bkt = line_bucket_25(11)
    heat = {("README.md", bkt): {"fail_count": 5, "risk_weight": 2.0, "last_crash_category": "DETERMINISTIC_FAIL"}}
    hot_hs = localize_crash_hotspots(diff_text=DOCS_DIFF, heatmap_lookup=heat)
    assert hot_hs[0]["line_risk_score"] > clean_hs[0]["line_risk_score"]
    assert "Historical failure hotspot" in hot_hs[0]["reason"]


def test_localizer_runtime_under_5ms() -> None:
    big_diff = (AUTH_DIFF + "\n" + DOCKER_SEMVER_DIFF + "\n") * 5
    localize_crash_hotspots(diff_text=big_diff)  # warm-up
    timings = []
    for _ in range(40):
        t0 = time.perf_counter()
        localize_crash_hotspots(diff_text=big_diff)
        timings.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(timings))
    assert median_ms < 5.0, f"Localizer median latency {median_ms:.2f} ms exceeded 5 ms budget"


def test_predict_returns_hotspots_and_feedback_reinforces_heatmap(tmp_path: Path) -> None:
    runtime.store = SaaSStore(db_path=tmp_path / "loc.db", redis_url="", seed_demo=True)
    if not runtime.loaded:
        runtime.load()
    client = TestClient(app)

    pred = client.post(
        "/predict",
        headers={"X-API-Key": DEMO_API_KEY},
        json={
            "repo_slug": "demo-org/payments-api",
            "branch": "feat/auth",
            "author": "alice",
            "files_changed": ["src/auth/tokens.py"],
            "lines_added": 5,
            "lines_deleted": 4,
            "diff": AUTH_DIFF,
        },
    )
    assert pred.status_code == 200
    body = pred.json()
    assert 1 <= len(body["suspected_hotspots"]) <= 5
    hs = body["suspected_hotspots"][0]
    for k in ("file", "start_line", "end_line", "line_risk_score", "crash_category", "reason", "code_snippet_preview"):
        assert k in hs
    assert body["webhook_verified"] is True

    # Feedback with failed_file + failed_line reinforces bucket
    fb = client.post(
        "/feedback",
        headers={"X-API-Key": DEMO_API_KEY},
        json={
            "prediction_id": body["prediction_id"],
            "actual_outcome": "DETERMINISTIC_FAIL",
            "actual_duration_sec": 210,
            "failed_file": "src/auth/tokens.py",
            "failed_line": 28,
        },
    )
    assert fb.status_code == 200
    hm = fb.json()["heatmap_updated"]
    assert hm["file_path"] == "src/auth/tokens.py"
    assert hm["line_bucket_25"] == 25
    assert hm["fail_count"] >= 7  # demo seed had 6

    # Demo repo should now be WEBHOOK_ACTIVE
    repos = client.get("/api/workspaces/demo-workspace/repos").json()["repos"]
    demo_repo = next(r for r in repos if r["repo_slug"] == "demo-org/payments-api")
    assert demo_repo["webhook_verified"] is True
    assert demo_repo["sync_status"] == "WEBHOOK_ACTIVE"


def test_multi_repo_onboarding_and_tailored_workflows(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TESTING", "1")
    runtime.store = SaaSStore(db_path=tmp_path / "repos.db", redis_url="", seed_demo=True)
    if not runtime.loaded:
        runtime.load()
    client = TestClient(app)

    expected_cmds = {
        "pytest": "pytest -x",
        "jest": "npx jest --bail",
        "dotnet": "dotnet test",
        "go": "go test -failfast",
    }
    for runner, expected_cmd in expected_cmds.items():
        slug = f"acme/service-{runner}"
        create = client.post(
            "/api/workspaces/demo-workspace/repos",
            json={"repo_slug": slug, "test_runner": runner, "run_sync": False},
        )
        assert create.status_code == 201
        repo_id = create.json()["repo_id"]
        assert create.json()["test_runner"] == runner

        wf = client.get(f"/api/workspaces/demo-workspace/repos/{repo_id}/workflow")
        assert wf.status_code == 200
        yaml_text = wf.json()["yaml"]
        assert expected_cmd in yaml_text
        assert slug in yaml_text
        assert "https://pre-merge-guard.onrender.com" in yaml_text
        assert "CI_PREDICTOR_API_KEY" not in yaml_text

    # Ping /predict with acme/service-go to flip webhook_verified
    client.post(
        "/predict",
        headers={"X-API-Key": DEMO_API_KEY},
        json={"repo_slug": "acme/service-go", "files_changed": ["main.go"]},
    )
    all_repos = client.get("/api/workspaces/demo-workspace/repos").json()["repos"]
    go_repo = next(r for r in all_repos if r["repo_slug"] == "acme/service-go")
    assert go_repo["webhook_verified"] is True
    assert go_repo["sync_status"] == "WEBHOOK_ACTIVE"
