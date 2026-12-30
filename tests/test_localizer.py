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


def test_extract_diff_signals_fixes_try_colon_and_csharp_tokens() -> None:
    from src.dataset_fetcher import extract_diff_signals_from_text

    # Regression: trailing \b after ':' previously broke try:/finally: matching at end-of-line
    py_diff = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,4 +1,1 @@\n"
        "-try:\n"
        "-    run()\n"
        "-except Exception:\n"
        "-    pass\n"
        "+run()\n"
    )
    py_sig = extract_diff_signals_from_text(py_diff)
    assert py_sig["error_handling_block_delta"] < 0

    # Context lines (starting with space) must NOT inflate concurrency/serialization signals
    ctx_diff = (
        "diff --git a/svc.py b/svc.py\n"
        "--- a/svc.py\n"
        "+++ b/svc.py\n"
        "@@ -1,3 +1,3 @@\n"
        " async def existing():\n"
        "-    x = 1\n"
        "+    x = 2\n"
    )
    ctx_sig = extract_diff_signals_from_text(ctx_diff)
    assert ctx_sig["concurrency_keyword_delta"] == 0

    # C# async/SemaphoreSlim/JsonSerializer/UPDATE/public API must all be extracted
    cs_diff = (
        "diff --git a/Hello.cs b/Hello.cs\n"
        "--- a/Hello.cs\n"
        "+++ b/Hello.cs\n"
        "@@ -1,3 +1,20 @@\n"
        " using System;\n"
        "-Console.WriteLine(\"old\");\n"
        "+public class OrderEvaluator {\n"
        "+    private readonly ConcurrentDictionary<string, decimal> _balances = new();\n"
        "+    private readonly SemaphoreSlim _lock = new(1, 1);\n"
        "+    public async Task<string> ProcessAsync() {\n"
        "+        await _lock.WaitAsync();\n"
        "+        try {\n"
        "+            var q = \"UPDATE accounts SET balance = 1\";\n"
        "+            return JsonSerializer.Serialize(new { q });\n"
        "+        } finally { _lock.Release(); }\n"
        "+    }\n"
        "+}\n"
    )
    cs_sig = extract_diff_signals_from_text(cs_diff)
    assert cs_sig["concurrency_keyword_delta"] >= 4
    assert cs_sig["serialization_or_query_diff_flag"] == 1
    assert cs_sig["public_api_or_schema_touched"] == 1
    assert cs_sig["error_handling_block_delta"] == 2


def test_predict_auto_parses_diff_signals_and_classifies_tiers(tmp_path: Path) -> None:
    db_file = tmp_path / "classify.db"
    if not runtime.loaded:
        runtime.load()
    runtime.store = SaaSStore(db_path=db_file, redis_url="", seed_demo=False)
    runtime.store.ensure_demo_workspace(
        tau_low=float(runtime.thresholds.get("tau_low", 0.21)),
        tau_high=float(runtime.thresholds.get("tau_high", 0.2569)),
    )
    client = TestClient(app)

    docs_diff = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1,2 +1,4 @@\n"
        " # Demo\n"
        "+Updated quickstart docs.\n"
        "+Fixed typo.\n"
    )
    hello_cs_diff = (
        "diff --git a/Hello.cs b/Hello.cs\n"
        "--- a/Hello.cs\n"
        "+++ b/Hello.cs\n"
        "@@ -1,3 +1,52 @@\n"
        " using System;\n"
        "-Console.WriteLine(\"PULL REQUEST CHANGES MADE\");\n"
        "+public class OrderEvaluator {\n"
        "+    private readonly ConcurrentDictionary<string, decimal> _balances = new();\n"
        "+    private readonly SemaphoreSlim _lock = new(1, 1);\n"
        "+    public async Task<string> ProcessOrderJsonAsync(string userId, decimal amount) {\n"
        "+        await _lock.WaitAsync();\n"
        "+        try {\n"
        "+            var q = \"UPDATE accounts SET balance = @b WHERE user_id = @u\";\n"
        "+            return JsonSerializer.Serialize(new { q, userId, amount });\n"
        "+        } finally { _lock.Release(); }\n"
        "+    }\n"
        "+}\n"
    )
    docker_diff = (
        "diff --git a/Dockerfile b/Dockerfile\n"
        "--- a/Dockerfile\n"
        "+++ b/Dockerfile\n"
        "@@ -1,2 +1,3 @@\n"
        "-FROM python:3.11-slim\n"
        "+FROM python:3.13-alpine\n"
        "+ENV PYTHONUNBUFFERED=1\n"
        "diff --git a/requirements.txt b/requirements.txt\n"
        "--- a/requirements.txt\n"
        "+++ b/requirements.txt\n"
        "@@ -1,2 +1,2 @@\n"
        "-fastapi==0.109.2\n"
        "+fastapi==0.141.1\n"
        "-pydantic==1.10.12\n"
        "+pydantic==2.12.5\n"
    )

    r_docs = client.post(
        "/predict",
        json={"repo_slug": "demo/repo", "files_changed": ["README.md"], "lines_added": 2, "lines_deleted": 0, "diff": docs_diff},
    ).json()
    r_hello = client.post(
        "/predict",
        json={"repo_slug": "demo/repo", "files_changed": ["Hello.cs"], "lines_added": 52, "lines_deleted": 1, "diff": hello_cs_diff},
    ).json()
    r_docker = client.post(
        "/predict",
        json={"repo_slug": "demo/repo", "files_changed": ["Dockerfile", "requirements.txt"], "lines_added": 4, "lines_deleted": 3, "diff": docker_diff},
    ).json()

    assert r_docs["routing_tier"] == "FAST_TRACK"
    assert r_hello["routing_tier"] in {"STANDARD", "FAIL_FAST"}
    assert r_hello["risk_score"] > r_docs["risk_score"]
    assert r_hello["suspected_hotspots"][0]["line_risk_score"] >= 45
    assert r_docker["routing_tier"] in {"STANDARD", "FAIL_FAST"}
    assert r_docker["risk_score"] > r_docs["risk_score"]
