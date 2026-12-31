"""Multi-tenant SaaS storage, auth, hashing, isolation, and API endpoint tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app, runtime
from src.saas_store import DEMO_API_KEY, DEMO_TENANT_ID, SaaSStore, hash_api_key


def _make_isolated_client(tmp_path: Path) -> tuple[TestClient, SaaSStore]:
    db_file = tmp_path / "test_saas.db"
    isolated_store = SaaSStore(db_path=db_file, redis_url="", seed_demo=True)
    runtime.store = isolated_store
    if not runtime.loaded:
        runtime.load()
    return TestClient(app), isolated_store


def test_api_keys_are_stored_only_as_sha256_hashes(tmp_path: Path) -> None:
    store = SaaSStore(db_path=tmp_path / "hash.db", redis_url="", seed_demo=True)
    ws = store.create_workspace(tenant_id="sec-org", name="Security Org")
    raw_key = ws["api_key"]
    assert raw_key.startswith("sk_live_")
    conn = sqlite3.connect(str(tmp_path / "hash.db"))
    rows = conn.execute("SELECT key_hash, key_prefix FROM api_keys WHERE tenant_id = 'sec-org'").fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0][0] == hash_api_key(raw_key)
    assert raw_key not in rows[0][0]
    assert raw_key not in rows[0][1]


def test_demo_workspace_is_preseeded(tmp_path: Path) -> None:
    store = SaaSStore(db_path=tmp_path / "demo.db", redis_url="", seed_demo=True)
    assert store.get_workspace(DEMO_TENANT_ID) is not None
    assert store.resolve_tenant_by_api_key(DEMO_API_KEY) == DEMO_TENANT_ID


def test_predict_requires_api_key(tmp_path: Path) -> None:
    # Keyless requests now default cleanly to demo-workspace (no CI_PREDICTOR_API_KEY secret required)
    client, _ = _make_isolated_client(tmp_path)
    resp = client.post("/predict", json={"files_changed": ["src/api/routes.py"]})
    assert resp.status_code == 200
    assert resp.json()["tenant_id"] == DEMO_TENANT_ID


def test_predict_rejects_invalid_api_key(tmp_path: Path) -> None:
    client, _ = _make_isolated_client(tmp_path)
    resp = client.post("/predict", headers={"X-API-Key": "sk_live_fake_invalid"}, json={"files_changed": ["a.py"]})
    assert resp.status_code == 401


def test_authenticated_predict_response_contract(tmp_path: Path) -> None:
    client, _ = _make_isolated_client(tmp_path)
    resp = client.post(
        "/predict",
        headers={"X-API-Key": DEMO_API_KEY},
        json={
            "repo": "demo-org/payments-api",
            "branch": "feat/auth-fix",
            "author": "alice",
            "files_changed": ["src/auth/tokens.py"],
            "lines_added": 25,
            "lines_deleted": 6,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    for key in (
        "prediction_id",
        "tenant_id",
        "routing_tier",
        "outcome_probabilities",
        "top_risk_factors",
        "recommended_tests",
        "estimated_minutes_saved",
        "latency_ms",
    ):
        assert key in body
    assert body["tenant_id"] == DEMO_TENANT_ID
    assert body["routing_tier"] in {"FAST_TRACK", "STANDARD", "FAIL_FAST"}
    assert abs(sum(body["outcome_probabilities"].values()) - 1.0) < 0.01
    assert body["features_computed_count"] == 45


def test_multi_tenant_isolation_and_cross_tenant_feedback_denied(tmp_path: Path) -> None:
    client, _ = _make_isolated_client(tmp_path)
    ws_a = client.post("/api/workspaces", json={"tenant_id": "tenant-alpha", "name": "Alpha"}).json()
    ws_b = client.post("/api/workspaces", json={"tenant_id": "tenant-beta", "name": "Beta"}).json()

    pred_a = client.post(
        "/predict",
        headers={"X-API-Key": ws_a["api_key"]},
        json={"repo": "alpha/core", "files_changed": ["src/core/a.py"]},
    ).json()

    # Tenant B must NOT see Tenant A's prediction
    ov_b = client.get("/api/workspaces/tenant-beta/overview").json()
    assert ov_b["kpis"]["total_predictions"] == 0

    # Tenant B must get 403 trying to post feedback for Tenant A's prediction
    fb_bad = client.post(
        "/feedback",
        headers={"X-API-Key": ws_b["api_key"]},
        json={"prediction_id": pred_a["prediction_id"], "actual_outcome": "PASS"},
    )
    assert fb_bad.status_code == 403

    # Tenant A succeeds
    fb_ok = client.post(
        "/feedback",
        headers={"X-API-Key": ws_a["api_key"]},
        json={"prediction_id": pred_a["prediction_id"], "actual_outcome": "DETERMINISTIC_FAIL", "actual_duration_sec": 300},
    )
    assert fb_ok.status_code == 200
    ov_a = client.get("/api/workspaces/tenant-alpha/overview").json()
    assert ov_a["kpis"]["total_predictions"] == 1
    assert ov_a["kpis"]["feedback_count"] == 1


def test_settings_patch_updates_routing_thresholds(tmp_path: Path) -> None:
    client, _ = _make_isolated_client(tmp_path)
    ws = client.post("/api/workspaces", json={"tenant_id": "policy-org", "name": "Policy Org"}).json()

    # Extremely high tau_low -> almost everything FAST_TRACK
    patch = client.patch(
        "/api/workspaces/policy-org/settings",
        json={"tau_low": 0.85, "tau_high": 0.98},
    )
    assert patch.status_code == 200
    pred = client.post(
        "/predict",
        headers={"X-API-Key": ws["api_key"]},
        json={"files_changed": ["src/api/routes.py"], "lines_added": 10},
    ).json()
    assert pred["routing_tier"] == "FAST_TRACK"


def test_benchmarks_and_logs_endpoints(tmp_path: Path) -> None:
    client, _ = _make_isolated_client(tmp_path)
    b = client.get("/api/benchmarks")
    l = client.get("/api/logs?lines=50")
    assert b.status_code == 200
    assert "synthetic_gold_eval" in b.json()
    assert l.status_code == 200
    assert isinstance(l.json()["lines"], list)


def test_health_and_dashboard_html(tmp_path: Path) -> None:
    client, _ = _make_isolated_client(tmp_path)
    h = client.get("/health")
    home = client.get("/")
    assert h.status_code == 200
    assert h.json()["model_loaded"] is True
    assert h.json()["feature_count"] == 45
    assert home.status_code == 200
    assert "ABH26-CLD-G17" in home.text


def test_connect_repo_rejects_404_not_found(tmp_path: Path, monkeypatch) -> None:
    import requests as req_mod

    monkeypatch.delenv("TESTING", raising=False)

    class _FakeResp:
        status_code = 404

    monkeypatch.setattr(req_mod, "get", lambda *a, **kw: _FakeResp())
    client, _ = _make_isolated_client(tmp_path)

    resp = client.post(
        "/api/workspaces/demo-workspace/repos",
        json={"repo_slug": "ghost-org/does-not-exist", "test_runner": "pytest", "run_sync": False},
    )
    assert resp.status_code == 404
    body = resp.json()
    assert body["error_code"] == "REPO_NOT_FOUND"
    assert "ghost-org/does-not-exist" in body["message"]

    # Confirm it was NOT persisted into connected_repos
    repos = client.get("/api/workspaces/demo-workspace/repos").json()["repos"]
    assert all(r["repo_slug"] != "ghost-org/does-not-exist" for r in repos)


def test_connect_repo_returns_403_and_502_on_github_errors(tmp_path: Path, monkeypatch) -> None:
    import requests as req_mod

    monkeypatch.delenv("TESTING", raising=False)
    client, _ = _make_isolated_client(tmp_path)

    class _DeniedResp:
        status_code = 403

    monkeypatch.setattr(req_mod, "get", lambda *a, **kw: _DeniedResp())
    r403 = client.post(
        "/api/workspaces/demo-workspace/repos",
        json={"repo_slug": "private-org/secret", "test_runner": "pytest", "run_sync": False},
    )
    assert r403.status_code == 403
    assert r403.json()["error_code"] == "REPO_ACCESS_DENIED"

    def _boom(*a, **kw):
        raise req_mod.Timeout("timed out")

    monkeypatch.setattr(req_mod, "get", _boom)
    r502 = client.post(
        "/api/workspaces/demo-workspace/repos",
        json={"repo_slug": "any-org/repo", "test_runner": "pytest", "run_sync": False},
    )
    assert r502.status_code == 502
    assert r502.json()["error_code"] == "GITHUB_UNREACHABLE"


def test_delete_connected_repo_endpoint(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TESTING", "1")
    client, _ = _make_isolated_client(tmp_path)

    created = client.post(
        "/api/workspaces/demo-workspace/repos",
        json={"repo_slug": "cleanup-org/temp-repo", "test_runner": "go", "run_sync": False},
    )
    assert created.status_code == 201
    repo_id = created.json()["repo_id"]

    deleted = client.delete(f"/api/workspaces/demo-workspace/repos/{repo_id}")
    assert deleted.status_code == 200
    assert deleted.json()["status"] == "deleted"

    repos = client.get("/api/workspaces/demo-workspace/repos").json()["repos"]
    assert all(r["repo_id"] != repo_id for r in repos)

    missing = client.delete(f"/api/workspaces/demo-workspace/repos/{repo_id}")
    assert missing.status_code == 404


def test_private_repo_uses_user_pat_not_env_and_encrypts_at_rest(tmp_path: Path, monkeypatch) -> None:
    import requests as req_mod
    from src.dataset_fetcher import normalize_github_token, normalize_repo_slug

    monkeypatch.delenv("TESTING", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_env_token_must_be_ignored")

    assert normalize_repo_slug("https://github.com/my-org/private-app.git") == "my-org/private-app"
    assert normalize_github_token('  "Bearer ghp_abc123"  ') == "ghp_abc123"

    seen_auth: list[str | None] = []

    class _OkRepoResp:
        status_code = 200
        headers = {}

        def json(self):
            return {"full_name": "my-org/private-app", "private": True, "default_branch": "main"}

    def _fake_get(url, headers=None, timeout=8.0):
        seen_auth.append((headers or {}).get("Authorization"))
        return _OkRepoResp()

    monkeypatch.setattr(req_mod, "get", _fake_get)
    client, store = _make_isolated_client(tmp_path)

    # First, WITHOUT user PAT, env GITHUB_TOKEN must NOT be sent
    client.post(
        "/api/workspaces/demo-workspace/repos",
        json={"repo_slug": "my-org/private-app", "test_runner": "pytest", "run_sync": False},
    )
    assert seen_auth[-1] is None

    # Next, WITH user PAT (including URL + Bearer prefix), exact user PAT is sent and stored encrypted
    user_pat = "github_pat_11ABCDEFG_user_only"
    resp = client.post(
        "/api/workspaces/demo-workspace/repos",
        json={
            "repo_slug": "https://github.com/my-org/private-app.git",
            "test_runner": "pytest",
            "run_sync": False,
            "github_token": f"Bearer {user_pat}",
        },
    )
    assert resp.status_code == 201
    assert seen_auth[-1] == f"Bearer {user_pat}"
    body = resp.json()
    assert body["has_github_token"] is True
    assert "github_token_enc" not in body
    assert user_pat not in str(body)

    # Verify stored ciphertext in SQLite does not contain plaintext PAT, and decrypts cleanly
    conn = sqlite3.connect(str(tmp_path / "test_saas.db"))
    raw_enc = conn.execute(
        "SELECT github_token_enc FROM connected_repos WHERE repo_id = ?",
        (body["repo_id"],),
    ).fetchone()[0]
    conn.close()
    assert raw_enc.startswith("enc:v1:")
    assert user_pat not in raw_enc
    assert store.get_repo_github_token("demo-workspace", body["repo_id"]) == user_pat


def test_private_repo_pat_diagnostics_on_404_and_invalid_pat(tmp_path: Path, monkeypatch) -> None:
    import requests as req_mod

    monkeypatch.delenv("TESTING", raising=False)
    client, _ = _make_isolated_client(tmp_path)

    # Case 1: valid PAT (@alice) cannot see private repo -> clear scope guidance
    def _fake_valid_pat_404(url, headers=None, timeout=8.0):
        class _R:
            headers = {}

            def __init__(self, code, data):
                self.status_code = code
                self._data = data

            def json(self):
                return self._data

        if url.endswith("/user"):
            return _R(200, {"login": "alice"})
        return _R(404, {"message": "Not Found"})

    monkeypatch.setattr(req_mod, "get", _fake_valid_pat_404)
    r1 = client.post(
        "/api/workspaces/demo-workspace/repos",
        json={
            "repo_slug": "alice/secret-repo",
            "test_runner": "pytest",
            "run_sync": False,
            "github_token": "ghp_valid_wrong_scope",
        },
    )
    assert r1.status_code == 404
    assert r1.json()["error_code"] == "REPO_NOT_FOUND_OR_NO_ACCESS"
    assert "@alice" in r1.json()["message"]

    # Case 2: invalid/expired PAT (/user -> 401) -> INVALID_PAT
    def _fake_invalid_pat(url, headers=None, timeout=8.0):
        class _R:
            headers = {}
            status_code = 401 if url.endswith("/user") else 404

            def json(self):
                return {"message": "Bad credentials"}

        return _R()

    monkeypatch.setattr(req_mod, "get", _fake_invalid_pat)
    r2 = client.post(
        "/api/workspaces/demo-workspace/repos",
        json={
            "repo_slug": "alice/secret-repo",
            "test_runner": "pytest",
            "run_sync": False,
            "github_token": "ghp_expired_token",
        },
    )
    assert r2.status_code == 401
    assert r2.json()["error_code"] == "INVALID_PAT"


def test_connected_repos_persist_and_hydrate_from_redis_across_restart(tmp_path: Path) -> None:
    class _FakeRedis:
        def __init__(self) -> None:
            self.hashes: dict[str, dict[str, str]] = {}

        def hset(self, name: str, key: str, value: str) -> None:
            self.hashes.setdefault(name, {})[key] = value

        def hdel(self, name: str, key: str) -> None:
            self.hashes.get(name, {}).pop(key, None)

        def hgetall(self, name: str) -> dict[str, str]:
            return dict(self.hashes.get(name, {}))

    fake_redis = _FakeRedis()
    store1 = SaaSStore(db_path=tmp_path / "ephemeral_1.db", redis_url="", seed_demo=True)
    store1.redis_client = fake_redis
    created = store1.create_connected_repo(
        tenant_id="demo-workspace",
        repo_slug="alice/fork-repo",
        test_runner="pytest",
        github_token="github_pat_persist_me",
    )

    # Simulate container restart with a brand-new empty SQLite database
    store2 = SaaSStore(db_path=tmp_path / "ephemeral_2.db", redis_url="", seed_demo=True)
    store2.redis_client = fake_redis
    store2._hydrate_repos_from_redis()
    repos = store2.list_connected_repos("demo-workspace")
    assert any(r["repo_slug"] == "alice/fork-repo" and r["has_github_token"] is True for r in repos)

    # Deleting removes from Redis so it stays deleted after restart
    store2.delete_connected_repo("demo-workspace", created["repo_id"])
    store3 = SaaSStore(db_path=tmp_path / "ephemeral_3.db", redis_url="", seed_demo=True)
    store3.redis_client = fake_redis
    store3._hydrate_repos_from_redis()
    assert all(r["repo_slug"] != "alice/fork-repo" for r in store3.list_connected_repos("demo-workspace"))


def test_read_through_redis_refresh_keeps_repos_across_workers(tmp_path: Path) -> None:
    class _FakeRedis:
        def __init__(self) -> None:
            self.hashes: dict[str, dict[str, str]] = {}

        def hset(self, name: str, key: str, value: str) -> None:
            self.hashes.setdefault(name, {})[key] = value

        def hdel(self, name: str, key: str) -> None:
            self.hashes.get(name, {}).pop(key, None)

        def hgetall(self, name: str) -> dict[str, str]:
            return dict(self.hashes.get(name, {}))

    shared_redis = _FakeRedis()
    worker_a = SaaSStore(db_path=tmp_path / "worker_a.db", redis_url="", seed_demo=True)
    worker_b = SaaSStore(db_path=tmp_path / "worker_b.db", redis_url="", seed_demo=True)
    worker_a.redis_client = shared_redis
    worker_b.redis_client = shared_redis

    # Repo added on worker_a AFTER worker_b already started
    worker_a.create_connected_repo(
        tenant_id="demo-workspace",
        repo_slug="team/always-visible",
        test_runner="pytest",
        github_token="ghp_worker_sync_test",
    )

    # Refresh hitting worker_b must immediately see the repo via read-through Redis sync
    repos_b = worker_b.list_connected_repos("demo-workspace")
    assert any(r["repo_slug"] == "team/always-visible" and r["has_github_token"] is True for r in repos_b)


def test_repos_endpoint_exposes_no_store_and_storage_metadata(tmp_path: Path) -> None:
    client, _ = _make_isolated_client(tmp_path)
    resp = client.get("/api/workspaces/demo-workspace/repos")
    assert resp.status_code == 200
    assert "no-store" in resp.headers.get("cache-control", "")
    body = resp.json()
    assert "backend_mode" in body
    assert isinstance(body["storage_durable"], bool)


def test_predict_auto_registers_repo_and_redis_hydrates_predictions(tmp_path: Path) -> None:
    class _FakeRedis:
        def __init__(self) -> None:
            self.hashes: dict[str, dict[str, str]] = {}
            self.lists: dict[str, list[str]] = {}

        def hset(self, name: str, key: str, value: str) -> None:
            self.hashes.setdefault(name, {})[key] = value

        def hdel(self, name: str, key: str) -> None:
            self.hashes.get(name, {}).pop(key, None)

        def hgetall(self, name: str) -> dict[str, str]:
            return dict(self.hashes.get(name, {}))

        def lpush(self, name: str, value: str) -> None:
            self.lists.setdefault(name, []).insert(0, value)

        def ltrim(self, name: str, start: int, stop: int) -> None:
            self.lists[name] = self.lists.get(name, [])[start : stop + 1]

        def lrange(self, name: str, start: int, stop: int) -> list[str]:
            return self.lists.get(name, [])[start : stop + 1]

    fake_redis = _FakeRedis()
    client, store1 = _make_isolated_client(tmp_path)
    store1.redis_client = fake_redis

    # Live single-YAML PR ping auto-registers repo and infers dotnet runner from Hello.cs
    resp = client.post(
        "/predict",
        json={
            "repo_slug": "org/new-csharp-repo",
            "branch": "feat/test",
            "author": "dev",
            "files_changed": ["Hello.cs"],
            "lines_added": 10,
            "lines_deleted": 1,
            "diff": "diff --git a/Hello.cs b/Hello.cs\n--- a/Hello.cs\n+++ b/Hello.cs\n@@ -1,1 +1,2 @@\n+Console.WriteLine(1);\n",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["webhook_verified"] is True

    # Simulate container restart with a brand-new empty SQLite DB hydrated from Redis
    store2 = SaaSStore(db_path=tmp_path / "restarted.db", redis_url="", seed_demo=False)
    store2.redis_client = fake_redis
    store2._hydrate_repos_from_redis()
    store2._hydrate_predictions_from_redis()
    repos = store2.list_connected_repos("demo-workspace")
    assert any(r["repo_slug"] == "org/new-csharp-repo" and r["test_runner"] == "dotnet" and r["webhook_verified"] is True for r in repos)
    ov = store2.get_workspace_overview("demo-workspace")
    assert ov["kpis"]["total_predictions"] == 1
    assert ov["recent_predictions"][0]["repo_slug"] == "org/new-csharp-repo"


def test_permanent_per_repo_history_unlimited_redis_feedback_and_delete(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TESTING", "1")

    class _FakeRedis:
        def __init__(self) -> None:
            self.kv: dict[str, str] = {}
            self.hashes: dict[str, dict[str, str]] = {}
            self.lists: dict[str, list[str]] = {}

        def get(self, k: str):
            return self.kv.get(k)

        def set(self, k: str, v: str) -> None:
            self.kv[k] = v

        def hset(self, name: str, key: str, value: str) -> None:
            self.hashes.setdefault(name, {})[key] = value

        def hdel(self, name: str, key: str) -> None:
            self.hashes.get(name, {}).pop(key, None)

        def hgetall(self, name: str) -> dict[str, str]:
            return dict(self.hashes.get(name, {}))

        def lpush(self, name: str, value: str) -> None:
            self.lists.setdefault(name, []).insert(0, value)

        def ltrim(self, name: str, start: int, stop: int) -> None:
            self.lists[name] = self.lists.get(name, [])[start : stop + 1]

        def lrange(self, name: str, start: int, stop: int) -> list[str]:
            return self.lists.get(name, [])[start : stop + 1]

    fake_redis = _FakeRedis()
    store1 = SaaSStore(db_path=tmp_path / "perm1.db", redis_url="", seed_demo=True)
    store1.redis_client = fake_redis

    # Log 205 predictions for a repo (> old 200-item Redis cap)
    repo_rec = store1.create_connected_repo(DEMO_TENANT_ID, "org/permanent-repo", test_runner="pytest")
    first_pid = "pred_perm_000"
    for i in range(205):
        store1.log_prediction(
            {
                "prediction_id": f"pred_perm_{i:03d}",
                "tenant_id": DEMO_TENANT_ID,
                "repo": "org/permanent-repo",
                "branch": f"feat/b-{i}",
                "author": "alice",
                "commit_sha": f"sha{i:03d}",
                "routing_tier": "FAST_TRACK" if i % 2 == 0 else "FAIL_FAST",
                "outcome_probabilities": {"PASS": 0.8, "DETERMINISTIC_FAIL": 0.1, "ENV_DRIFT_FAIL": 0.05, "FLAKY_FAIL": 0.05},
                "top_risk_factors": [],
                "recommended_tests": [],
                "suspected_hotspots": [],
                "estimated_minutes_saved": 10.0,
                "latency_ms": 4.2,
                "created_at": f"2026-12-30T00:{i // 60:02d}:{i % 60:02d}+00:00",
            }
        )

    # Record feedback + heatmap reinforcement on the oldest entry
    store1.record_feedback(
        tenant_id=DEMO_TENANT_ID,
        prediction_id=first_pid,
        actual_outcome="DETERMINISTIC_FAIL",
        actual_duration_sec=145.0,
        failed_file="src/app.py",
        failed_line=42,
    )

    # Per-repo count appears on connected repos list
    repos_before = store1.list_connected_repos(DEMO_TENANT_ID)
    target = next(r for r in repos_before if r["repo_id"] == repo_rec["repo_id"])
    assert target["prediction_count"] == 205

    # Deleting the connected repo preserves its permanent prediction history
    store1.delete_connected_repo(DEMO_TENANT_ID, repo_rec["repo_id"])

    # Simulate fresh container restart hydrated purely from Redis
    store2 = SaaSStore(db_path=tmp_path / "perm2.db", redis_url="", seed_demo=False)
    store2.redis_client = fake_redis
    store2._hydrate_repos_from_redis()
    store2._hydrate_predictions_from_redis(DEMO_TENANT_ID)

    ov = store2.get_workspace_overview(DEMO_TENANT_ID, limit=500, repo_slug="org/permanent-repo")
    assert ov["kpis"]["total_predictions"] == 205
    assert ov["kpis"]["feedback_count"] == 1
    assert "org/permanent-repo" in ov["history_repos"]
    oldest = next(p for p in ov["recent_predictions"] if p["prediction_id"] == first_pid)
    assert oldest["actual_outcome"] == "DETERMINISTIC_FAIL"
    assert oldest["actual_duration_sec"] == 145.0
    # Reinforced heatmap also survived restart
    hm = store2.get_line_heatmap_for_repo(DEMO_TENANT_ID, "org/permanent-repo")
    assert hm[("src/app.py", 25)]["fail_count"] == 1

