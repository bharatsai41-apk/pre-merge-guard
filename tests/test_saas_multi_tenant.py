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
    client, _ = _make_isolated_client(tmp_path)
    resp = client.post("/predict", json={"files_changed": ["src/api/routes.py"]})
    assert resp.status_code == 401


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
