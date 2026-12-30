"""Tests for the zero-runner GitHub webhook pre-build gate architecture."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app, runtime
from src.saas_store import SaaSStore


def _make_client(tmp_path: Path) -> tuple[TestClient, SaaSStore]:
    store = SaaSStore(db_path=tmp_path / "webhook_saas.db", redis_url="", seed_demo=True)
    runtime.store = store
    if not runtime.loaded:
        runtime.load()
    return TestClient(app), store


def _sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def _sample_pr_event(repo_slug: str = "acme/payments-api", pr_number: int = 42, action: str = "opened") -> dict:
    return {
        "action": action,
        "number": pr_number,
        "repository": {"full_name": repo_slug, "default_branch": "main"},
        "pull_request": {
            "number": pr_number,
            "user": {"login": "dev-alice"},
            "head": {"sha": "abc123deadbeef", "ref": "feat/token-lock"},
        },
    }


def test_webhook_ping_and_signature_check(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "top-secret-hmac")
    client, _ = _make_client(tmp_path)

    body = json.dumps({"zen": "Keep it simple"}).encode("utf-8")
    bad = client.post(
        "/webhooks/github",
        content=body,
        headers={"X-GitHub-Event": "ping", "X-Hub-Signature-256": "sha256=deadbeef"},
    )
    assert bad.status_code == 401

    good = client.post(
        "/webhooks/github",
        content=body,
        headers={"X-GitHub-Event": "ping", "X-Hub-Signature-256": _sign(body, "top-secret-hmac")},
    )
    assert good.status_code == 200
    assert good.json()["status"] == "pong"


def test_webhook_unconnected_repo_returns_404(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_WEBHOOK_SECRET", raising=False)
    client, _ = _make_client(tmp_path)

    resp = client.post(
        "/webhooks/github",
        json=_sample_pr_event(repo_slug="stranger/unregistered"),
        headers={"X-GitHub-Event": "pull_request"},
    )
    assert resp.status_code == 404
    assert resp.json()["error_code"] == "REPO_NOT_CONNECTED"


def test_webhook_scores_pr_before_runner_and_dispatches_ci(tmp_path: Path, monkeypatch) -> None:
    import src.api as api_mod

    monkeypatch.setenv("TESTING", "1")
    monkeypatch.delenv("GITHUB_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("PREMERGE_SKIP_FAST_TRACK_DISPATCH", raising=False)

    client, store = _make_client(tmp_path)
    user_pat = "ghp_user_generated_private_token_12345"
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_should_never_be_used_from_env")
    store.create_connected_repo(
        tenant_id="demo-workspace",
        repo_slug="acme/payments-api",
        test_runner="pytest",
        github_token=user_pat,
    )

    calls: list[str] = []

    def _fake_fetch(repo_slug: str, pr_number: int, github_token: str | None = None):
        assert github_token == user_pat, "Webhook must use repo's user-generated PAT, never env GITHUB_TOKEN"
        calls.append(f"fetch:{repo_slug}#{pr_number}")
        return {
            "files_changed": ["src/auth/tokens.py"],
            "lines_added": 18,
            "lines_deleted": 4,
            "diff": (
                "diff --git a/src/auth/tokens.py b/src/auth/tokens.py\n"
                "--- a/src/auth/tokens.py\n"
                "+++ b/src/auth/tokens.py\n"
                "@@ -24,4 +24,6 @@ def refresh(token):\n"
                "+    async with token_lock:\n"
                "+        await rotate_secret(token)\n"
            ),
        }

    def _fake_status(**kw):
        assert kw["github_token"] == user_pat
        calls.append(f"status:{kw['state']}")
        return {"posted": True, "status_code": 201}

    def _fake_dispatch(**kw):
        assert kw["github_token"] == user_pat
        calls.append(f"dispatch:{kw['inputs']['routing_tier']}")
        return {"dispatched": True, "status_code": 204}

    monkeypatch.setattr(api_mod, "fetch_pr_files_from_github", _fake_fetch)
    monkeypatch.setattr(api_mod, "post_github_commit_status", _fake_status)
    monkeypatch.setattr(api_mod, "dispatch_ci_workflow", _fake_dispatch)

    resp = client.post(
        "/webhooks/github",
        json=_sample_pr_event(),
        headers={"X-GitHub-Event": "pull_request"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "scored_pre_build"
    assert body["mode"] == "pre_build_webhook"
    assert body["runner_started_for_analysis"] is False
    assert body["prediction"]["webhook_verified"] is True
    assert body["prediction"]["suspected_hotspots"]
    assert body["commit_status"]["posted"] is True
    assert body["workflow_dispatch"]["dispatched"] is True
    # Confirm ordering: diff fetched -> status posted -> CI runner dispatched AFTER prediction
    assert calls[0] == "fetch:acme/payments-api#42"
    assert calls[1].startswith("status:")
    assert calls[2].startswith("dispatch:")


def test_webhook_skips_fast_track_runner_when_enabled(tmp_path: Path, monkeypatch) -> None:
    import src.api as api_mod

    monkeypatch.setenv("TESTING", "1")
    monkeypatch.delenv("GITHUB_WEBHOOK_SECRET", raising=False)
    monkeypatch.setenv("PREMERGE_SKIP_FAST_TRACK_DISPATCH", "1")

    client, store = _make_client(tmp_path)
    store.update_workspace_settings("demo-workspace", tau_low=0.95, tau_high=0.99)
    store.create_connected_repo(
        tenant_id="demo-workspace",
        repo_slug="acme/docs-site",
        test_runner="pytest",
    )

    monkeypatch.setattr(
        api_mod,
        "fetch_pr_files_from_github",
        lambda repo_slug, pr_number, github_token=None: {
            "files_changed": ["README.md"],
            "lines_added": 2,
            "lines_deleted": 1,
            "diff": "",
        },
    )
    monkeypatch.setattr(api_mod, "post_github_commit_status", lambda **kw: {"posted": True})

    def _should_not_dispatch(**kw):
        raise AssertionError("FAST_TRACK should not start a CI runner when PREMERGE_SKIP_FAST_TRACK_DISPATCH=1")

    monkeypatch.setattr(api_mod, "dispatch_ci_workflow", _should_not_dispatch)

    resp = client.post(
        "/webhooks/github",
        json=_sample_pr_event(repo_slug="acme/docs-site", pr_number=7),
        headers={"X-GitHub-Event": "pull_request"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"]["routing_tier"] == "FAST_TRACK"
    assert body["workflow_dispatch"]["dispatched"] is False
    assert body["workflow_dispatch"]["reason"] == "skipped_fast_track_zero_runner"


def test_generated_and_repo_workflow_use_workflow_dispatch(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TESTING", "1")
    client, _ = _make_client(tmp_path)
    repo = client.post(
        "/api/workspaces/demo-workspace/repos",
        json={"repo_slug": "acme/api-py", "test_runner": "pytest", "run_sync": False},
    ).json()
    wf = client.get(f"/api/workspaces/demo-workspace/repos/{repo['repo_id']}/workflow").json()["yaml"]
    assert "workflow_dispatch:" in wf
    assert "inputs.routing_tier" in wf
    assert "POST /predict" not in wf

    repo_wf = Path(".github/workflows/pre_merge_gate.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in repo_wf
    assert "inputs.routing_tier" in repo_wf
    assert "POST /predict" not in repo_wf
