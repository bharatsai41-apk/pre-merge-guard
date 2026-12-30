"""Zero-runner GitHub webhook helpers for true pre-build CI/CD failure prediction.

Allows PreMerge Guard to score a pull request directly from GitHub's ``pull_request``
webhook (fetching only the PR file diffs via REST API, without cloning the repo or
spinning up a GitHub Actions runner), post a commit status check with a clickable
workflow link, and dispatch the downstream CI/CD workflow ONLY after prediction finishes.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
from typing import Any

import requests

from src.dataset_fetcher import GITHUB_API_BASE, _github_headers, normalize_github_token

logger = logging.getLogger("abh26.webhook")

MAX_DIFF_BYTES = 60_000
STATUS_CONTEXT = "premerge-guard/risk-gate"
DEFAULT_WORKFLOW_FILE = "pre_merge_gate.yml"


def verify_webhook_signature(
    raw_body: bytes,
    signature_header: str | None,
    secret: str | None = None,
) -> bool:
    """Verify GitHub ``X-Hub-Signature-256`` using constant-time HMAC-SHA256 comparison.

    If no secret is configured, verification is skipped and returns ``True`` so local
    development and demo setups work out of the box.
    """
    effective_secret = (os.getenv("GITHUB_WEBHOOK_SECRET", "") if secret is None else secret).strip()
    if not effective_secret:
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(
        effective_secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, signature_header.strip())


def fetch_pr_files_from_github(
    repo_slug: str,
    pr_number: int,
    github_token: str | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Fetch changed file metadata and unified diff patches directly via GitHub REST API.

    Avoids cloning the repository or booting a GitHub Actions runner before prediction.
    """
    slug = repo_slug.strip().strip("/")
    url = f"{GITHUB_API_BASE}/repos/{slug}/pulls/{int(pr_number)}/files"
    headers = _github_headers(github_token=github_token, allow_env_fallback=False)

    resp = requests.get(url, headers=headers, params={"per_page": 100}, timeout=timeout)
    resp.raise_for_status()
    items = resp.json()
    if not isinstance(items, list):
        return {"files_changed": [], "lines_added": 0, "lines_deleted": 0, "diff": ""}

    files_changed: list[str] = []
    lines_added = 0
    lines_deleted = 0
    diff_chunks: list[str] = []
    diff_bytes = 0

    for item in items:
        filename = str(item.get("filename") or "").strip()
        if not filename:
            continue
        files_changed.append(filename)
        lines_added += int(item.get("additions") or 0)
        lines_deleted += int(item.get("deletions") or 0)
        patch = item.get("patch")
        if isinstance(patch, str) and patch and diff_bytes < MAX_DIFF_BYTES:
            chunk = f"diff --git a/{filename} b/{filename}\n--- a/{filename}\n+++ b/{filename}\n{patch}\n"
            remaining = MAX_DIFF_BYTES - diff_bytes
            chunk_trimmed = chunk[:remaining]
            diff_chunks.append(chunk_trimmed)
            diff_bytes += len(chunk_trimmed.encode("utf-8"))

    return {
        "files_changed": files_changed,
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "diff": "".join(diff_chunks),
    }


def format_pr_status_description(prediction: dict[str, Any]) -> str:
    """Build a concise (<=140 char) GitHub commit status description for the PR."""
    tier = str(prediction.get("routing_tier", "STANDARD"))
    risk_pct = round(float(prediction.get("risk_score", 0.0)) * 100.0, 1)
    saved = float(prediction.get("estimated_minutes_saved", 0.0))
    hotspots = prediction.get("suspected_hotspots") or []
    top_hint = ""
    if hotspots and isinstance(hotspots[0], dict) and hotspots[0].get("file"):
        hs = hotspots[0]
        top_hint = f" · {hs['file']}:L{hs.get('start_line', 1)}"
    desc = f"{tier} · Risk {risk_pct}% · Est. saved {saved:.1f}m{top_hint}"
    return desc[:140]


def _extract_response_error(resp: Any) -> str:
    """Return a concise error message from a GitHub API response."""
    try:
        data = resp.json()
        if isinstance(data, dict) and data.get("message"):
            return str(data["message"])[:280]
    except Exception:
        pass
    detail = (getattr(resp, "text", "") or "").strip()[:280]
    return detail or f"GitHub returned HTTP {getattr(resp, 'status_code', 'unknown')}"


def resolve_workflow_file(
    repo_slug: str,
    github_token: str | None = None,
    preferred: str = DEFAULT_WORKFLOW_FILE,
    timeout: float = 8.0,
) -> str:
    """Return the workflow filename to dispatch (falls back to scanning repo workflows)."""
    token = normalize_github_token(github_token)
    if not token:
        return preferred
    url = f"{GITHUB_API_BASE}/repos/{repo_slug.strip().strip('/')}/actions/workflows"
    try:
        resp = requests.get(
            url,
            headers=_github_headers(github_token=token, allow_env_fallback=False),
            timeout=timeout,
        )
        if resp.status_code != 200:
            return preferred
        workflows = (resp.json() or {}).get("workflows") or []
        for wf in workflows:
            path = str(wf.get("path") or "")
            if path.endswith(f"/{preferred}") or path == preferred:
                return preferred
        for wf in workflows:
            name = str(wf.get("name") or "").lower()
            path = str(wf.get("path") or "")
            if path.endswith((".yml", ".yaml")) and any(k in name or k in path.lower() for k in ("pre-merge", "pre_merge", "premerge")):
                return path.rsplit("/", 1)[-1]
    except Exception:
        pass
    return preferred


def post_github_commit_status(
    repo_slug: str,
    sha: str,
    state: str,
    description: str,
    target_url: str | None = None,
    github_token: str | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Post a commit status check (``premerge-guard/risk-gate``) onto the PR head SHA using the repo's user PAT."""
    token = normalize_github_token(github_token)
    if not token:
        return {"posted": False, "reason": "no_user_pat"}
    if not sha:
        return {"posted": False, "reason": "missing_sha"}

    url = f"{GITHUB_API_BASE}/repos/{repo_slug.strip().strip('/')}/statuses/{sha}"
    payload: dict[str, Any] = {
        "state": state,
        "context": STATUS_CONTEXT,
        "description": description[:140],
    }
    if target_url:
        payload["target_url"] = target_url
    try:
        resp = requests.post(
            url,
            headers=_github_headers(github_token=token, allow_env_fallback=False),
            json=payload,
            timeout=timeout,
        )
        ok = resp.status_code < 300
        out: dict[str, Any] = {"posted": ok, "status_code": resp.status_code}
        if target_url:
            out["target_url"] = target_url
        if not ok:
            out["error"] = _extract_response_error(resp)
            logger.warning("Commit status rejected (%s) for %s@%s: %s", resp.status_code, repo_slug, sha[:8], out["error"])
        return out
    except requests.RequestException as exc:
        logger.warning("Failed to post commit status for %s@%s: %s", repo_slug, sha[:8], exc)
        return {"posted": False, "reason": str(exc)}


def dispatch_ci_workflow(
    repo_slug: str,
    ref: str,
    inputs: dict[str, str],
    workflow_file: str = DEFAULT_WORKFLOW_FILE,
    github_token: str | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Trigger the downstream GitHub Actions build ONLY after prediction completes using the repo's user PAT."""
    token = normalize_github_token(github_token)
    if not token:
        return {"dispatched": False, "reason": "no_user_pat"}
    if not ref:
        return {"dispatched": False, "reason": "missing_ref"}

    slug = repo_slug.strip().strip("/")
    wf_file = workflow_file
    headers = _github_headers(github_token=token, allow_env_fallback=False)
    payload = {"ref": ref, "inputs": inputs}

    try:
        url = f"{GITHUB_API_BASE}/repos/{slug}/actions/workflows/{wf_file}/dispatches"
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 404:
            fallback_wf = resolve_workflow_file(slug, github_token=token, preferred=wf_file, timeout=timeout)
            if fallback_wf != wf_file:
                wf_file = fallback_wf
                url = f"{GITHUB_API_BASE}/repos/{slug}/actions/workflows/{wf_file}/dispatches"
                resp = requests.post(url, headers=headers, json=payload, timeout=timeout)

        ok = resp.status_code in (200, 201, 204)
        out: dict[str, Any] = {
            "dispatched": ok,
            "status_code": resp.status_code,
            "workflow_file": wf_file,
            "workflow_url": f"https://github.com/{slug}/actions/workflows/{wf_file}",
        }
        if not ok:
            out["error"] = _extract_response_error(resp)
            logger.warning("Workflow dispatch rejected (%s) for %s@%s (%s): %s", resp.status_code, slug, ref, wf_file, out["error"])
        return out
    except requests.RequestException as exc:
        logger.warning("Failed to dispatch workflow %s for %s@%s: %s", wf_file, slug, ref, exc)
        return {"dispatched": False, "reason": str(exc), "workflow_file": wf_file}
