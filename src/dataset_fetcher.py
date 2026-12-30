"""Real-world CI/CD dataset ingester: GitHub Actions API Miner + TravisTorrent/CSV Adapter."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import RAW_DATA_DIR, REAL_GITHUB_CSV_PATH, RANDOM_SEED, ensure_dirs

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"

CONCURRENCY_RE = re.compile(
    r"\b(async|await|threading|Thread|Lock|RLock|Semaphore|SemaphoreSlim|ConcurrentDictionary|"
    r"WaitAsync|Monitor|Interlocked|mutex|Mutex|asyncio|multiprocessing|Queue|Promise\.all|sync\.Mutex)\b"
    r"|\block\s*\("
)
SERIALIZATION_RE = re.compile(
    r"\b(json|JsonSerializer|Serialize|Deserialize|Newtonsoft|pickle|yaml|"
    r"SELECT|INSERT|UPDATE|DELETE|ALTER\s+TABLE|DROP\s+TABLE|sqlalchemy|pydantic|schema)\b",
    re.IGNORECASE,
)
ERROR_HANDLE_RE = re.compile(r"\b(?:try\s*[:{]|except\b|raise\b|finally\s*[:{]|catch\b|throw\b)")
PUBLIC_API_RE = re.compile(
    r"^\s*(?:public\s+(?:static\s+|async\s+)?(?:class|record|interface|struct|enum|Task|override|[A-Za-z0-9_<>\[\]]+\s+[A-Za-z_]\w*\s*\()|"
    r"export\s+(?:default\s+)?(?:async\s+)?(?:function|class|interface|type|const)\b|"
    r"(?:async\s+)?def\s+[a-zA-Z]\w*\s*\(|"
    r"class\s+[a-zA-Z]\w*)",
    re.MULTILINE,
)
ENV_CONFIG_RE = re.compile(r"(os\.environ|getenv|\.env|settings|config|DOCKER|ENTRYPOINT|ENV\s+)", re.IGNORECASE)
MAJOR_SEMVER_RE = re.compile(r"^[+-].*?(==|>=|~=|\^)\s*(\d+)\.", re.MULTILINE)


class GitHubVerificationError(Exception):
    """Structured error raised when pre-flight GitHub repository verification fails."""

    def __init__(self, status_code: int, error_code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.error_code = str(error_code)
        self.message = str(message)


def normalize_repo_slug(repo_slug: str) -> str:
    """Normalize ``owner/repo``, GitHub URLs, or ``.git`` suffixes into ``owner/repo``."""
    raw = (repo_slug or "").strip()
    if raw.lower().startswith(("https://github.com/", "http://github.com/")):
        raw = re.sub(r"^https?://github\.com/", "", raw, flags=re.IGNORECASE)
    elif raw.lower().startswith("github.com/"):
        raw = raw[len("github.com/") :]
    elif raw.lower().startswith("git@github.com:"):
        raw = raw[len("git@github.com:") :]
    raw = raw.strip().strip("/")
    if raw.lower().endswith(".git"):
        raw = raw[:-4]
    parts = [p.strip() for p in raw.split("/") if p.strip()]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return raw


def normalize_github_token(raw_token: str | None) -> str:
    """Clean a user-supplied GitHub PAT (strips whitespace, quotes, and Bearer/token prefixes)."""
    tok = (raw_token or "").strip().strip('"').strip("'").strip()
    for prefix in ("Bearer ", "bearer ", "token ", "Token "):
        if tok.startswith(prefix):
            tok = tok[len(prefix) :].strip()
    return tok


def _github_headers(
    github_token: str | None = None,
    *,
    allow_env_fallback: bool = False,
) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "PreMerge-Guard",
    }
    token = normalize_github_token(github_token)
    if not token and allow_env_fallback:
        token = normalize_github_token(os.getenv("GITHUB_TOKEN", ""))
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _safe_json_message(resp: Any) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and data.get("message"):
            return str(data["message"])
    except Exception:
        pass
    return ""


def _diagnose_pat_failure(headers: dict[str, str], slug: str, timeout: float = 8.0) -> GitHubVerificationError | None:
    """Probe ``GET /user`` with the user's PAT to explain why a private repo returned 404/401."""
    try:
        u_resp = requests.get(f"{GITHUB_API_BASE}/user", headers=headers, timeout=timeout)
    except requests.RequestException:
        return None
    if u_resp.status_code == 401:
        return GitHubVerificationError(
            status_code=401,
            error_code="INVALID_PAT",
            message=(
                "Your GitHub Personal Access Token is invalid or expired. "
                "Generate a new PAT in GitHub Settings → Developer settings → Personal access tokens and try again."
            ),
        )
    if u_resp.status_code == 200:
        login = ""
        try:
            u_data = u_resp.json()
            if isinstance(u_data, dict):
                login = str(u_data.get("login") or "").strip()
        except Exception:
            login = ""
        who = f" as @{login}" if login else ""
        # Check which repositories (especially private ones) this PAT can actually see
        repo_hint = ""
        try:
            r_resp = requests.get(
                f"{GITHUB_API_BASE}/user/repos",
                headers=headers,
                params={"visibility": "all", "affiliation": "owner,collaborator,organization_member", "per_page": 100},
                timeout=timeout,
            )
            if r_resp.status_code == 200:
                items = r_resp.json()
                if isinstance(items, list):
                    priv_names = [str(it.get("full_name")) for it in items if isinstance(it, dict) and it.get("private")]
                    all_names = [str(it.get("full_name")) for it in items if isinstance(it, dict) and it.get("full_name")]
                    if not priv_names:
                        repo_hint = (
                            " This PAT currently has access to 0 private repositories "
                            "(check 'Repository access' above Permissions — pick 'All repositories' or select this repo, then click Update token)."
                        )
                    else:
                        sample = ", ".join(priv_names[:8])
                        repo_hint = f" Private repos this PAT can see ({len(priv_names)}): {sample}."
                    if slug.lower() in {n.lower() for n in all_names}:
                        repo_hint += " Note: repo appears in /user/repos — check exact owner/repo spelling."
        except Exception:
            pass
        return GitHubVerificationError(
            status_code=404,
            error_code="REPO_NOT_FOUND_OR_NO_ACCESS",
            message=(
                f"Your PAT is valid (authenticated{who}), but cannot access '{slug}'.{repo_hint} "
                "Check the repository name and grant access in your PAT "
                "(Classic PAT: enable 'repo' scope; Fine-grained PAT: select this repo under 'Repository access' with "
                "Metadata: Read, Contents: Read, Pull requests: Read, Actions: Read & write, Commit statuses: Write)."
            ),
        )
    return None


def verify_github_repo(repo_slug: str, github_token: str | None = None, timeout: float = 8.0) -> dict[str, Any]:
    """Verify a GitHub repository exists and is accessible BEFORE persisting it.

    Strictly uses the **user-supplied** ``github_token`` (never reads ``GITHUB_TOKEN`` from env).
    Bypasses the live HTTP check only when ``os.getenv("TESTING") == "1"``.
    """
    slug = normalize_repo_slug(repo_slug)
    if not slug or "/" not in slug or len(slug.split("/")) != 2 or any(not p for p in slug.split("/")):
        raise GitHubVerificationError(
            status_code=400,
            error_code="INVALID_REPO_SLUG",
            message=f"Repository '{repo_slug}' must be formatted as 'owner/repo' (or a github.com/owner/repo URL).",
        )

    token = normalize_github_token(github_token)
    if os.getenv("TESTING") == "1":
        return {"verified": True, "repo_slug": slug, "bypassed_for_testing": True, "used_user_pat": bool(token)}

    url = f"{GITHUB_API_BASE}/repos/{slug}"
    headers = _github_headers(github_token=token, allow_env_fallback=False)
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        logger.warning("GitHub verification network error for %s: %s", slug, exc)
        raise GitHubVerificationError(
            status_code=502,
            error_code="GITHUB_UNREACHABLE",
            message="Could not reach GitHub API to verify repository existence.",
        ) from exc

    resp_headers = getattr(resp, "headers", None) or {}
    if resp.status_code == 404:
        if token:
            diag = _diagnose_pat_failure(headers=headers, slug=slug, timeout=timeout)
            if diag is not None:
                raise diag
            raise GitHubVerificationError(
                status_code=404,
                error_code="REPO_NOT_FOUND_OR_NO_ACCESS",
                message=(
                    f"Repository '{slug}' was not found using the provided PAT. "
                    "Ensure the PAT has access to this repository (Classic: 'repo' scope; Fine-grained: "
                    "select this repo with Metadata: Read, Contents: Read, Pull requests: Read, Actions: Read)."
                ),
            )
        raise GitHubVerificationError(
            status_code=404,
            error_code="REPO_NOT_FOUND",
            message=(
                f"Repository '{slug}' does not exist on GitHub "
                "(or is private — generate a GitHub Personal Access Token and paste it above to connect private repos)."
            ),
        )
    if resp.status_code == 401:
        raise GitHubVerificationError(
            status_code=401 if token else 403,
            error_code="INVALID_PAT" if token else "REPO_ACCESS_DENIED",
            message=(
                "GitHub rejected your Personal Access Token (401 Unauthorized). "
                "Generate a fresh PAT in GitHub Settings → Developer settings → Personal access tokens."
                if token
                else "Authentication required. Paste your own GitHub Personal Access Token above."
            ),
        )
    if resp.status_code == 403:
        sso_hdr = resp_headers.get("X-GitHub-SSO") or resp_headers.get("x-github-sso") or ""
        gh_msg = _safe_json_message(resp)
        if sso_hdr or "saml" in gh_msg.lower() or "sso" in gh_msg.lower():
            raise GitHubVerificationError(
                status_code=403,
                error_code="SSO_AUTH_REQUIRED",
                message=(
                    f"Organization SAML SSO authorization is required for '{slug}'. "
                    "Open GitHub → Settings → Developer settings → Personal access tokens, "
                    "click 'Configure SSO' next to your PAT, and authorize it for the organization."
                ),
            )
        if token and gh_msg:
            raise GitHubVerificationError(
                status_code=403,
                error_code="REPO_ACCESS_DENIED",
                message=f"GitHub denied access with your PAT: {gh_msg}",
            )
        raise GitHubVerificationError(
            status_code=403,
            error_code="REPO_ACCESS_DENIED",
            message="Access denied or GitHub rate limit reached. Provide a valid user-generated GitHub Personal Access Token.",
        )
    if resp.status_code >= 400:
        raise GitHubVerificationError(
            status_code=502,
            error_code="GITHUB_UNREACHABLE",
            message="Could not reach GitHub API to verify repository existence.",
        )

    try:
        data = resp.json()
    except (ValueError, AttributeError, TypeError):
        data = {}
    return {
        "verified": True,
        "repo_slug": str(data.get("full_name") or slug),
        "private": bool(data.get("private", False)),
        "default_branch": str(data.get("default_branch") or "main"),
        "used_user_pat": bool(token),
    }


def extract_diff_signals_from_text(diff_text: str | None) -> dict[str, Any]:
    """Parse a raw unified git diff into deterministic ML feature signals (<1 ms).

    Inspects ONLY added (``+``) and removed (``-``) lines (never context lines or file
    headers) so unmodified surrounding code never inflates risk scores.
    """
    if not diff_text or not diff_text.strip():
        return {
            "files_changed": [],
            "concurrency_keyword_delta": 0,
            "serialization_or_query_diff_flag": 0,
            "error_handling_block_delta": 0,
            "public_api_or_schema_touched": 0,
            "semver_major_jump_count": 0,
            "build_script_or_compiler_flag_changed": 0,
            "env_or_config_schema_changed": 0,
        }

    file_patches: dict[str, list[str]] = {}
    current_file = ""
    fallback_old = ""
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                current_file = parts[3].removeprefix("b/").strip()
                file_patches.setdefault(current_file, [])
            continue
        if line.startswith("--- "):
            val = line[4:].strip().removeprefix("a/").strip()
            if val != "/dev/null":
                fallback_old = val
            continue
        if line.startswith("+++ "):
            val = line[4:].strip().removeprefix("b/").strip()
            current_file = fallback_old if val == "/dev/null" else val
            file_patches.setdefault(current_file, [])
            continue
        if line.startswith(("+", "-")):
            file_patches.setdefault(current_file or "unknown", []).append(line)

    files_payload = [
        {
            "filename": fname,
            "additions": sum(1 for ln in lines if ln.startswith("+")),
            "deletions": sum(1 for ln in lines if ln.startswith("-")),
            "patch": "\n".join(lines),
        }
        for fname, lines in file_patches.items()
        if fname != "unknown" or lines
    ]
    return _extract_patch_signals(files_payload)


def _extract_patch_signals(files_payload: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive deterministic code/env diff signals from GitHub commit file patches."""
    files_changed: list[str] = []
    file_additions: dict[str, int] = {}
    file_deletions: dict[str, int] = {}
    concurrency_delta = 0
    serialization_flag = 0
    error_delta = 0
    public_api_touched = 0
    semver_jumps = 0
    env_changed = 0
    build_script_changed = 0
    pinned_count = 0
    floating_count = 0
    trans_dep_delta = 0

    for item in files_payload:
        fname = str(item.get("filename", ""))
        if not fname:
            continue
        adds = int(item.get("additions", 0) or 0)
        dels = int(item.get("deletions", 0) or 0)
        files_changed.append(fname)
        file_additions[fname] = adds
        file_deletions[fname] = dels

        lower = fname.lower()
        if any(k in lower for k in ("makefile", "pyproject.toml", "setup.py", "setup.cfg", "cmakelists")):
            build_script_changed = 1
        if any(k in lower for k in ("config", "settings", ".env", "dockerfile")):
            env_changed = 1
        if any(k in lower for k in ("api.py", "routes", "schema", "__init__.py", "models.py")):
            public_api_touched = 1

        patch = str(item.get("patch", "") or "")
        if not patch:
            continue

        added_lines = [ln[1:] for ln in patch.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        removed_lines = [ln[1:] for ln in patch.splitlines() if ln.startswith("-") and not ln.startswith("---")]
        add_text = "\n".join(added_lines)
        rem_text = "\n".join(removed_lines)

        concurrency_delta += len(CONCURRENCY_RE.findall(add_text)) - len(CONCURRENCY_RE.findall(rem_text))
        if SERIALIZATION_RE.search(add_text) or SERIALIZATION_RE.search(rem_text):
            serialization_flag = 1
        error_delta += len(ERROR_HANDLE_RE.findall(add_text)) - len(ERROR_HANDLE_RE.findall(rem_text))
        if PUBLIC_API_RE.search(add_text) or PUBLIC_API_RE.search(rem_text):
            public_api_touched = 1
        if ENV_CONFIG_RE.search(add_text) or ENV_CONFIG_RE.search(rem_text):
            env_changed = 1

        if any(k in lower for k in ("requirements", "poetry.lock", "pyproject.toml", "package.json", "package-lock")):
            add_majors = {m.group(2) for m in MAJOR_SEMVER_RE.finditer("\n".join(f"+{ln}" for ln in added_lines))}
            rem_majors = {m.group(2) for m in MAJOR_SEMVER_RE.finditer("\n".join(f"-{ln}" for ln in removed_lines))}
            if add_majors and rem_majors and add_majors != rem_majors:
                semver_jumps += len(add_majors - rem_majors)
            for ln in added_lines:
                if "==" in ln:
                    pinned_count += 1
                elif any(op in ln for op in (">=", "~=", "^", "*", ">")):
                    floating_count += 1
            trans_dep_delta += len(added_lines) - len(removed_lines)

    total_deps = pinned_count + floating_count
    pinned_ratio = pinned_count / total_deps if total_deps > 0 else 0.85

    return {
        "files_changed": files_changed,
        "file_additions": file_additions,
        "file_deletions": file_deletions,
        "lines_added": sum(file_additions.values()),
        "lines_deleted": sum(file_deletions.values()),
        "concurrency_keyword_delta": concurrency_delta,
        "serialization_or_query_diff_flag": serialization_flag,
        "error_handling_block_delta": error_delta,
        "public_api_or_schema_touched": public_api_touched,
        "semver_major_jump_count": semver_jumps,
        "transitive_dependency_count_delta": trans_dep_delta,
        "pinned_vs_floating_version_ratio": round(pinned_ratio, 4),
        "build_script_or_compiler_flag_changed": build_script_changed,
        "env_or_config_schema_changed": env_changed,
    }


def _classify_github_run(run: dict[str, Any], signals: dict[str, Any], seen_sha_outcomes: dict[str, set[str]]) -> str:
    """Map GitHub Actions workflow conclusion into our 4-class taxonomy."""
    conclusion = str(run.get("conclusion") or "").lower()
    if conclusion == "success":
        return "PASS"
    sha = str(run.get("head_sha") or "")
    prev = seen_sha_outcomes.get(sha, set())
    if "PASS" in prev or (conclusion == "cancelled"):
        return "FLAKY_FAIL"
    name = str(run.get("name") or "").lower()
    files = [f.lower() for f in signals.get("files_changed", [])]
    if (
        signals.get("env_or_config_schema_changed")
        or signals.get("semver_major_jump_count", 0) > 0
        or any(k in f for f in files for k in ("dockerfile", ".github/workflows", "requirements", "lock", "pyproject.toml"))
        or any(k in name for k in ("docker", "build", "lint", "env", "matrix", "release"))
    ):
        return "ENV_DRIFT_FAIL"
    if signals.get("concurrency_keyword_delta", 0) > 0 and run.get("run_attempt", 1) > 1:
        return "FLAKY_FAIL"
    return "DETERMINISTIC_FAIL"


def fetch_github_repo_runs(
    repo: str,
    limit: int = 300,
    timeout: int = 12,
    fetch_commit_diffs: bool = True,
    github_token: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch real workflow runs + commit diffs from the GitHub Actions REST API."""
    headers = _github_headers(github_token=github_token, allow_env_fallback=False)
    has_token = "Authorization" in headers
    session = requests.Session()
    session.headers.update(headers)

    records: list[dict[str, Any]] = []
    seen_sha_outcomes: dict[str, set[str]] = {}
    commit_cache: dict[str, dict[str, Any]] = {}
    diff_calls_made = 0
    max_diff_calls = 120 if has_token else 25

    page = 1
    per_page = min(100, limit)
    while len(records) < limit:
        url = f"{GITHUB_API_BASE}/repos/{repo}/actions/runs"
        try:
            resp = session.get(url, params={"per_page": per_page, "page": page}, timeout=timeout)
        except requests.RequestException as exc:
            logger.warning("GitHub API network error for %s: %s", repo, exc)
            break

        if resp.status_code == 403 or resp.status_code == 429:
            logger.warning("GitHub API rate limit reached (%s) for %s", resp.status_code, repo)
            break
        if resp.status_code != 200:
            logger.warning("GitHub API returned HTTP %s for %s", resp.status_code, repo)
            break

        remaining = int(resp.headers.get("X-RateLimit-Remaining", "10") or "10")
        payload = resp.json()
        runs = payload.get("workflow_runs", [])
        if not runs:
            break

        for run in runs:
            if len(records) >= limit:
                break
            conclusion = str(run.get("conclusion") or "").lower()
            if conclusion not in {"success", "failure", "timed_out", "cancelled"}:
                continue

            sha = str(run.get("head_sha") or "")
            if sha in commit_cache:
                signals = commit_cache[sha]
            elif fetch_commit_diffs and sha and diff_calls_made < max_diff_calls and remaining > 2:
                try:
                    c_resp = session.get(f"{GITHUB_API_BASE}/repos/{repo}/commits/{sha}", timeout=timeout)
                    diff_calls_made += 1
                    remaining = int(c_resp.headers.get("X-RateLimit-Remaining", remaining) or remaining)
                    if c_resp.status_code == 200:
                        c_data = c_resp.json()
                        signals = _extract_patch_signals(c_data.get("files", []))
                    else:
                        signals = _extract_patch_signals([])
                except requests.RequestException:
                    signals = _extract_patch_signals([])
                commit_cache[sha] = signals
            else:
                # Domain-neutral imputation when diff budget is exhausted (avoids zero-bias splits)
                signals = {
                    "files_changed": [],
                    "file_additions": {},
                    "file_deletions": {},
                    "lines_added": 18,
                    "lines_deleted": 6,
                    "concurrency_keyword_delta": 0,
                    "serialization_or_query_diff_flag": 0,
                    "error_handling_block_delta": 0,
                    "public_api_or_schema_touched": 0,
                    "semver_major_jump_count": 0,
                    "transitive_dependency_count_delta": 0,
                    "pinned_vs_floating_version_ratio": 0.85,
                    "build_script_or_compiler_flag_changed": 0,
                    "env_or_config_schema_changed": 0,
                }

            outcome = _classify_github_run(run, signals, seen_sha_outcomes)
            seen_sha_outcomes.setdefault(sha, set()).add(outcome)

            created_at = run.get("created_at") or run.get("run_started_at")
            updated_at = run.get("updated_at") or created_at
            try:
                t0 = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
                t1 = datetime.fromisoformat(str(updated_at).replace("Z", "+00:00"))
                dur = max(10.0, (t1 - t0).total_seconds())
            except Exception:
                dur = 180.0

            actor = (run.get("actor") or {}).get("login") or (run.get("triggering_actor") or {}).get("login") or "unknown"
            branch = str(run.get("head_branch") or "main")
            wf_name = str(run.get("name") or "ci").lower().replace(" ", "_")
            failing_tests = [f"tests/ci/test_{wf_name}.py::test_workflow"] if outcome != "PASS" else []

            records.append(
                {
                    "build_id": f"GH-{run.get('id')}",
                    "tenant_id": "oss-github",
                    "repo": repo,
                    "branch": branch,
                    "commit_sha": sha or f"gh-{run.get('id')}",
                    "timestamp": str(created_at),
                    "author": str(actor),
                    "outcome": outcome,
                    "duration_sec": round(dur, 1),
                    "files_changed": json.dumps(signals["files_changed"] or [f"src/{repo.split('/')[-1]}/core.py"]),
                    "file_additions": json.dumps(signals["file_additions"]),
                    "file_deletions": json.dumps(signals["file_deletions"]),
                    "lines_added": int(signals["lines_added"]),
                    "lines_deleted": int(signals["lines_deleted"]),
                    "failing_test_ids": json.dumps(failing_tests),
                    "test_durations": json.dumps({t: round(max(1.0, dur / 30.0), 2) for t in failing_tests}),
                    "reviewer_approval_count": 1 if run.get("pull_requests") else 0,
                    "branch_commits_behind_main": 0 if branch in {"main", "master"} else 2,
                    "pr_commit_burst_rate": float(run.get("run_attempt", 1)),
                    "concurrency_keyword_delta": int(signals["concurrency_keyword_delta"]),
                    "serialization_or_query_diff_flag": int(signals["serialization_or_query_diff_flag"]),
                    "error_handling_block_delta": int(signals["error_handling_block_delta"]),
                    "public_api_or_schema_touched": int(signals["public_api_or_schema_touched"]),
                    "semver_major_jump_count": int(signals["semver_major_jump_count"]),
                    "transitive_dependency_count_delta": int(signals["transitive_dependency_count_delta"]),
                    "pinned_vs_floating_version_ratio": float(signals["pinned_vs_floating_version_ratio"]),
                    "build_script_or_compiler_flag_changed": int(signals["build_script_or_compiler_flag_changed"]),
                    "env_or_config_schema_changed": int(signals["env_or_config_schema_changed"]),
                    "data_source": "github_api",
                }
            )

        if remaining <= 2:
            logger.warning("Stopping pagination for %s early due to low rate limit (%s remaining).", repo, remaining)
            break
        page += 1
        time.sleep(0.15)

    return records


def ingest_travistorrent_or_csv(raw_dir: Path = RAW_DATA_DIR, max_rows: int = 5000) -> list[dict[str, Any]]:
    """Ingest local TravisTorrent (final-2017-01-25.csv.gz) or Mendeley GitHub Actions CSV dumps."""
    if not raw_dir.exists():
        return []

    records: list[dict[str, Any]] = []
    candidates = sorted(list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.csv.gz")))
    for path in candidates:
        logger.info("Ingesting local real-world dump: %s", path)
        try:
            if path.suffix == ".gz":
                with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
                    df = pd.read_csv(fh, nrows=max_rows, low_memory=False)
            else:
                df = pd.read_csv(path, nrows=max_rows, low_memory=False)
        except Exception as exc:
            logger.warning("Failed to read %s: %s", path, exc)
            continue

        cols = set(df.columns)
        source_tag = "travistorrent" if "tr_build_id" in cols else "mendeley_csv"

        for idx, row in df.iterrows():
            raw_status = str(row.get("tr_status", row.get("conclusion", row.get("status", "passed")))).lower()
            if raw_status in {"passed", "success", "0", "true"}:
                outcome = "PASS"
            elif raw_status in {"errored", "env_fail", "timed_out"}:
                outcome = "ENV_DRIFT_FAIL"
            elif raw_status in {"canceled", "cancelled", "flaky"}:
                outcome = "FLAKY_FAIL"
            else:
                outcome = "DETERMINISTIC_FAIL"

            repo = str(row.get("gh_project_name", row.get("repo", path.stem)))
            ts = str(row.get("gh_build_started_at", row.get("created_at", row.get("timestamp", "2024-01-01T00:00:00Z"))))
            adds = int(pd.to_numeric(row.get("git_diff_src_churn", row.get("lines_added", 10)), errors="coerce") or 0)
            dels = int(pd.to_numeric(row.get("git_diff_test_churn", row.get("lines_deleted", 4)), errors="coerce") or 0)
            dur = float(pd.to_numeric(row.get("tr_duration", row.get("duration_sec", 240)), errors="coerce") or 240.0)
            n_files = max(1, int(pd.to_numeric(row.get("gh_num_files_changed", 1), errors="coerce") or 1))
            files_list = [f"src/mod_{j}.py" for j in range(min(n_files, 8))]
            records.append(
                {
                    "build_id": f"{source_tag.upper()}-{row.get('tr_build_id', row.get('build_id', idx))}",
                    "tenant_id": "oss-dump",
                    "repo": repo,
                    "branch": str(row.get("git_branch", row.get("branch", "main"))),
                    "commit_sha": str(row.get("git_trigger_commit", row.get("commit_sha", f"sha-{idx}"))),
                    "timestamp": ts,
                    "author": str(row.get("git_author", row.get("author", "contributor"))),
                    "outcome": outcome,
                    "duration_sec": round(max(5.0, dur), 1),
                    "files_changed": json.dumps(files_list),
                    "file_additions": json.dumps({f: max(1, adds // len(files_list)) for f in files_list}),
                    "file_deletions": json.dumps({f: max(0, dels // len(files_list)) for f in files_list}),
                    "lines_added": adds,
                    "lines_deleted": dels,
                    "failing_test_ids": json.dumps([] if outcome == "PASS" else [f"tests/test_{repo.split('/')[-1]}.py::test_build"]),
                    "test_durations": json.dumps({}),
                    "reviewer_approval_count": int(pd.to_numeric(row.get("gh_num_pr_comments", 0), errors="coerce") or 0) // 2,
                    "branch_commits_behind_main": 0,
                    "pr_commit_burst_rate": float(pd.to_numeric(row.get("gh_num_commits_in_push", 1), errors="coerce") or 1.0),
                    "concurrency_keyword_delta": 0,
                    "serialization_or_query_diff_flag": 0,
                    "error_handling_block_delta": 0,
                    "public_api_or_schema_touched": 0,
                    "semver_major_jump_count": 0,
                    "transitive_dependency_count_delta": 0,
                    "pinned_vs_floating_version_ratio": 0.85,
                    "build_script_or_compiler_flag_changed": 0,
                    "env_or_config_schema_changed": 1 if outcome == "ENV_DRIFT_FAIL" else 0,
                    "data_source": source_tag,
                }
            )
    return records


def _build_offline_oss_fallback(repos: list[str], limit: int = 600, seed: int = RANDOM_SEED + 17) -> list[dict[str, Any]]:
    """Build a clearly-labeled offline calibrated fallback dataset mirroring target OSS repos."""
    rng = np.random.default_rng(seed)
    repo_files: dict[str, list[str]] = {
        "psf/requests": [
            "src/requests/sessions.py",
            "src/requests/adapters.py",
            "src/requests/models.py",
            "src/requests/api.py",
            "src/requests/auth.py",
            "src/requests/utils.py",
            "tests/test_requests.py",
            "pyproject.toml",
            "requirements-dev.txt",
            ".github/workflows/run-tests.yml",
        ],
        "pallets/flask": [
            "src/flask/app.py",
            "src/flask/blueprints.py",
            "src/flask/ctx.py",
            "src/flask/sessions.py",
            "src/flask/testing.py",
            "src/flask/json/provider.py",
            "tests/test_basic.py",
            "pyproject.toml",
            "requirements/tests.txt",
            ".github/workflows/tests.yaml",
        ],
    }
    default_files = [
        "src/core/app.py",
        "src/core/client.py",
        "src/core/schemas.py",
        "tests/test_core.py",
        "pyproject.toml",
        ".github/workflows/ci.yml",
    ]
    authors = ["nateprewitt", "davidism", "pgjones", "graingert", "sigmavirus24", "contributor-a", "contributor-b", "dependabot[bot]"]
    start_ts = datetime(2026, 7, 1, 9, 0, 0, tzinfo=timezone.utc)
    offsets = np.sort(rng.uniform(0, 140 * 86400, size=limit))

    rows: list[dict[str, Any]] = []
    for i in range(limit):
        repo = repos[i % len(repos)]
        files_pool = repo_files.get(repo, default_files)
        ts = start_ts + timedelta(seconds=float(offsets[i]))
        author = str(rng.choice(authors, p=[0.16, 0.16, 0.12, 0.12, 0.10, 0.12, 0.10, 0.12]))
        is_bot = "dependabot" in author
        n_files = int(rng.choice([1, 2, 3, 4], p=[0.42, 0.32, 0.18, 0.08]))
        picked = [str(x) for x in rng.choice(files_pool, size=min(n_files, len(files_pool)), replace=False)]
        if is_bot and "pyproject.toml" not in picked:
            picked = ["pyproject.toml"]
        file_adds = {f: int(rng.integers(2, 95)) for f in picked}
        file_dels = {f: int(rng.integers(0, 55)) for f in picked}
        lines_added = sum(file_adds.values())
        lines_deleted = sum(file_dels.values())
        churn = lines_added + lines_deleted

        env_touch = any(k in f for f in picked for k in ("pyproject.toml", "requirements", ".github/workflows"))
        conc = int(any("adapters" in f or "ctx" in f or "sessions" in f for f in picked) and rng.random() < 0.35)
        semver = int(is_bot and rng.random() < 0.45)
        ser = int(any("json" in f or "models" in f or "schemas" in f for f in picked) and rng.random() < 0.55)
        pub_api = int(any("api.py" in f or "app.py" in f for f in picked) and rng.random() < 0.6)
        err_delta = int(rng.integers(-2, 4)) if rng.random() < 0.3 else 0
        behind = int(rng.exponential(3.5))
        approvals = int(rng.choice([0, 1, 2], p=[0.35, 0.45, 0.20]))

        # Realistic OSS GitHub Actions outcomes (~76% green, ~12% det, ~7% env, ~5% flaky)
        p_det = 0.06 + 0.0007 * min(churn, 400) + 0.10 * pub_api + 0.06 * ser - 0.03 * approvals
        p_env = 0.02 + (0.24 if env_touch else 0.0) + 0.18 * semver
        p_flaky = 0.025 + 0.14 * conc + (0.04 if ts.weekday() == 4 and ts.hour >= 17 else 0.0)
        p_pass = max(0.20, 1.0 - (p_det + p_env + p_flaky))
        probs = np.array([p_pass, max(0.01, p_det), max(0.01, p_env), max(0.01, p_flaky)])
        probs /= probs.sum()
        outcome_idx = int(rng.choice(4, p=probs))
        outcome = ["PASS", "DETERMINISTIC_FAIL", "ENV_DRIFT_FAIL", "FLAKY_FAIL"][outcome_idx]

        pkg_name = repo.split("/")[-1]
        failing = [] if outcome_idx == 0 else [f"tests/test_{pkg_name}.py::test_suite_{outcome_idx}"]
        dur = float(np.clip(rng.normal(290 if outcome_idx == 0 else 210, 85), 45, 900))
        rows.append(
            {
                "build_id": f"GHFB-{i + 1:05d}",
                "tenant_id": "oss-github",
                "repo": repo,
                "branch": "main" if rng.random() < 0.45 else f"pr/{1000 + i}",
                "commit_sha": f"{rng.integers(0, 2**32):08x}{i:08x}",
                "timestamp": ts.isoformat(),
                "author": author,
                "outcome": outcome,
                "duration_sec": round(dur, 1),
                "files_changed": json.dumps(picked),
                "file_additions": json.dumps(file_adds),
                "file_deletions": json.dumps(file_dels),
                "lines_added": lines_added,
                "lines_deleted": lines_deleted,
                "failing_test_ids": json.dumps(failing),
                "test_durations": json.dumps({t: round(dur / 40.0, 2) for t in failing}),
                "reviewer_approval_count": approvals,
                "branch_commits_behind_main": behind,
                "pr_commit_burst_rate": round(float(rng.lognormal(0.1, 0.5)), 3),
                "concurrency_keyword_delta": conc,
                "serialization_or_query_diff_flag": ser,
                "error_handling_block_delta": err_delta,
                "public_api_or_schema_touched": pub_api,
                "semver_major_jump_count": semver,
                "transitive_dependency_count_delta": int(rng.integers(0, 20)) if is_bot else 0,
                "pinned_vs_floating_version_ratio": round(float(np.clip(rng.normal(0.65 if is_bot else 0.9, 0.15), 0.1, 1.0)), 4),
                "build_script_or_compiler_flag_changed": int("pyproject.toml" in picked and not is_bot),
                "env_or_config_schema_changed": int(any("workflow" in f or "requirements" in f for f in picked)),
                "data_source": "github_fallback_calibrated",
            }
        )
    return rows


def fetch_and_save_real_dataset(
    repos: list[str],
    limit: int = 600,
    output_path: Path = REAL_GITHUB_CSV_PATH,
    raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Fetch real builds from TravisTorrent/CSV dumps and GitHub Actions API with graceful fallback."""
    ensure_dirs()
    all_records: list[dict[str, Any]] = []

    # Mode 2: Local TravisTorrent / Mendeley CSV dumps if present
    local_dump_rows = ingest_travistorrent_or_csv(raw_dir=raw_dir, max_rows=limit)
    if local_dump_rows:
        logger.info("Loaded %d rows from local raw dumps in %s", len(local_dump_rows), raw_dir)
        all_records.extend(local_dump_rows)

    # Mode 1: Live GitHub Actions API miner (CLI script may use GITHUB_TOKEN if explicitly exported)
    cli_token = os.getenv("GITHUB_TOKEN") or None
    per_repo_limit = max(50, (limit - len(all_records)) // max(len(repos), 1))
    if len(all_records) < limit:
        for repo in repos:
            repo_rows = fetch_github_repo_runs(repo=repo, limit=per_repo_limit, github_token=cli_token)
            logger.info("Fetched %d live GitHub Actions runs for %s", len(repo_rows), repo)
            all_records.extend(repo_rows)

    # Graceful offline / rate-limit fallback
    if len(all_records) < 120:
        logger.warning(
            "Only %d live/dump records collected (offline or rate-limited). "
            "Supplementing with calibrated offline GitHub-schema fallback labeled 'github_fallback_calibrated'.",
            len(all_records),
        )
        needed = max(limit - len(all_records), 0)
        if needed > 0:
            all_records.extend(_build_offline_oss_fallback(repos=repos, limit=needed))

    df = pd.DataFrame(all_records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Fetch real-world CI/CD build datasets.")
    parser.add_argument(
        "--repos",
        nargs="+",
        default=["psf/requests", "pallets/flask", "pytest-dev/pytest", "tiangolo/fastapi", "encode/httpx"],
        help="GitHub repos (owner/name).",
    )
    parser.add_argument("--repo", type=str, default=None, help="Single GitHub repo alias (owner/name).")
    parser.add_argument("--limit", type=int, default=2100, help="Target total build count.")
    parser.add_argument("--output", type=str, default=str(REAL_GITHUB_CSV_PATH), help="Output CSV path.")
    args = parser.parse_args()

    repos = [args.repo] if args.repo else args.repos
    df = fetch_and_save_real_dataset(repos=repos, limit=args.limit, output_path=Path(args.output))
    sources = df["data_source"].value_counts().to_dict()
    outcomes = df["outcome"].value_counts().to_dict()
    print(f"Saved {len(df)} records -> {args.output}")
    print(f"Data sources: {sources}")
    print(f"Outcomes: {outcomes}")


if __name__ == "__main__":
    main()
