"""Fast (<5 ms) File & Line-Level Crash Localizer without cloning repositories.

Parses unified git diff hunks (``@@ -old_start,old_len +new_start,new_len @@``) and
combines:
  1. Tenant-scoped historical ``(repo_slug, file_path, line_bucket_25)`` failure heatmaps.
  2. Deterministic risky-token rules on added/removed lines.
  3. Optional co-failure test links from TestImpactRecommender.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Unified diff headers & hunk matcher
DIFF_FILE_RE = re.compile(r"^\+\+\+\s+(?:b/)?(.+?)\s*$")
OLD_FILE_RE = re.compile(r"^---\s+(?:a/)?(.+?)\s*$")
HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")

# Risky token rules (compiled once for <5 ms total runtime)
CONCURRENCY_RE = re.compile(
    r"\b(async|await|threading|Thread|Lock|RLock|Semaphore|SemaphoreSlim|ConcurrentDictionary|"
    r"WaitAsync|Monitor|Interlocked|mutex|Mutex|asyncio\.gather|multiprocessing|Queue|Promise\.all|go\s+func|sync\.Mutex)\b"
    r"|\block\s*\("
)
REMOVED_GUARD_RE = re.compile(
    r"\b(?:try\s*[:{]|except\b|finally\s*[:{]|catch\b|raise\b|throw\b|if\s+not\s+\w+|assert\b|rescue\b|recover\()"
)
SQL_SCHEMA_RE = re.compile(
    r"\b(SELECT|INSERT|UPDATE|DELETE|ALTER\s+TABLE|DROP\s+TABLE|CREATE\s+TABLE|MIGRAT|"
    r"sqlalchemy|alembic|cursor\.execute|prisma|sequelize|json\.loads|pickle\.loads|yaml\.load|"
    r"JsonSerializer|Serialize|Deserialize|Newtonsoft)\b",
    re.IGNORECASE,
)
SEMVER_JUMP_RE = re.compile(
    r"""([A-Za-z0-9_.\-@/]+)\s*(?:==|>=|~=|\^|":\s*"\^?|":\s*")\s*v?(\d+)\.\d+"""
)
DOCKER_YAML_RE = re.compile(
    r"^\s*(FROM|RUN|ENV|ENTRYPOINT|CMD|COPY|ADD|ARG|WORKDIR|uses:|runs-on:|image:|ports:|volumes:)\b",
    re.IGNORECASE,
)
UNSAFE_OPS_RE = re.compile(r"\b(eval\(|exec\(|shell\s*=\s*True|verify\s*=\s*False|timeout\s*=\s*None|0\.0\.0\.0)\b")

DEP_FILES = ("requirements", "poetry.lock", "pyproject.toml", "package.json", "package-lock.json", "go.mod", "cargo.toml", ".csproj")
INFRA_FILES = ("dockerfile", "docker-compose", ".github/workflows", ".gitlab-ci", "makefile", ".env", "settings.yaml", "config.yaml")
DOCS_EXTENSIONS = (".md", ".rst", ".txt", ".adoc")


def line_bucket_25(line_number: int) -> int:
    """Bucket a 1-indexed line number into 25-line windows (1-25 -> 0, 26-50 -> 25, ...)."""
    return max(0, (max(1, int(line_number)) - 1) // 25) * 25


@dataclass
class _ParsedHunk:
    file_path: str
    start_line: int
    end_line: int
    added_lines: list[tuple[int, str]]
    removed_lines: list[str]
    context_lines: list[tuple[int, str]]


def parse_unified_diff(diff_text: str) -> list[_ParsedHunk]:
    """Parse a unified git diff string into structured hunks with exact new-file line numbers."""
    if not diff_text or not diff_text.strip():
        return []

    hunks: list[_ParsedHunk] = []
    current_file: str = ""
    fallback_old_file: str = ""
    current_hunk: _ParsedHunk | None = None
    new_line = 1

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("diff --git "):
            if current_hunk is not None:
                hunks.append(current_hunk)
                current_hunk = None
            parts = raw_line.split()
            if len(parts) >= 4:
                current_file = parts[3].removeprefix("b/").strip()
            continue

        if raw_line.startswith("--- "):
            m_old = OLD_FILE_RE.match(raw_line)
            if m_old and m_old.group(1) != "/dev/null":
                fallback_old_file = m_old.group(1).strip()
            continue

        if raw_line.startswith("+++ "):
            m_new = DIFF_FILE_RE.match(raw_line)
            if m_new:
                val = m_new.group(1).strip()
                current_file = fallback_old_file if val == "/dev/null" else val
            continue

        m_hunk = HUNK_RE.match(raw_line)
        if m_hunk:
            if current_hunk is not None:
                hunks.append(current_hunk)
            new_start = max(1, int(m_hunk.group(3)))
            new_len = int(m_hunk.group(4)) if m_hunk.group(4) is not None else 1
            new_line = new_start
            current_hunk = _ParsedHunk(
                file_path=current_file or fallback_old_file or "unknown_file",
                start_line=new_start,
                end_line=max(new_start, new_start + max(new_len - 1, 0)),
                added_lines=[],
                removed_lines=[],
                context_lines=[],
            )
            continue

        if current_hunk is None:
            continue

        if raw_line.startswith("+"):
            current_hunk.added_lines.append((new_line, raw_line[1:]))
            current_hunk.end_line = max(current_hunk.end_line, new_line)
            new_line += 1
        elif raw_line.startswith("-"):
            current_hunk.removed_lines.append(raw_line[1:])
        elif raw_line.startswith(" ") or raw_line == "":
            current_hunk.context_lines.append((new_line, raw_line[1:] if raw_line.startswith(" ") else ""))
            new_line += 1

    if current_hunk is not None:
        hunks.append(current_hunk)
    return hunks


def _detect_major_semver_jumps(added: list[tuple[int, str]], removed: list[str]) -> list[str]:
    removed_majors: dict[str, set[int]] = {}
    for line in removed:
        m = SEMVER_JUMP_RE.search(line)
        if m:
            pkg = m.group(1).lower()
            removed_majors.setdefault(pkg, set()).add(int(m.group(2)))
    jumps: list[str] = []
    for _, line in added:
        m = SEMVER_JUMP_RE.search(line)
        if m:
            pkg = m.group(1).lower()
            new_major = int(m.group(2))
            old_set = removed_majors.get(pkg)
            if old_set and any(new_major > old_m for old_m in old_set):
                jumps.append(f"{m.group(1)} ({min(old_set)}.x → {new_major}.x)")
    return jumps


def _build_snippet_preview(hunk: _ParsedHunk, max_lines: int = 4) -> str:
    """Build a compact preview of the riskiest added lines with line numbers."""
    if hunk.added_lines:
        lines = [f"L{ln}: + {txt.strip()}" for ln, txt in hunk.added_lines[:max_lines]]
    elif hunk.removed_lines:
        lines = [f"L{hunk.start_line}: - {txt.strip()}" for txt in hunk.removed_lines[:max_lines]]
    else:
        lines = [f"L{ln}:   {txt.strip()}" for ln, txt in hunk.context_lines[:max_lines]]
    return "\n".join(lines)[:320]


def localize_crash_hotspots(
    diff_text: str | None = None,
    files_changed: list[str] | None = None,
    heatmap_lookup: dict[tuple[str, int], dict[str, Any]] | None = None,
    co_failure_tests: list[str] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Score unified diff hunks and return top-K ``suspected_hotspots`` in <5 ms.

    Each hotspot includes: ``file``, ``start_line``, ``end_line``, ``line_risk_score`` (0–100),
    ``crash_category``, ``reason``, ``code_snippet_preview``, and optional ``linked_tests``.
    """
    heatmap = heatmap_lookup or {}
    linked_tests = list(co_failure_tests or [])[:3]
    hunks = parse_unified_diff(diff_text or "")

    scored: list[dict[str, Any]] = []

    if hunks:
        for hunk in hunks:
            fpath = hunk.file_path.replace("\\", "/")
            lower = fpath.lower()
            added_text = "\n".join(txt for _, txt in hunk.added_lines)
            removed_text = "\n".join(hunk.removed_lines)

            is_docs = lower.endswith(DOCS_EXTENSIONS) and "requirements" not in lower
            is_dep = any(k in lower for k in DEP_FILES)
            is_infra = any(k in lower for k in INFRA_FILES)

            # Base score derived from diff size & file type
            score = 6.0 if is_docs else 18.0
            score += min(18.0, (len(hunk.added_lines) + len(hunk.removed_lines)) * 1.4)
            reasons: list[str] = []
            category_scores: dict[str, float] = {
                "DETERMINISTIC_FAIL": 1.0,
                "ENV_DRIFT_FAIL": 0.0,
                "FLAKY_FAIL": 0.0,
            }

            # Rule 1: Concurrency / async / locking tokens
            conc_hits = CONCURRENCY_RE.findall(added_text)
            if conc_hits:
                uniq = sorted(set(conc_hits))
                score += min(34.0, 16.0 + 6.0 * len(uniq))
                category_scores["FLAKY_FAIL"] += 32.0
                reasons.append(f"Concurrency/race primitives introduced ({', '.join(uniq[:3])})")

            # Rule 2: Removed try/except / error guards
            rem_guards = REMOVED_GUARD_RE.findall(removed_text)
            add_guards = REMOVED_GUARD_RE.findall(added_text)
            if len(rem_guards) > len(add_guards):
                delta = len(rem_guards) - len(add_guards)
                score += min(30.0, 16.0 + 7.0 * delta)
                category_scores["DETERMINISTIC_FAIL"] += 28.0
                reasons.append(f"Removed {delta} error-handling/guard statement(s)")

            # Rule 3: SQL / schema / serialization diffs
            sql_hits = SQL_SCHEMA_RE.findall(added_text)
            if sql_hits:
                uniq = sorted(set(h.upper() for h in sql_hits))
                score += min(28.0, 15.0 + 5.0 * len(uniq))
                category_scores["DETERMINISTIC_FAIL"] += 22.0
                reasons.append(f"SQL/schema/serialization change ({', '.join(uniq[:3])})")

            # Rule 4: Major semver dependency jump
            semver_jumps = _detect_major_semver_jumps(hunk.added_lines, hunk.removed_lines)
            if semver_jumps or (is_dep and ("==" in removed_text or ">=" in added_text)):
                if semver_jumps:
                    score += min(36.0, 24.0 + 6.0 * len(semver_jumps))
                    category_scores["ENV_DRIFT_FAIL"] += 38.0
                    reasons.append(f"Major semver jump detected: {', '.join(semver_jumps[:2])}")
                elif is_dep:
                    score += 18.0
                    category_scores["ENV_DRIFT_FAIL"] += 22.0
                    reasons.append("Dependency version constraint modified")

            # Rule 5: Dockerfile / CI YAML / env drift edits
            infra_hits = [ln for _, ln in hunk.added_lines if DOCKER_YAML_RE.search(ln)]
            if is_infra or infra_hits:
                score += 26.0 if is_infra else 16.0
                category_scores["ENV_DRIFT_FAIL"] += 30.0
                reasons.append("Container/CI/environment configuration modified")

            # Rule 6: Unsafe runtime operations
            unsafe_hits = UNSAFE_OPS_RE.findall(added_text)
            if unsafe_hits:
                uniq = sorted(set(unsafe_hits))
                score += 22.0
                category_scores["DETERMINISTIC_FAIL"] += 20.0
                reasons.append(f"Unsafe runtime pattern ({', '.join(uniq[:2])})")

            # Rule 7: Tenant-scoped historical (repo_slug, file_path, line_bucket_25) heatmap
            checked_buckets: set[int] = set()
            max_heat = 0.0
            heat_cat = ""
            heat_fails = 0
            for ln in range(hunk.start_line, hunk.end_line + 1, 25):
                b = line_bucket_25(ln)
                if b in checked_buckets:
                    continue
                checked_buckets.add(b)
                entry = heatmap.get((fpath, b))
                if entry:
                    w = float(entry.get("risk_weight", 0.0))
                    if w > max_heat:
                        max_heat = w
                        heat_cat = str(entry.get("last_crash_category", "DETERMINISTIC_FAIL"))
                        heat_fails = int(entry.get("fail_count", 0))
            end_b = line_bucket_25(hunk.end_line)
            if end_b not in checked_buckets and (fpath, end_b) in heatmap:
                entry = heatmap[(fpath, end_b)]
                w = float(entry.get("risk_weight", 0.0))
                if w > max_heat:
                    max_heat = w
                    heat_cat = str(entry.get("last_crash_category", "DETERMINISTIC_FAIL"))
                    heat_fails = int(entry.get("fail_count", 0))

            if max_heat > 0:
                boost = min(35.0, max_heat * 18.0)
                score += boost
                if heat_cat in category_scores:
                    category_scores[heat_cat] += boost
                reasons.append(f"Historical failure hotspot ({heat_fails} past failure(s) in L{end_b + 1}–L{end_b + 25})")

            # Co-failure test link boost
            matching_tests = [
                t for t in linked_tests
                if fpath.rsplit("/", 1)[-1].replace(".py", "") in t or any(p in t for p in fpath.split("/")[:2] if len(p) > 2)
            ]
            if matching_tests and not is_docs:
                score += 6.0

            if not reasons:
                reasons.append(
                    "Low-risk documentation or text update"
                    if is_docs
                    else "Modified executable hunk in active source module"
                )

            # Determine dominant crash category
            crash_category = max(category_scores.items(), key=lambda kv: kv[1])[0]
            if is_docs and max_heat == 0 and score < 25:
                crash_category = "LOW_RISK"

            final_score = int(round(max(2.0, min(99.0, score))))
            # Pin range tightly to added lines when available
            if hunk.added_lines:
                s_ln = hunk.added_lines[0][0]
                e_ln = hunk.added_lines[-1][0]
            else:
                s_ln = hunk.start_line
                e_ln = hunk.end_line

            scored.append(
                {
                    "file": fpath,
                    "start_line": int(s_ln),
                    "end_line": int(max(s_ln, e_ln)),
                    "line_risk_score": final_score,
                    "crash_category": crash_category,
                    "reason": "; ".join(reasons[:3]),
                    "code_snippet_preview": _build_snippet_preview(hunk),
                    "linked_tests": matching_tests[:2],
                }
            )
    elif files_changed:
        # Graceful fallback when PR payload has files_changed without raw unified diff
        for f in files_changed[:top_k * 2]:
            fpath = f.replace("\\", "/")
            lower = fpath.lower()
            is_docs = lower.endswith(DOCS_EXTENSIONS) and "requirements" not in lower
            is_infra = any(k in lower for k in INFRA_FILES + DEP_FILES)
            # Pick highest-risk historical bucket for this file if any
            best_entry = None
            best_bucket = 0
            for (hf, hb), entry in heatmap.items():
                if hf == fpath:
                    if best_entry is None or float(entry.get("risk_weight", 0.0)) > float(best_entry.get("risk_weight", 0.0)):
                        best_entry = entry
                        best_bucket = hb
            if best_entry is not None:
                score = int(round(min(95.0, 28.0 + float(best_entry.get("risk_weight", 0.0)) * 22.0)))
                s_ln, e_ln = best_bucket + 1, best_bucket + 25
                cat = str(best_entry.get("last_crash_category", "DETERMINISTIC_FAIL"))
                reason = f"Historical failure hotspot ({best_entry.get('fail_count', 1)} prior failure(s) in bucket)"
            elif is_infra:
                score, s_ln, e_ln, cat = 58, 1, 25, "ENV_DRIFT_FAIL"
                reason = "Infrastructure/dependency file touched (no diff hunks supplied)"
            elif is_docs:
                score, s_ln, e_ln, cat = 8, 1, 10, "LOW_RISK"
                reason = "Documentation file modified"
            else:
                score, s_ln, e_ln, cat = 30, 1, 25, "DETERMINISTIC_FAIL"
                reason = "Source file modified (supply unified diff for exact line localization)"

            scored.append(
                {
                    "file": fpath,
                    "start_line": s_ln,
                    "end_line": e_ln,
                    "line_risk_score": score,
                    "crash_category": cat,
                    "reason": reason,
                    "code_snippet_preview": f"// No unified diff provided for {fpath}",
                    "linked_tests": linked_tests[:2],
                }
            )

    scored.sort(key=lambda item: (-item["line_risk_score"], item["file"], item["start_line"]))
    return scored[:top_k]
