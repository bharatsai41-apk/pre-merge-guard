"""Test Impact Analysis (TIA) recommender: subword overlap + 1-hop & 2-hop time-decayed co-failure."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.features import _extract_package, _is_test_file, parse_timestamp_utc

DEFAULT_HALF_LIFE_DAYS = 21.0
DEFAULT_TEST_DURATION_SEC = 2.5

CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
STOP_TOKENS = {"src", "lib", "app", "pkg", "test", "tests", "py", "ts", "js", "go", "cs", "init", "main", "util", "utils"}


def _subword_tokens(path_or_test: str) -> set[str]:
    """Split snake_case, kebab-case, camelCase paths/test IDs into meaningful lowercase subword tokens."""
    norm = path_or_test.replace("\\", "/")
    # Strip ::test_ prefix noise while preserving function name subwords
    norm = CAMEL_SPLIT_RE.sub(r"\1 \2", norm).lower()
    raw = [t for t in TOKEN_SPLIT_RE.split(norm) if len(t) >= 2 and t not in STOP_TOKENS]
    return set(raw)


def _parse_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            return []
    return []


def _parse_dict(value: Any) -> dict[str, float]:
    if isinstance(value, dict):
        return {str(k): float(v) for k, v in value.items() if v is not None}
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return {str(k): float(v) for k, v in parsed.items() if v is not None}
        except Exception:
            return {}
    return {}


@dataclass
class TestImpactRecommender:
    """Tenant-isolated TIA engine combining:
      (a) subword token overlap (splitting snake_case / camelCase filenames),
      (b) direct 1-hop exponentially time-decayed file-to-test co-failure weights, and
      (c) 2-hop transitive co-failure weights (``file A`` co-changes with ``file B`` -> tests of ``file B``).

    Ranks candidate tests by ``failure_likelihood / (duration ^ 0.35)`` for ``pytest --exitfirst``.
    """

    half_life_days: float = DEFAULT_HALF_LIFE_DAYS
    # tenant_id -> file -> test_id -> list of (ts_epoch, outcome_weight)
    co_failures: dict[str, dict[str, dict[str, list[tuple[float, float]]]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )
    # tenant_id -> file -> list of ts_epoch
    file_touches: dict[str, dict[str, list[float]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(list))
    )
    # 2-hop file co-change graph: tenant_id -> file_a -> file_b -> list of ts_epoch
    file_cochanges: dict[str, dict[str, dict[str, list[float]]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )
    # tenant_id -> test_id -> [duration_sum, count]
    test_durations: dict[str, dict[str, list[float]]] = field(
        default_factory=lambda: defaultdict(dict)
    )
    # tenant_id -> pkg -> dict of test_id -> earliest_seen_ts_epoch
    pkg_tests: dict[str, dict[str, dict[str, float]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(dict))
    )
    # Precomputed subword token sets per test_id for O(1) lookup
    _test_tokens_cache: dict[str, set[str]] = field(default_factory=dict)

    def _get_test_tokens(self, test_id: str) -> set[str]:
        toks = self._test_tokens_cache.get(test_id)
        if toks is None:
            toks = _subword_tokens(test_id)
            self._test_tokens_cache[test_id] = toks
        return toks

    def _decay(self, age_sec: float) -> float:
        if age_sec <= 0:
            return 1.0
        half_life_sec = self.half_life_days * 86400.0
        return math.exp(-math.log(2.0) * (age_sec / half_life_sec))

    def record_build(
        self,
        tenant_id: str,
        files_changed: list[str],
        failing_test_ids: list[str],
        timestamp: Any,
        test_durations: dict[str, float] | None = None,
        outcome: str = "PASS",
    ) -> None:
        """Record a completed build into tenant-scoped 1-hop co-failure and 2-hop co-change graphs."""
        ts_epoch = parse_timestamp_utc(timestamp).timestamp()
        t_key = str(tenant_id)

        for tid, dur in (test_durations or {}).items():
            if dur is None or dur <= 0:
                continue
            prev = self.test_durations[t_key].get(tid)
            if prev is None:
                self.test_durations[t_key][tid] = [float(dur), 1.0]
            else:
                prev[0] += float(dur)
                prev[1] += 1.0
            pkg = _extract_package(tid)
            prev_ts = self.pkg_tests[t_key][pkg].get(tid)
            self.pkg_tests[t_key][pkg][tid] = ts_epoch if prev_ts is None else min(prev_ts, ts_epoch)

        # Record 2-hop file-to-file co-change edges (capped to small PRs for sharpness)
        if 2 <= len(files_changed) <= 10:
            uniq_files = list(dict.fromkeys(files_changed))
            for i, fa in enumerate(uniq_files):
                for fb in uniq_files[i + 1 :]:
                    self.file_cochanges[t_key][fa][fb].append(ts_epoch)
                    self.file_cochanges[t_key][fb][fa].append(ts_epoch)

        outcome_weight = 1.0 if outcome == "DETERMINISTIC_FAIL" else (0.75 if outcome == "ENV_DRIFT_FAIL" else 0.35)
        n_files = max(1, len(files_changed))
        for f in files_changed:
            self.file_touches[t_key][f].append(ts_epoch)
            f_pkg = _extract_package(f)
            for tid in failing_test_ids:
                t_pkg = _extract_package(tid)
                attr_w = outcome_weight if (f_pkg == t_pkg or n_files == 1) else (outcome_weight * 0.25 / n_files)
                self.co_failures[t_key][f][tid].append((ts_epoch, attr_w))
                if t_pkg == f_pkg or n_files == 1:
                    prev_ts = self.pkg_tests[t_key][f_pkg].get(tid)
                    self.pkg_tests[t_key][f_pkg][tid] = ts_epoch if prev_ts is None else min(prev_ts, ts_epoch)

    def fit_from_dataframe(self, df: pd.DataFrame, max_timestamp: Any | None = None) -> "TestImpactRecommender":
        if df.empty:
            return self
        cutoff_epoch = parse_timestamp_utc(max_timestamp).timestamp() if max_timestamp is not None else None
        for row in df.to_dict(orient="records"):
            ts_dt = parse_timestamp_utc(row.get("timestamp", datetime.now(timezone.utc)))
            if cutoff_epoch is not None and ts_dt.timestamp() >= cutoff_epoch:
                continue
            self.record_build(
                tenant_id=str(row.get("tenant_id", "demo-workspace")),
                files_changed=_parse_list(row.get("files_changed", [])),
                failing_test_ids=_parse_list(row.get("failing_test_ids", [])),
                timestamp=ts_dt,
                test_durations=_parse_dict(row.get("test_durations", {})),
                outcome=str(row.get("outcome", "PASS")),
            )
        return self

    def _avg_duration(self, tenant_id: str, test_id: str) -> float:
        entry = self.test_durations.get(tenant_id, {}).get(test_id)
        if not entry or entry[1] <= 0:
            return DEFAULT_TEST_DURATION_SEC
        return max(0.25, entry[0] / entry[1])

    def _file_1hop_probs(self, t_key: str, file_path: str, ref_epoch: float) -> dict[str, float]:
        file_map = self.co_failures.get(t_key, {}).get(file_path)
        if not file_map:
            return {}
        denom = sum(self._decay(ref_epoch - ts) for ts in self.file_touches.get(t_key, {}).get(file_path, []) if ts < ref_epoch)
        total_cf_mass = sum(
            w * self._decay(ref_epoch - ts)
            for evs in file_map.values()
            for ts, w in evs
            if ts < ref_epoch
        )
        eff_denom = max(1.0, min(denom, total_cf_mass + 1.0))
        out: dict[str, float] = {}
        for tid, events in file_map.items():
            wh = sum(w * self._decay(ref_epoch - ts) for ts, w in events if ts < ref_epoch)
            if wh > 0:
                out[tid] = min(0.95, wh / eff_denom)
        return out

    def recommend_detailed(
        self,
        tenant_id: str,
        files_changed: list[str],
        reference_timestamp: Any | None = None,
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        """Rank candidate tests via subword overlap + 1-hop + 2-hop transitive co-failure."""
        t_key = str(tenant_id)
        ref_epoch = parse_timestamp_utc(reference_timestamp or datetime.now(timezone.utc)).timestamp()

        subword_scores: dict[str, float] = {}
        pkg_scores: dict[str, float] = {}
        hop1_scores: dict[str, float] = {}
        hop2_scores: dict[str, float] = {}
        reasons: dict[str, set[str]] = defaultdict(set)

        t_pkg_tests = self.pkg_tests.get(t_key, {})
        all_file_tokens: set[str] = set()
        for f in files_changed:
            all_file_tokens |= _subword_tokens(f)

        # (a) Subword token overlap + exact stem + package overlap
        for f in files_changed:
            norm = f.replace("\\", "/")
            if _is_test_file(norm):
                pkg = _extract_package(norm)
                matched = False
                for tid, first_seen in t_pkg_tests.get(pkg, {}).items():
                    if first_seen >= ref_epoch:
                        continue
                    if tid.startswith(norm):
                        subword_scores[tid] = max(subword_scores.get(tid, 0.0), 0.95)
                        reasons[tid].add("direct_test_edit")
                        matched = True
                if not matched:
                    subword_scores[norm] = max(subword_scores.get(norm, 0.0), 0.88)
                    reasons[norm].add("direct_test_edit")
                continue

            low = norm.lower()
            is_infra = any(
                k in low
                for k in (
                    "dockerfile", "docker-compose", ".env", "requirements",
                    "poetry.lock", "pyproject.toml", "package-lock", "makefile",
                    ".github/workflows", "config/", "settings.yaml",
                )
            )
            if is_infra:
                for infra_tid, w in (
                    ("tests/integration/test_env_config.py::test_settings_schema", 0.92),
                    ("tests/integration/test_deps_compat.py::test_imports_smoke", 0.90),
                    ("tests/integration/test_docker_build.py::test_image_boot", 0.84),
                ):
                    subword_scores[infra_tid] = max(subword_scores.get(infra_tid, 0.0), w)
                    pkg_scores[infra_tid] = max(pkg_scores.get(infra_tid, 0.0), 0.72)
                    reasons[infra_tid].add("infra_match")
                for tid, first_seen in t_pkg_tests.get("integration", {}).items():
                    if first_seen < ref_epoch:
                        pkg_scores[tid] = max(pkg_scores.get(tid, 0.0), 0.68)
                        reasons[tid].add("infra_match")
                continue

            pkg = _extract_package(norm)
            stem = Path(norm).stem
            f_toks = _subword_tokens(norm)
            matched_stem = False

            for tid, first_seen in t_pkg_tests.get(pkg, {}).items():
                if first_seen >= ref_epoch:
                    continue
                if f"test_{stem}.py" in tid or f"/{stem}." in tid:
                    subword_scores[tid] = max(subword_scores.get(tid, 0.0), 0.92)
                    pkg_scores[tid] = max(pkg_scores.get(tid, 0.0), 0.55)
                    reasons[tid].add("stem_subword_match")
                    matched_stem = True
                else:
                    # Subword Jaccard/overlap against real known tests in the same package
                    t_toks = self._get_test_tokens(tid)
                    overlap = len(f_toks & t_toks) / max(len(f_toks), 1)
                    if overlap > 0:
                        subword_scores[tid] = max(subword_scores.get(tid, 0.0), min(0.80, 0.35 + 0.45 * overlap))
                        reasons[tid].add("subword_overlap")
                    if tid.startswith(f"tests/{pkg}/"):
                        pkg_scores[tid] = max(pkg_scores.get(tid, 0.0), 0.60)
                        reasons[tid].add("package_overlap")

            if not matched_stem:
                expected_test_file = f"tests/{pkg}/test_{stem}.py"
                subword_scores[expected_test_file] = max(subword_scores.get(expected_test_file, 0.0), 0.45)
                reasons[expected_test_file].add("stem_subword_match")

        # (b) Direct 1-hop file-to-test co-failure weights
        files_set = set(files_changed)
        t_cochanges = self.file_cochanges.get(t_key, {})
        for f in files_changed:
            p1_map = self._file_1hop_probs(t_key, f, ref_epoch)
            for tid, p_cf in p1_map.items():
                prev = hop1_scores.get(tid, 0.0)
                hop1_scores[tid] = 1.0 - (1.0 - prev) * (1.0 - p_cf)
                reasons[tid].add("cofailure_1hop")

            # (c) 2-hop transitive co-failure: file A co-changes with file B -> tests linked to file B
            neighbors = t_cochanges.get(f, {})
            if neighbors:
                f_denom = max(1.0, sum(self._decay(ref_epoch - ts) for ts in self.file_touches.get(t_key, {}).get(f, []) if ts < ref_epoch))
                # Pick top-4 strongest co-changing neighbor files strictly before ref_epoch
                scored_neighbors: list[tuple[float, str]] = []
                for nb_file, edge_ts_list in neighbors.items():
                    if nb_file in files_set:
                        continue
                    edge_w = sum(self._decay(ref_epoch - ts) for ts in edge_ts_list if ts < ref_epoch) / f_denom
                    if edge_w >= 0.15:
                        scored_neighbors.append((min(0.95, edge_w), nb_file))
                scored_neighbors.sort(reverse=True)
                for edge_prob, nb_file in scored_neighbors[:4]:
                    nb_tests = self._file_1hop_probs(t_key, nb_file, ref_epoch)
                    for tid, p_nb in nb_tests.items():
                        p_2hop = edge_prob * p_nb * 0.85
                        if p_2hop > 0.04:
                            prev2 = hop2_scores.get(tid, 0.0)
                            hop2_scores[tid] = 1.0 - (1.0 - prev2) * (1.0 - p_2hop)
                            reasons[tid].add("cofailure_2hop")

        # Also boost cross-package tests sharing strong subword tokens (e.g. 'token', 'auth', 'retry')
        if all_file_tokens:
            for tid in list(hop1_scores.keys()) + list(hop2_scores.keys()):
                if tid in subword_scores:
                    continue
                t_toks = self._get_test_tokens(tid)
                ov = len(all_file_tokens & t_toks)
                if ov >= 1:
                    subword_scores[tid] = min(0.65, 0.25 * ov)
                    reasons[tid].add("subword_overlap")

        all_candidates = set(subword_scores) | set(pkg_scores) | set(hop1_scores) | set(hop2_scores)
        if not all_candidates:
            return []

        ranked: list[dict[str, Any]] = []
        for tid in all_candidates:
            s_sw = subword_scores.get(tid, 0.0)
            s_pkg = pkg_scores.get(tid, 0.0)
            s_h1 = hop1_scores.get(tid, 0.0)
            s_h2 = hop2_scores.get(tid, 0.0)
            likelihood = min(0.99, 0.42 * s_sw + 0.34 * s_pkg + 0.48 * s_h1 + 0.26 * s_h2)
            avg_dur = self._avg_duration(t_key, tid)
            efficiency = likelihood / (max(avg_dur, 1.0) ** 0.35)
            ranked.append(
                {
                    "test_id": tid,
                    "failure_likelihood": round(likelihood, 4),
                    "avg_test_duration_sec": round(avg_dur, 2),
                    "roi_score": round(efficiency, 4),
                    "sources": sorted(reasons.get(tid, {"stem_subword_match"})),
                }
            )

        ranked.sort(key=lambda x: (-x["roi_score"], -x["failure_likelihood"], x["test_id"]))
        return ranked[:top_k]

    def recommend(
        self,
        tenant_id: str,
        files_changed: list[str],
        reference_timestamp: Any | None = None,
        top_k: int = 8,
    ) -> list[str]:
        return [
            item["test_id"]
            for item in self.recommend_detailed(
                tenant_id=tenant_id,
                files_changed=files_changed,
                reference_timestamp=reference_timestamp,
                top_k=top_k,
            )
        ]
