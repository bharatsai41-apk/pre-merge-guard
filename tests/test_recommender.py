"""Tests for tenant-scoped time-decayed TIA Test Impact Recommender."""

from __future__ import annotations

from src.recommender import TestImpactRecommender


def test_path_matching_suggests_expected_test_file() -> None:
    rec = TestImpactRecommender()
    tests = rec.recommend(tenant_id="t1", files_changed=["src/payments/checkout.py"], top_k=5)
    assert any("test_checkout.py" in t for t in tests)


def test_infra_files_recommend_integration_tests() -> None:
    rec = TestImpactRecommender()
    tests = rec.recommend(tenant_id="t1", files_changed=["Dockerfile", "poetry.lock"], top_k=5)
    assert "tests/integration/test_env_config.py::test_settings_schema" in tests
    assert "tests/integration/test_deps_compat.py::test_imports_smoke" in tests


def test_time_decay_prefers_recent_co_failures() -> None:
    rec = TestImpactRecommender(half_life_days=7.0)
    # Old failure (90 days earlier)
    rec.record_build(
        tenant_id="t1",
        files_changed=["src/api/routes.py"],
        failing_test_ids=["tests/api/test_old.py::test_stale"],
        timestamp="2026-07-01T00:00:00+00:00",
        test_durations={"tests/api/test_old.py::test_stale": 2.0},
        outcome="DETERMINISTIC_FAIL",
    )
    # Recent failure (1 day earlier)
    rec.record_build(
        tenant_id="t1",
        files_changed=["src/api/routes.py"],
        failing_test_ids=["tests/api/test_new.py::test_fresh"],
        timestamp="2026-10-01T00:00:00+00:00",
        test_durations={"tests/api/test_new.py::test_fresh": 2.0},
        outcome="DETERMINISTIC_FAIL",
    )
    detailed = rec.recommend_detailed(
        tenant_id="t1",
        files_changed=["src/api/routes.py"],
        reference_timestamp="2026-10-02T00:00:00+00:00",
        top_k=5,
    )
    score_map = {d["test_id"]: d["failure_likelihood"] for d in detailed}
    assert score_map["tests/api/test_new.py::test_fresh"] > score_map["tests/api/test_old.py::test_stale"]


def test_ranking_by_failure_likelihood_over_duration() -> None:
    rec = TestImpactRecommender()
    for day in range(1, 5):
        rec.record_build(
            tenant_id="t1",
            files_changed=["src/core/service.py"],
            failing_test_ids=["tests/core/test_slow.py::test_s", "tests/core/test_fast.py::test_f"],
            timestamp=f"2026-10-0{day}T12:00:00+00:00",
            test_durations={
                "tests/core/test_slow.py::test_s": 25.0,
                "tests/core/test_fast.py::test_f": 0.8,
            },
            outcome="DETERMINISTIC_FAIL",
        )
    ordered = rec.recommend(
        tenant_id="t1",
        files_changed=["src/core/service.py"],
        reference_timestamp="2026-10-10T12:00:00+00:00",
        top_k=5,
    )
    assert ordered.index("tests/core/test_fast.py::test_f") < ordered.index("tests/core/test_slow.py::test_s")


def test_strict_tenant_isolation_in_cofailure_graph() -> None:
    rec = TestImpactRecommender()
    rec.record_build(
        tenant_id="tenant-a",
        files_changed=["src/shared/utils.py"],
        failing_test_ids=["tests/private/test_tenant_a_secret.py::test_billing"],
        timestamp="2026-10-01T12:00:00+00:00",
        outcome="DETERMINISTIC_FAIL",
    )
    recs_a = rec.recommend("tenant-a", ["src/shared/utils.py"], "2026-10-02T12:00:00+00:00", top_k=10)
    recs_b = rec.recommend("tenant-b", ["src/shared/utils.py"], "2026-10-02T12:00:00+00:00", top_k=10)
    assert "tests/private/test_tenant_a_secret.py::test_billing" in recs_a
    assert "tests/private/test_tenant_a_secret.py::test_billing" not in recs_b


def test_empty_files_returns_empty_recommendations() -> None:
    rec = TestImpactRecommender()
    assert rec.recommend("t1", [], top_k=5) == []


def test_top_k_limit_is_respected() -> None:
    rec = TestImpactRecommender()
    files = [f"src/pkg_{i}/mod_{i}.py" for i in range(10)]
    recs = rec.recommend("t1", files, top_k=3)
    assert len(recs) == 3


def test_subword_token_overlap_matches_camel_and_snake_case() -> None:
    rec = TestImpactRecommender()
    rec.record_build(
        tenant_id="t1",
        files_changed=["src/auth/token_manager.py"],
        failing_test_ids=["tests/auth/test_token_manager.py::test_refresh_expiry"],
        timestamp="2026-10-01T10:00:00+00:00",
        outcome="DETERMINISTIC_FAIL",
    )
    recs = rec.recommend("t1", ["src/auth/TokenManager.py"], "2026-10-02T10:00:00+00:00", top_k=5)
    assert any("token_manager" in t for t in recs)


def test_two_hop_transitive_cofailure_recommends_neighbor_test() -> None:
    rec = TestImpactRecommender()
    # File A frequently co-changes with File B (no direct failures on File A itself)
    for d in range(1, 5):
        rec.record_build(
            tenant_id="t1",
            files_changed=["src/core/file_a.py", "src/core/file_b.py"],
            failing_test_ids=[],
            timestamp=f"2026-10-0{d}T10:00:00+00:00",
            outcome="PASS",
        )
    # File B fails a specific test directly
    for d in range(5, 8):
        rec.record_build(
            tenant_id="t1",
            files_changed=["src/core/file_b.py"],
            failing_test_ids=["tests/core/test_b_contract.py::test_invariant"],
            timestamp=f"2026-10-0{d}T10:00:00+00:00",
            outcome="DETERMINISTIC_FAIL",
        )
    detailed = rec.recommend_detailed("t1", ["src/core/file_a.py"], "2026-10-09T10:00:00+00:00", top_k=8)
    by_id = {d["test_id"]: d for d in detailed}
    assert "tests/core/test_b_contract.py::test_invariant" in by_id
    assert "cofailure_2hop" in by_id["tests/core/test_b_contract.py::test_invariant"]["sources"]
