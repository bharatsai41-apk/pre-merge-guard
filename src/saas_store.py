"""Multi-tenant SaaS persistence layer: Upstash Redis support with SQLite fallback."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import AVG_FULL_SUITE_MINUTES, SAAS_DB_PATH, ensure_dirs
from src.localizer import line_bucket_25

logger = logging.getLogger(__name__)

DEMO_TENANT_ID = "demo-workspace"
DEMO_API_KEY = "sk_live_demo_abh26_cld_g17_0001"
VALID_TEST_RUNNERS = {"pytest", "jest", "dotnet", "go"}


def hash_api_key(raw_key: str) -> str:
    """Return SHA-256 hex digest of an API key (raw keys are never persisted)."""
    return hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()


def generate_api_key() -> str:
    """Generate a cryptographically random ``sk_live_...`` tenant API key."""
    return f"sk_live_{secrets.token_urlsafe(24)}"


def _load_or_create_token_key(db_path: Path) -> bytes:
    """Load a stable 32-byte key for encrypting user-supplied GitHub PATs at rest.

    Never reads ``GITHUB_TOKEN``. Uses ``PREMERGE_TOKEN_KEY`` if explicitly configured,
    otherwise persists a random key alongside the SQLite database (gitignored).
    """
    env_secret = os.getenv("PREMERGE_TOKEN_KEY", "").strip()
    if env_secret:
        return hashlib.sha256(env_secret.encode("utf-8")).digest()
    key_file = db_path.with_suffix(".token_key")
    if key_file.exists():
        raw = key_file.read_bytes()
        if len(raw) >= 32:
            return raw[:32]
    new_key = secrets.token_bytes(32)
    try:
        key_file.parent.mkdir(parents=True, exist_ok=True)
        key_file.write_bytes(new_key)
    except OSError as exc:
        logger.warning("Could not persist token encryption key (%s); using ephemeral key.", exc)
    return new_key


def _xor_keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hmac.new(key, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def encrypt_user_token(raw_token: str, key: bytes) -> str:
    """Encrypt a user-supplied GitHub PAT using Encrypt-then-MAC (HMAC-SHA256 CTR)."""
    plaintext = raw_token.encode("utf-8")
    nonce = secrets.token_bytes(16)
    enc_key = hmac.new(key, b"enc", hashlib.sha256).digest()
    mac_key = hmac.new(key, b"mac", hashlib.sha256).digest()
    ks = _xor_keystream(enc_key, nonce, len(plaintext))
    ciphertext = bytes(a ^ b for a, b in zip(plaintext, ks))
    tag = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
    return "enc:v1:" + base64.urlsafe_b64encode(nonce + tag + ciphertext).decode("ascii")


def decrypt_user_token(encoded: str | None, key: bytes) -> str | None:
    """Decrypt and authenticate a stored user PAT; returns ``None`` if absent or invalid."""
    if not encoded or not encoded.startswith("enc:v1:"):
        return None
    try:
        blob = base64.urlsafe_b64decode(encoded[len("enc:v1:") :].encode("ascii"))
        if len(blob) < 48:
            return None
        nonce, tag, ciphertext = blob[:16], blob[16:48], blob[48:]
        enc_key = hmac.new(key, b"enc", hashlib.sha256).digest()
        mac_key = hmac.new(key, b"mac", hashlib.sha256).digest()
        expected = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected):
            return None
        ks = _xor_keystream(enc_key, nonce, len(ciphertext))
        return bytes(a ^ b for a, b in zip(ciphertext, ks)).decode("utf-8")
    except Exception:
        return None


class _UpstashRestRedisClient:
    """Lightweight Upstash Redis REST adapter (supports https://...upstash.io + REST token)."""

    def __init__(self, rest_url: str, rest_token: str, timeout: float = 5.0) -> None:
        self.rest_url = rest_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {rest_token.strip()}"}
        self.timeout = timeout

    def _cmd(self, *args: Any) -> Any:
        import requests as _req

        resp = _req.post(
            self.rest_url,
            headers=self.headers,
            json=[str(a) for a in args],
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(str(data["error"]))
        return data.get("result") if isinstance(data, dict) else None

    def ping(self) -> bool:
        return self._cmd("PING") == "PONG"

    def get(self, key: str) -> str | None:
        val = self._cmd("GET", key)
        return str(val) if val is not None else None

    def set(self, key: str, value: str) -> None:
        self._cmd("SET", key, value)

    def lpush(self, key: str, value: str) -> None:
        self._cmd("LPUSH", key, value)

    def ltrim(self, key: str, start: int, stop: int) -> None:
        self._cmd("LTRIM", key, start, stop)

    def lrange(self, key: str, start: int, stop: int) -> list[str]:
        raw = self._cmd("LRANGE", key, start, stop)
        return [str(x) for x in raw] if isinstance(raw, list) else []

    def hset(self, name: str, key: str, value: str) -> None:
        self._cmd("HSET", name, key, value)

    def hdel(self, name: str, key: str) -> None:
        self._cmd("HDEL", name, key)

    def hgetall(self, name: str) -> dict[str, str]:
        raw = self._cmd("HGETALL", name)
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items()}
        if isinstance(raw, list):
            out: dict[str, str] = {}
            for i in range(0, len(raw) - 1, 2):
                out[str(raw[i])] = str(raw[i + 1])
            return out
        return {}


class SaaSStore:
    """Multi-tenant store supporting Upstash Redis (TCP or REST) and durable SQLite fallback."""

    def __init__(
        self,
        db_path: Path | str = SAAS_DB_PATH,
        redis_url: str | None = None,
        seed_demo: bool = True,
    ) -> None:
        ensure_dirs()
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.redis_url = (redis_url if redis_url is not None else os.getenv("UPSTASH_REDIS_URL", "")).strip()
        self.redis_rest_url = os.getenv("UPSTASH_REDIS_REST_URL", "").strip()
        self.redis_rest_token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()
        self.redis_client: Any = None
        self.backend_mode = "sqlite"
        self.storage_durable = False
        self._token_key: bytes = _load_or_create_token_key(self.db_path)
        # Fast in-memory heatmap index: (tenant_id, repo_slug) -> {(file_path, bucket): entry}
        self._heatmap_cache: dict[tuple[str, str], dict[tuple[str, int], dict[str, Any]]] = {}
        # Fast in-memory caches for <30 ms hot-path /predict
        self._verified_repos_cache: set[tuple[str, str]] = set()
        self._workspace_cache: dict[str, dict[str, Any]] = {}
        self._hydrated_pred_tenants: set[str] = set()

        # Prefer Upstash REST if configured, or if UPSTASH_REDIS_URL was pasted as https://
        if self.redis_rest_url and self.redis_rest_token:
            try:
                client = _UpstashRestRedisClient(self.redis_rest_url, self.redis_rest_token)
                client.ping()
                self.redis_client = client
                self.backend_mode = "upstash_redis_rest"
                self.storage_durable = True
                logger.info("SaaSStore connected to Upstash Redis REST backend.")
            except Exception as exc:
                logger.warning("Upstash Redis REST unavailable (%s); falling back to SQLite at %s", exc, self.db_path)
        elif self.redis_url.startswith(("https://", "http://")) and self.redis_rest_token:
            try:
                client = _UpstashRestRedisClient(self.redis_url, self.redis_rest_token)
                client.ping()
                self.redis_client = client
                self.backend_mode = "upstash_redis_rest"
                self.storage_durable = True
                logger.info("SaaSStore connected to Upstash Redis REST backend via UPSTASH_REDIS_URL.")
            except Exception as exc:
                logger.warning("Upstash Redis REST unavailable (%s); falling back to SQLite at %s", exc, self.db_path)
        elif self.redis_url:
            try:
                import redis  # type: ignore

                client = redis.from_url(self.redis_url, decode_responses=True, socket_connect_timeout=3)
                client.ping()
                self.redis_client = client
                self.backend_mode = "upstash_redis"
                self.storage_durable = True
                logger.info("SaaSStore connected to Upstash Redis TCP backend.")
            except Exception as exc:
                logger.warning("Upstash Redis unavailable (%s); falling back to SQLite at %s", exc, self.db_path)
                self.redis_client = None
                self.backend_mode = "sqlite"

        if not self.storage_durable:
            # Mark durable if using a mounted persistent volume (/data) or local non-ephemeral run
            on_ephemeral_host = bool(os.getenv("SPACE_ID") or os.getenv("SPACE_HOST") or os.getenv("RENDER"))
            on_persistent_vol = str(self.db_path).replace("\\", "/").startswith("/data/")
            self.storage_durable = on_persistent_vol or not on_ephemeral_host

        self._init_sqlite()
        self._hydrate_repos_from_redis()
        self._hydrate_predictions_from_redis()
        self._warm_heatmap_cache()
        if seed_demo:
            self.ensure_demo_workspace()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_sqlite(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    tenant_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    tau_low REAL NOT NULL DEFAULT 0.12,
                    tau_high REAL NOT NULL DEFAULT 0.55,
                    avg_suite_minutes REAL NOT NULL DEFAULT 18.0,
                    cost_per_compute_hour REAL NOT NULL DEFAULT 1.20,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    key_hash TEXT PRIMARY KEY,
                    key_prefix TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    label TEXT NOT NULL DEFAULT 'default',
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (tenant_id) REFERENCES workspaces(tenant_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    prediction_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    repo TEXT NOT NULL,
                    branch TEXT NOT NULL,
                    author TEXT NOT NULL,
                    commit_sha TEXT NOT NULL,
                    routing_tier TEXT NOT NULL,
                    outcome_probabilities_json TEXT NOT NULL,
                    top_risk_factors_json TEXT NOT NULL,
                    recommended_tests_json TEXT NOT NULL,
                    suspected_hotspots_json TEXT NOT NULL DEFAULT '[]',
                    estimated_minutes_saved REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    actual_outcome TEXT,
                    actual_duration_sec REAL,
                    created_at TEXT NOT NULL,
                    feedback_at TEXT,
                    FOREIGN KEY (tenant_id) REFERENCES workspaces(tenant_id)
                )
                """
            )
            # Safe schema migration for pre-existing saas.db files
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(prediction_logs)").fetchall()}
            if "suspected_hotspots_json" not in cols:
                conn.execute("ALTER TABLE prediction_logs ADD COLUMN suspected_hotspots_json TEXT NOT NULL DEFAULT '[]'")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS connected_repos (
                    repo_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    repo_slug TEXT NOT NULL,
                    test_runner TEXT NOT NULL DEFAULT 'pytest',
                    sync_status TEXT NOT NULL DEFAULT 'SYNCING',
                    builds_ingested INTEGER NOT NULL DEFAULT 0,
                    webhook_verified INTEGER NOT NULL DEFAULT 0,
                    github_token_enc TEXT,
                    has_github_token INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    synced_at TEXT,
                    UNIQUE (tenant_id, repo_slug),
                    FOREIGN KEY (tenant_id) REFERENCES workspaces(tenant_id)
                )
                """
            )
            # Safe schema migration for pre-existing saas.db files
            repo_cols = {r["name"] for r in conn.execute("PRAGMA table_info(connected_repos)").fetchall()}
            if "github_token_enc" not in repo_cols:
                conn.execute("ALTER TABLE connected_repos ADD COLUMN github_token_enc TEXT")
            if "has_github_token" not in repo_cols:
                conn.execute("ALTER TABLE connected_repos ADD COLUMN has_github_token INTEGER NOT NULL DEFAULT 0")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS line_heatmaps (
                    tenant_id TEXT NOT NULL,
                    repo_slug TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    line_bucket_25 INTEGER NOT NULL,
                    fail_count INTEGER NOT NULL DEFAULT 0,
                    pass_count INTEGER NOT NULL DEFAULT 0,
                    risk_weight REAL NOT NULL DEFAULT 0.0,
                    last_crash_category TEXT NOT NULL DEFAULT 'DETERMINISTIC_FAIL',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, repo_slug, file_path, line_bucket_25)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pred_tenant_ts ON prediction_logs(tenant_id, created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_repo_tenant ON connected_repos(tenant_id, created_at DESC)"
            )

    def _warm_heatmap_cache(self) -> None:
        self._heatmap_cache.clear()
        self._verified_repos_cache.clear()
        self._workspace_cache.clear()
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM line_heatmaps").fetchall()
            vrows = conn.execute("SELECT tenant_id, repo_slug FROM connected_repos WHERE webhook_verified = 1").fetchall()
        for vr in vrows:
            self._verified_repos_cache.add((str(vr["tenant_id"]), str(vr["repo_slug"])))
        for r in rows:
            key = (str(r["tenant_id"]), str(r["repo_slug"]))
            self._heatmap_cache.setdefault(key, {})[(str(r["file_path"]), int(r["line_bucket_25"]))] = {
                "fail_count": int(r["fail_count"]),
                "pass_count": int(r["pass_count"]),
                "risk_weight": float(r["risk_weight"]),
                "last_crash_category": str(r["last_crash_category"]),
            }

    def _cache_api_key(self, key_hash: str, tenant_id: str) -> None:
        if self.redis_client is not None:
            try:
                self.redis_client.set(f"apikey:{key_hash}", tenant_id)
            except Exception:
                pass

    def _sync_repo_to_redis(self, raw_row: sqlite3.Row | dict[str, Any]) -> None:
        if self.redis_client is None:
            return
        try:
            d = dict(raw_row)
            self.redis_client.hset("pmg:connected_repos", str(d["repo_id"]), json.dumps(d))
        except Exception as exc:
            logger.warning("Failed to sync repo to Redis: %s", exc)

    def _delete_repo_from_redis(self, repo_id: str) -> None:
        if self.redis_client is None:
            return
        try:
            self.redis_client.hdel("pmg:connected_repos", str(repo_id))
        except Exception as exc:
            logger.warning("Failed to delete repo from Redis: %s", exc)

    def _hydrate_repos_from_redis(self) -> None:
        """Restore persisted connected repositories from Upstash Redis across refreshes/restarts."""
        if self.redis_client is None:
            return
        try:
            all_rows = self.redis_client.hgetall("pmg:connected_repos") or {}
            with self._conn() as conn:
                if not all_rows:
                    return
                remote_ids = set(all_rows.keys())
                local_ids = {
                    str(r["repo_id"])
                    for r in conn.execute("SELECT repo_id FROM connected_repos").fetchall()
                }
                # Only remove stale demo-excluded rows deleted remotely (never touch seeded demo row)
                for stale_id in local_ids - remote_ids:
                    if stale_id != "repo_demo_payments":
                        conn.execute("DELETE FROM connected_repos WHERE repo_id = ?", (stale_id,))
                for raw_json in all_rows.values():
                    d = json.loads(raw_json)
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO workspaces
                            (tenant_id, name, tau_low, tau_high, avg_suite_minutes, cost_per_compute_hour, created_at)
                        VALUES (?, ?, 0.22, 0.32, ?, 1.20, ?)
                        """,
                        (d["tenant_id"], d["tenant_id"], AVG_FULL_SUITE_MINUTES, d.get("created_at") or datetime.now(timezone.utc).isoformat()),
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO connected_repos
                            (repo_id, tenant_id, repo_slug, test_runner, sync_status, builds_ingested, webhook_verified, github_token_enc, has_github_token, created_at, synced_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            d["repo_id"],
                            d["tenant_id"],
                            d["repo_slug"],
                            d.get("test_runner", "pytest"),
                            d.get("sync_status", "READY"),
                            int(d.get("builds_ingested", 0)),
                            int(bool(d.get("webhook_verified", 0))),
                            d.get("github_token_enc"),
                            int(bool(d.get("has_github_token", 0))),
                            d.get("created_at") or datetime.now(timezone.utc).isoformat(),
                            d.get("synced_at"),
                        ),
                    )
        except Exception as exc:
            logger.warning("Failed to hydrate connected repos from Redis: %s", exc)

    def _prediction_row_to_dict(self, r: sqlite3.Row) -> dict[str, Any]:
        hotspots_raw = r["suspected_hotspots_json"] if "suspected_hotspots_json" in r.keys() else "[]"
        return {
            "prediction_id": r["prediction_id"],
            "tenant_id": r["tenant_id"],
            "repo": r["repo"],
            "repo_slug": r["repo"],
            "branch": r["branch"],
            "author": r["author"],
            "commit_sha": r["commit_sha"],
            "routing_tier": r["routing_tier"],
            "outcome_probabilities": json.loads(r["outcome_probabilities_json"] or "{}"),
            "top_risk_factors": json.loads(r["top_risk_factors_json"] or "[]"),
            "recommended_tests": json.loads(r["recommended_tests_json"] or "[]"),
            "suspected_hotspots": json.loads(hotspots_raw or "[]"),
            "estimated_minutes_saved": float(r["estimated_minutes_saved"] or 0.0),
            "latency_ms": float(r["latency_ms"] or 0.0),
            "actual_outcome": r["actual_outcome"],
            "actual_duration_sec": r["actual_duration_sec"],
            "created_at": r["created_at"],
            "feedback_at": r["feedback_at"],
        }

    def _sync_prediction_to_redis(self, entry: dict[str, Any]) -> None:
        """Persist a single prediction permanently in a Redis hash (no 200-item truncation)."""
        if self.redis_client is None:
            return
        try:
            tenant_id = str(entry["tenant_id"])
            pred_id = str(entry["prediction_id"])
            self.redis_client.hset(f"pmg:predictions:{tenant_id}", pred_id, json.dumps(entry))
        except Exception as exc:
            logger.warning("Failed to sync prediction to Redis: %s", exc)

    def _sync_heatmap_to_redis(
        self,
        tenant_id: str,
        repo_slug: str,
        file_path: str,
        line_bucket: int,
        entry: dict[str, Any],
    ) -> None:
        """Persist a repo line-heatmap bucket permanently in Redis."""
        if self.redis_client is None:
            return
        try:
            field = f"{repo_slug}|{file_path}|{int(line_bucket)}"
            payload = {
                "tenant_id": tenant_id,
                "repo_slug": repo_slug,
                "file_path": file_path,
                "line_bucket_25": int(line_bucket),
                **entry,
            }
            self.redis_client.hset(f"pmg:line_heatmaps:{tenant_id}", field, json.dumps(payload))
        except Exception as exc:
            logger.warning("Failed to sync line heatmap to Redis: %s", exc)

    def _hydrate_predictions_from_redis(self, tenant_id: str = DEMO_TENANT_ID) -> None:
        """Restore permanent per-repo prediction logs & heatmaps from Upstash Redis across restarts."""
        if self.redis_client is None:
            return
        try:
            # 1) Unlimited permanent hash (new format)
            hash_rows = self.redis_client.hgetall(f"pmg:predictions:{tenant_id}") or {}
            # 2) Legacy capped list (backwards-compatible migration)
            legacy_items = self.redis_client.lrange(f"preds:{tenant_id}", 0, 199) or []

            entries: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            for raw in hash_rows.values():
                e = json.loads(raw)
                pid = str(e.get("prediction_id") or "")
                if pid and pid not in seen_ids:
                    seen_ids.add(pid)
                    entries.append(e)
            for raw in legacy_items:
                e = json.loads(raw)
                pid = str(e.get("prediction_id") or "")
                if pid and pid not in seen_ids:
                    seen_ids.add(pid)
                    entries.append(e)

            heatmap_rows = self.redis_client.hgetall(f"pmg:line_heatmaps:{tenant_id}") or {}

            if not entries and not heatmap_rows:
                self._hydrated_pred_tenants.add(str(tenant_id))
                return

            with self._conn() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO workspaces
                        (tenant_id, name, tau_low, tau_high, avg_suite_minutes, cost_per_compute_hour, created_at)
                    VALUES (?, ?, 0.21, 0.2569, ?, 1.20, ?)
                    """,
                    (tenant_id, tenant_id if tenant_id != DEMO_TENANT_ID else "Demo Engineering Workspace", AVG_FULL_SUITE_MINUTES, datetime.now(timezone.utc).isoformat()),
                )
                for e in entries:
                    pid = e["prediction_id"]
                    t_id = e.get("tenant_id", tenant_id)
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO prediction_logs (
                            prediction_id, tenant_id, repo, branch, author, commit_sha,
                            routing_tier, outcome_probabilities_json, top_risk_factors_json,
                            recommended_tests_json, suspected_hotspots_json,
                            estimated_minutes_saved, latency_ms, actual_outcome, actual_duration_sec,
                            created_at, feedback_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pid,
                            t_id,
                            e.get("repo", e.get("repo_slug", "unknown")),
                            e.get("branch", "main"),
                            e.get("author", "unknown"),
                            e.get("commit_sha", "head"),
                            e.get("routing_tier", "STANDARD"),
                            json.dumps(e.get("outcome_probabilities", {})),
                            json.dumps(e.get("top_risk_factors", [])),
                            json.dumps(e.get("recommended_tests", [])),
                            json.dumps(e.get("suspected_hotspots", [])),
                            float(e.get("estimated_minutes_saved", 0.0)),
                            float(e.get("latency_ms", 0.0)),
                            e.get("actual_outcome"),
                            e.get("actual_duration_sec"),
                            e.get("created_at") or datetime.now(timezone.utc).isoformat(),
                            e.get("feedback_at"),
                        ),
                    )
                    # Preserve feedback outcomes written remotely after the local row was inserted
                    if e.get("actual_outcome") is not None:
                        conn.execute(
                            """
                            UPDATE prediction_logs
                            SET actual_outcome = ?, actual_duration_sec = ?, feedback_at = ?
                            WHERE prediction_id = ? AND (actual_outcome IS NULL OR COALESCE(feedback_at, '') < ?)
                            """,
                            (
                                e.get("actual_outcome"),
                                e.get("actual_duration_sec"),
                                e.get("feedback_at"),
                                pid,
                                str(e.get("feedback_at") or ""),
                            ),
                        )

                for raw_hm in heatmap_rows.values():
                    h = json.loads(raw_hm)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO line_heatmaps
                            (tenant_id, repo_slug, file_path, line_bucket_25, fail_count, pass_count, risk_weight, last_crash_category, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(h.get("tenant_id", tenant_id)),
                            str(h["repo_slug"]),
                            str(h["file_path"]),
                            int(h["line_bucket_25"]),
                            int(h.get("fail_count", 0)),
                            int(h.get("pass_count", 0)),
                            float(h.get("risk_weight", 0.0)),
                            str(h.get("last_crash_category", "DETERMINISTIC_FAIL")),
                            str(h.get("updated_at") or datetime.now(timezone.utc).isoformat()),
                        ),
                    )
            if heatmap_rows:
                self._warm_heatmap_cache()
            self._hydrated_pred_tenants.add(str(tenant_id))
        except Exception as exc:
            logger.warning("Failed to hydrate prediction logs from Redis: %s", exc)

    def ensure_demo_workspace(self, tau_low: float = 0.22, tau_high: float = 0.32) -> None:
        """Idempotently seed ``demo-workspace``, demo API key, demo connected repo, and starter heatmaps."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO workspaces
                    (tenant_id, name, tau_low, tau_high, avg_suite_minutes, cost_per_compute_hour, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (DEMO_TENANT_ID, "Demo Engineering Workspace", tau_low, tau_high, AVG_FULL_SUITE_MINUTES, 1.20, now),
            )
            k_hash = hash_api_key(DEMO_API_KEY)
            conn.execute(
                """
                INSERT OR IGNORE INTO api_keys (key_hash, key_prefix, tenant_id, label, active, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (k_hash, DEMO_API_KEY[:12] + "...", DEMO_TENANT_ID, "demo-default-key", now),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO connected_repos
                    (repo_id, tenant_id, repo_slug, test_runner, sync_status, builds_ingested, webhook_verified, created_at, synced_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("repo_demo_payments", DEMO_TENANT_ID, "demo-org/payments-api", "pytest", "READY", 2000, 0, now, now),
            )
            # Seed realistic starter heatmaps for demo-org/payments-api
            starter_heats = [
                ("src/auth/tokens.py", 25, 6, 12, 1.45, "FLAKY_FAIL"),
                ("src/payments/checkout.py", 75, 5, 18, 1.15, "DETERMINISTIC_FAIL"),
                ("Dockerfile", 0, 4, 9, 1.35, "ENV_DRIFT_FAIL"),
            ]
            for fp, bkt, fc, pc, rw, cat in starter_heats:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO line_heatmaps
                        (tenant_id, repo_slug, file_path, line_bucket_25, fail_count, pass_count, risk_weight, last_crash_category, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (DEMO_TENANT_ID, "demo-org/payments-api", fp, bkt, fc, pc, rw, cat, now),
                )
        self._warm_heatmap_cache()
        self._cache_api_key(hash_api_key(DEMO_API_KEY), DEMO_TENANT_ID)

    # === Workspaces & API Keys ===

    def create_workspace(
        self,
        tenant_id: str,
        name: str,
        tau_low: float = 0.12,
        tau_high: float = 0.55,
        avg_suite_minutes: float = AVG_FULL_SUITE_MINUTES,
        cost_per_compute_hour: float = 1.20,
    ) -> dict[str, Any]:
        if tau_low >= tau_high:
            raise ValueError("tau_low must be strictly less than tau_high")
        now = datetime.now(timezone.utc).isoformat()
        raw_key = generate_api_key()
        k_hash = hash_api_key(raw_key)
        prefix = raw_key[:12] + "..."

        with self._conn() as conn:
            existing = conn.execute("SELECT tenant_id FROM workspaces WHERE tenant_id = ?", (tenant_id,)).fetchone()
            if existing:
                raise ValueError(f"Workspace '{tenant_id}' already exists")
            conn.execute(
                """
                INSERT INTO workspaces
                    (tenant_id, name, tau_low, tau_high, avg_suite_minutes, cost_per_compute_hour, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (tenant_id, name, float(tau_low), float(tau_high), float(avg_suite_minutes), float(cost_per_compute_hour), now),
            )
            conn.execute(
                """
                INSERT INTO api_keys (key_hash, key_prefix, tenant_id, label, active, created_at)
                VALUES (?, ?, ?, 'initial-key', 1, ?)
                """,
                (k_hash, prefix, tenant_id, now),
            )
        self._cache_api_key(k_hash, tenant_id)
        return {
            "tenant_id": tenant_id,
            "name": name,
            "tau_low": float(tau_low),
            "tau_high": float(tau_high),
            "avg_suite_minutes": float(avg_suite_minutes),
            "cost_per_compute_hour": float(cost_per_compute_hour),
            "api_key": raw_key,
            "api_key_prefix": prefix,
            "created_at": now,
        }

    def create_api_key(self, tenant_id: str, label: str = "rotated-key") -> dict[str, Any]:
        if self.get_workspace(tenant_id) is None:
            raise KeyError(f"Workspace '{tenant_id}' not found")
        raw_key = generate_api_key()
        k_hash = hash_api_key(raw_key)
        prefix = raw_key[:12] + "..."
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO api_keys (key_hash, key_prefix, tenant_id, label, active, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (k_hash, prefix, tenant_id, label, now),
            )
        self._cache_api_key(k_hash, tenant_id)
        return {
            "tenant_id": tenant_id,
            "label": label,
            "api_key": raw_key,
            "api_key_prefix": prefix,
            "created_at": now,
        }

    def list_api_keys(self, tenant_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT key_prefix, label, active, created_at FROM api_keys WHERE tenant_id = ? ORDER BY created_at DESC",
                (tenant_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def resolve_tenant_by_api_key(self, raw_key: str | None) -> str | None:
        if not raw_key or not raw_key.strip():
            return None
        k_hash = hash_api_key(raw_key)
        if self.redis_client is not None:
            try:
                cached = self.redis_client.get(f"apikey:{k_hash}")
                if cached:
                    return str(cached)
            except Exception:
                pass
        with self._conn() as conn:
            row = conn.execute(
                "SELECT tenant_id FROM api_keys WHERE key_hash = ? AND active = 1",
                (k_hash,),
            ).fetchone()
        if row is None:
            return None
        tenant_id = str(row["tenant_id"])
        self._cache_api_key(k_hash, tenant_id)
        return tenant_id

    def get_workspace(self, tenant_id: str) -> dict[str, Any] | None:
        cached = self._workspace_cache.get(tenant_id)
        if cached is not None:
            return dict(cached)
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM workspaces WHERE tenant_id = ?", (tenant_id,)).fetchone()
        if row is None:
            return None
        ws = dict(row)
        self._workspace_cache[tenant_id] = ws
        return dict(ws)

    def update_workspace_settings(
        self,
        tenant_id: str,
        tau_low: float | None = None,
        tau_high: float | None = None,
        avg_suite_minutes: float | None = None,
        cost_per_compute_hour: float | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        ws = self.get_workspace(tenant_id)
        if ws is None:
            raise KeyError(f"Workspace '{tenant_id}' not found")
        new_low = float(ws["tau_low"] if tau_low is None else tau_low)
        new_high = float(ws["tau_high"] if tau_high is None else tau_high)
        if not (0.0 <= new_low < new_high <= 1.0):
            raise ValueError("Thresholds must satisfy 0.0 <= tau_low < tau_high <= 1.0")
        new_suite = float(ws["avg_suite_minutes"] if avg_suite_minutes is None else avg_suite_minutes)
        new_cost = float(ws["cost_per_compute_hour"] if cost_per_compute_hour is None else cost_per_compute_hour)
        new_name = str(ws["name"] if name is None else name)
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE workspaces
                SET name = ?, tau_low = ?, tau_high = ?, avg_suite_minutes = ?, cost_per_compute_hour = ?
                WHERE tenant_id = ?
                """,
                (new_name, new_low, new_high, new_suite, new_cost, tenant_id),
            )
        self._workspace_cache.pop(tenant_id, None)
        return self.get_workspace(tenant_id)  # type: ignore[return-value]

    # === Connected Repositories ===

    def _repo_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d.pop("github_token_enc", None)
        d["webhook_verified"] = bool(d["webhook_verified"])
        d["has_github_token"] = bool(d.get("has_github_token"))
        return d

    def create_connected_repo(
        self,
        tenant_id: str,
        repo_slug: str,
        test_runner: str = "pytest",
        github_token: str | None = None,
    ) -> dict[str, Any]:
        if self.get_workspace(tenant_id) is None:
            raise KeyError(f"Workspace '{tenant_id}' not found")
        runner = test_runner.lower().strip()
        if runner not in VALID_TEST_RUNNERS:
            raise ValueError(f"Unsupported test_runner '{test_runner}'. Choose from {sorted(VALID_TEST_RUNNERS)}")
        slug = repo_slug.strip().strip("/")
        if "/" not in slug:
            raise ValueError("repo_slug must be formatted as 'owner/repo'")

        clean_token = (github_token or "").strip()
        token_enc = encrypt_user_token(clean_token, self._token_key) if clean_token else None
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT * FROM connected_repos WHERE tenant_id = ? AND lower(repo_slug) = lower(?)",
                (tenant_id, slug),
            ).fetchone()
            if existing is not None:
                # Re-trigger sync on existing repo record cleanly; update encrypted PAT only if provided
                if token_enc is not None:
                    conn.execute(
                        """
                        UPDATE connected_repos
                        SET repo_slug = ?, test_runner = ?, sync_status = 'SYNCING',
                            github_token_enc = ?, has_github_token = 1
                        WHERE repo_id = ?
                        """,
                        (slug, runner, token_enc, existing["repo_id"]),
                    )
                else:
                    conn.execute(
                        "UPDATE connected_repos SET repo_slug = ?, test_runner = ?, sync_status = 'SYNCING' WHERE repo_id = ?",
                        (slug, runner, existing["repo_id"]),
                    )
                updated = conn.execute("SELECT * FROM connected_repos WHERE repo_id = ?", (existing["repo_id"],)).fetchone()
                self._sync_repo_to_redis(updated)
                return self._repo_row_to_dict(updated)

            repo_id = f"repo_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO connected_repos
                    (repo_id, tenant_id, repo_slug, test_runner, sync_status, builds_ingested, webhook_verified, github_token_enc, has_github_token, created_at, synced_at)
                VALUES (?, ?, ?, ?, 'SYNCING', 0, 0, ?, ?, ?, NULL)
                """,
                (repo_id, tenant_id, slug, runner, token_enc, 1 if token_enc else 0, now),
            )
            created = conn.execute("SELECT * FROM connected_repos WHERE repo_id = ?", (repo_id,)).fetchone()
        self._sync_repo_to_redis(created)
        return self._repo_row_to_dict(created)

    def get_repo_github_token(self, tenant_id: str, repo_id: str) -> str | None:
        """Internal helper returning the decrypted user-supplied PAT for a connected repo."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT github_token_enc FROM connected_repos WHERE tenant_id = ? AND repo_id = ?",
                (tenant_id, repo_id),
            ).fetchone()
        if row is None or not row["github_token_enc"]:
            return None
        return decrypt_user_token(str(row["github_token_enc"]), self._token_key)

    def list_connected_repos(self, tenant_id: str) -> list[dict[str, Any]]:
        if self.redis_client is not None:
            self._hydrate_repos_from_redis()
        if self.get_workspace(tenant_id) is None:
            raise KeyError(f"Workspace '{tenant_id}' not found")
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM connected_repos WHERE tenant_id = ? ORDER BY created_at DESC",
                (tenant_id,),
            ).fetchall()
            counts = {
                str(r["repo"]): int(r["cnt"])
                for r in conn.execute(
                    "SELECT repo, COUNT(*) as cnt FROM prediction_logs WHERE tenant_id = ? GROUP BY repo",
                    (tenant_id,),
                ).fetchall()
            }
        result = []
        for r in rows:
            d = self._repo_row_to_dict(r)
            d["prediction_count"] = counts.get(str(d["repo_slug"]), 0)
            result.append(d)
        return result

    def get_connected_repo(self, tenant_id: str, repo_id: str) -> dict[str, Any] | None:
        if self.redis_client is not None:
            self._hydrate_repos_from_redis()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM connected_repos WHERE tenant_id = ? AND repo_id = ?",
                (tenant_id, repo_id),
            ).fetchone()
        return self._repo_row_to_dict(row) if row else None

    def find_connected_repo_by_slug(self, repo_slug: str) -> dict[str, Any] | None:
        """Look up a connected repository by ``owner/repo`` (case-insensitive) for webhook routing."""
        if self.redis_client is not None:
            self._hydrate_repos_from_redis()
        slug = repo_slug.strip().strip("/")
        if not slug:
            return None
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM connected_repos
                WHERE lower(repo_slug) = lower(?)
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (slug,),
            ).fetchone()
        return self._repo_row_to_dict(row) if row else None

    def delete_connected_repo(self, tenant_id: str, repo_id: str) -> dict[str, Any] | None:
        """Delete a connected repository (strictly scoped to ``tenant_id``) and clear its cached state."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM connected_repos WHERE tenant_id = ? AND repo_id = ?",
                (tenant_id, repo_id),
            ).fetchone()
            if row is None:
                return None
            removed = self._repo_row_to_dict(row)
            slug = str(removed["repo_slug"])
            conn.execute(
                "DELETE FROM connected_repos WHERE tenant_id = ? AND repo_id = ?",
                (tenant_id, repo_id),
            )
        self._verified_repos_cache.discard((str(tenant_id), slug))
        self._delete_repo_from_redis(repo_id)
        return removed

    def update_repo_sync_status(
        self,
        tenant_id: str,
        repo_id: str,
        builds_ingested: int,
        status: str = "READY",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT webhook_verified FROM connected_repos WHERE tenant_id = ? AND repo_id = ?",
                (tenant_id, repo_id),
            ).fetchone()
            if row is None:
                return
            final_status = "WEBHOOK_ACTIVE" if bool(row["webhook_verified"]) else status
            conn.execute(
                """
                UPDATE connected_repos
                SET sync_status = ?, builds_ingested = ?, synced_at = ?
                WHERE tenant_id = ? AND repo_id = ?
                """,
                (final_status, int(builds_ingested), now, tenant_id, repo_id),
            )
            updated = conn.execute("SELECT * FROM connected_repos WHERE repo_id = ?", (repo_id,)).fetchone()
        if updated is not None:
            self._sync_repo_to_redis(updated)

    def mark_repo_webhook_active(self, tenant_id: str, repo_slug: str) -> bool:
        """Flip ``webhook_verified = True`` and ``sync_status = 'WEBHOOK_ACTIVE'`` on live PR ping."""
        slug = repo_slug.strip().strip("/")
        if not slug:
            return False
        key = (str(tenant_id), slug)
        if key in self._verified_repos_cache:
            return True
        updated = None
        with self._conn() as conn:
            cur = conn.execute(
                """
                UPDATE connected_repos
                SET webhook_verified = 1, sync_status = 'WEBHOOK_ACTIVE'
                WHERE tenant_id = ? AND lower(repo_slug) = lower(?)
                """,
                (tenant_id, slug),
            )
            if cur.rowcount > 0:
                updated = conn.execute(
                    "SELECT * FROM connected_repos WHERE tenant_id = ? AND lower(repo_slug) = lower(?)",
                    (tenant_id, slug),
                ).fetchone()
                self._verified_repos_cache.add(key)
        if updated is not None:
            self._sync_repo_to_redis(updated)
            return True
        return False

    def ensure_repo_from_prediction(
        self,
        tenant_id: str,
        repo_slug: str,
        test_runner: str = "pytest",
    ) -> dict[str, Any] | None:
        """Auto-register a repository on live PR prediction ping so ephemeral DB resets self-heal."""
        slug = repo_slug.strip().strip("/")
        if not slug or "/" not in slug:
            return None
        runner = test_runner.lower().strip()
        if runner not in VALID_TEST_RUNNERS:
            runner = "pytest"
        now = datetime.now(timezone.utc).isoformat()
        row = None
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT * FROM connected_repos WHERE tenant_id = ? AND lower(repo_slug) = lower(?)",
                (tenant_id, slug),
            ).fetchone()
            if existing is not None:
                if not existing["webhook_verified"] or existing["sync_status"] != "WEBHOOK_ACTIVE":
                    conn.execute(
                        "UPDATE connected_repos SET webhook_verified = 1, sync_status = 'WEBHOOK_ACTIVE' WHERE repo_id = ?",
                        (existing["repo_id"],),
                    )
                    row = conn.execute("SELECT * FROM connected_repos WHERE repo_id = ?", (existing["repo_id"],)).fetchone()
                else:
                    return self._repo_row_to_dict(existing)
            else:
                repo_id = f"repo_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO connected_repos
                        (repo_id, tenant_id, repo_slug, test_runner, sync_status, builds_ingested, webhook_verified, github_token_enc, has_github_token, created_at, synced_at)
                    VALUES (?, ?, ?, ?, 'WEBHOOK_ACTIVE', 0, 1, NULL, 0, ?, ?)
                    """,
                    (repo_id, tenant_id, slug, runner, now, now),
                )
                row = conn.execute("SELECT * FROM connected_repos WHERE repo_id = ?", (repo_id,)).fetchone()
        if row is not None:
            self._verified_repos_cache.add((str(tenant_id), str(row["repo_slug"])))
            self._sync_repo_to_redis(row)
            return self._repo_row_to_dict(row)
        return None

    # === File & Line Failure Heatmaps ===

    def get_line_heatmap_for_repo(self, tenant_id: str, repo_slug: str) -> dict[tuple[str, int], dict[str, Any]]:
        """O(1) in-memory lookup of ``(file_path, line_bucket_25) -> stats`` for <30 ms predictions."""
        return self._heatmap_cache.get((str(tenant_id), str(repo_slug).strip().strip("/")), {})

    def reinforce_line_heatmap(
        self,
        tenant_id: str,
        repo_slug: str,
        file_path: str,
        line_number: int,
        outcome: str,
    ) -> dict[str, Any]:
        """Reinforce a ``(tenant_id, repo_slug, file_path, line_bucket_25)`` risk weight from real feedback."""
        t_id = str(tenant_id)
        slug = str(repo_slug).strip().strip("/")
        fpath = str(file_path).replace("\\", "/")
        bkt = line_bucket_25(line_number)
        is_fail = outcome != "PASS"
        now = datetime.now(timezone.utc).isoformat()

        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT fail_count, pass_count, risk_weight, last_crash_category
                FROM line_heatmaps
                WHERE tenant_id = ? AND repo_slug = ? AND file_path = ? AND line_bucket_25 = ?
                """,
                (t_id, slug, fpath, bkt),
            ).fetchone()
            if row is None:
                fc = 1 if is_fail else 0
                pc = 0 if is_fail else 1
                rw = 0.65 if is_fail else 0.0
                cat = outcome if is_fail else "LOW_RISK"
                conn.execute(
                    """
                    INSERT INTO line_heatmaps
                        (tenant_id, repo_slug, file_path, line_bucket_25, fail_count, pass_count, risk_weight, last_crash_category, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (t_id, slug, fpath, bkt, fc, pc, rw, cat, now),
                )
            else:
                fc = int(row["fail_count"]) + (1 if is_fail else 0)
                pc = int(row["pass_count"]) + (0 if is_fail else 1)
                # Bayesian smoothed failure ratio scaled into [0, 3]
                prev_rw = float(row["risk_weight"])
                rw = round(min(3.0, prev_rw + 0.45), 4) if is_fail else round(max(0.0, prev_rw * 0.85), 4)
                cat = outcome if is_fail else str(row["last_crash_category"])
                conn.execute(
                    """
                    UPDATE line_heatmaps
                    SET fail_count = ?, pass_count = ?, risk_weight = ?, last_crash_category = ?, updated_at = ?
                    WHERE tenant_id = ? AND repo_slug = ? AND file_path = ? AND line_bucket_25 = ?
                    """,
                    (fc, pc, rw, cat, now, t_id, slug, fpath, bkt),
                )

        entry = {
            "fail_count": fc,
            "pass_count": pc,
            "risk_weight": rw,
            "last_crash_category": cat,
        }
        self._heatmap_cache.setdefault((t_id, slug), {})[(fpath, bkt)] = entry
        self._sync_heatmap_to_redis(t_id, slug, fpath, bkt, {**entry, "updated_at": now})
        return {"file_path": fpath, "line_bucket_25": bkt, **entry}

    # === Prediction Logs & Feedback ===

    def log_prediction(self, entry: dict[str, Any]) -> None:
        now = entry.get("created_at") or datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO prediction_logs (
                    prediction_id, tenant_id, repo, branch, author, commit_sha,
                    routing_tier, outcome_probabilities_json, top_risk_factors_json,
                    recommended_tests_json, suspected_hotspots_json,
                    estimated_minutes_saved, latency_ms,
                    actual_outcome, actual_duration_sec, created_at, feedback_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, NULL)
                """,
                (
                    entry["prediction_id"],
                    entry["tenant_id"],
                    entry["repo"],
                    entry["branch"],
                    entry["author"],
                    entry["commit_sha"],
                    entry["routing_tier"],
                    json.dumps(entry["outcome_probabilities"]),
                    json.dumps(entry["top_risk_factors"]),
                    json.dumps(entry["recommended_tests"]),
                    json.dumps(entry.get("suspected_hotspots", [])),
                    float(entry["estimated_minutes_saved"]),
                    float(entry["latency_ms"]),
                    now,
                ),
            )
        persisted_entry = dict(entry)
        persisted_entry["created_at"] = now
        persisted_entry.setdefault("actual_outcome", None)
        persisted_entry.setdefault("actual_duration_sec", None)
        persisted_entry.setdefault("feedback_at", None)
        self._sync_prediction_to_redis(persisted_entry)

    def record_feedback(
        self,
        tenant_id: str,
        prediction_id: str,
        actual_outcome: str,
        actual_duration_sec: float | None = None,
        failed_file: str | None = None,
        failed_line: int | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT prediction_id, tenant_id, repo, branch, author, commit_sha FROM prediction_logs WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Prediction '{prediction_id}' not found")
            if str(row["tenant_id"]) != str(tenant_id):
                raise PermissionError("Cross-tenant feedback update denied")
            conn.execute(
                """
                UPDATE prediction_logs
                SET actual_outcome = ?, actual_duration_sec = ?, feedback_at = ?
                WHERE prediction_id = ? AND tenant_id = ?
                """,
                (actual_outcome, actual_duration_sec, now, prediction_id, tenant_id),
            )
            repo_slug = str(row["repo"])
            commit_sha = str(row["commit_sha"] or "")
            updated_row = conn.execute(
                "SELECT * FROM prediction_logs WHERE prediction_id = ? AND tenant_id = ?",
                (prediction_id, tenant_id),
            ).fetchone()

        if updated_row is not None:
            self._sync_prediction_to_redis(self._prediction_row_to_dict(updated_row))

        heatmap_update = None
        if failed_file and failed_line is not None:
            heatmap_update = self.reinforce_line_heatmap(
                tenant_id=tenant_id,
                repo_slug=repo_slug,
                file_path=failed_file,
                line_number=int(failed_line),
                outcome=actual_outcome,
            )

        return {
            "prediction_id": prediction_id,
            "tenant_id": tenant_id,
            "repo_slug": repo_slug,
            "commit_sha": commit_sha,
            "actual_outcome": actual_outcome,
            "actual_duration_sec": actual_duration_sec,
            "heatmap_updated": heatmap_update,
            "feedback_at": now,
        }

    def get_workspace_overview(
        self,
        tenant_id: str,
        limit: int = 30,
        repo_slug: str | None = None,
    ) -> dict[str, Any]:
        if self.redis_client is not None and str(tenant_id) not in self._hydrated_pred_tenants:
            self._hydrate_predictions_from_redis(tenant_id)
        ws = self.get_workspace(tenant_id)
        if ws is None:
            raise KeyError(f"Workspace '{tenant_id}' not found")

        filter_slug = repo_slug.strip().strip("/") if repo_slug else ""
        with self._conn() as conn:
            history_repos = [
                str(r["repo"])
                for r in conn.execute(
                    "SELECT DISTINCT repo FROM prediction_logs WHERE tenant_id = ? ORDER BY repo ASC",
                    (tenant_id,),
                ).fetchall()
            ]
            if filter_slug:
                rows = conn.execute(
                    "SELECT * FROM prediction_logs WHERE tenant_id = ? AND repo = ? ORDER BY created_at DESC LIMIT ?",
                    (tenant_id, filter_slug, limit),
                ).fetchall()
                agg = conn.execute(
                    """
                    SELECT
                        COUNT(*) as total_predictions,
                        COALESCE(SUM(estimated_minutes_saved), 0.0) as total_minutes_saved,
                        COALESCE(AVG(latency_ms), 0.0) as avg_latency_ms,
                        SUM(CASE WHEN routing_tier = 'FAST_TRACK' THEN 1 ELSE 0 END) as fast_track_count,
                        SUM(CASE WHEN routing_tier = 'STANDARD' THEN 1 ELSE 0 END) as standard_count,
                        SUM(CASE WHEN routing_tier = 'FAIL_FAST' THEN 1 ELSE 0 END) as fail_fast_count,
                        SUM(CASE WHEN actual_outcome IS NOT NULL THEN 1 ELSE 0 END) as feedback_count
                    FROM prediction_logs
                    WHERE tenant_id = ? AND repo = ?
                    """,
                    (tenant_id, filter_slug),
                ).fetchone()
            else:
                rows = conn.execute(
                    "SELECT * FROM prediction_logs WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                    (tenant_id, limit),
                ).fetchall()
                agg = conn.execute(
                    """
                    SELECT
                        COUNT(*) as total_predictions,
                        COALESCE(SUM(estimated_minutes_saved), 0.0) as total_minutes_saved,
                        COALESCE(AVG(latency_ms), 0.0) as avg_latency_ms,
                        SUM(CASE WHEN routing_tier = 'FAST_TRACK' THEN 1 ELSE 0 END) as fast_track_count,
                        SUM(CASE WHEN routing_tier = 'STANDARD' THEN 1 ELSE 0 END) as standard_count,
                        SUM(CASE WHEN routing_tier = 'FAIL_FAST' THEN 1 ELSE 0 END) as fail_fast_count,
                        SUM(CASE WHEN actual_outcome IS NOT NULL THEN 1 ELSE 0 END) as feedback_count
                    FROM prediction_logs
                    WHERE tenant_id = ?
                    """,
                    (tenant_id,),
                ).fetchone()

        total_min_saved = float(agg["total_minutes_saved"] or 0.0)
        hours_saved = total_min_saved / 60.0
        usd_saved = hours_saved * float(ws["cost_per_compute_hour"])

        recent = [self._prediction_row_to_dict(r) for r in rows]

        return {
            "workspace": ws,
            "backend_mode": self.backend_mode,
            "api_keys": self.list_api_keys(tenant_id),
            "connected_repos": self.list_connected_repos(tenant_id),
            "history_repos": history_repos,
            "filter_repo_slug": filter_slug or None,
            "kpis": {
                "total_predictions": int(agg["total_predictions"] or 0),
                "total_minutes_saved": round(total_min_saved, 2),
                "total_hours_saved": round(hours_saved, 2),
                "estimated_usd_saved": round(usd_saved, 2),
                "avg_latency_ms": round(float(agg["avg_latency_ms"] or 0.0), 2),
                "feedback_count": int(agg["feedback_count"] or 0),
                "tier_counts": {
                    "FAST_TRACK": int(agg["fast_track_count"] or 0),
                    "STANDARD": int(agg["standard_count"] or 0),
                    "FAIL_FAST": int(agg["fail_fast_count"] or 0),
                },
            },
            "recent_predictions": recent,
        }
