"""Authentication, SQLite WAL credential & scoped API-key store, and CLI manager.

Supports two authentication channels:
  1. Admin browser UI: HttpOnly session cookie (`shelf_session`) backed by PBKDF2-SHA256
     user accounts in SQLite (`data/app.db` or `SHELF_AUTH_DB`).
  2. Server-to-server API callers: Scoped, rotatable API keys sent via
     `Authorization: Bearer <key>` or `X-API-Key: <key>`.
     - `scope='analyze'` is restricted strictly to `POST /api/analyze` and `GET /api/health`.
     - `scope='admin'` permits all API endpoints.

Security hardening:
  - No hardcoded default credentials (`ramy`/`r` removed) and no plaintext password acceptance.
    Create the first admin account via CLI: `python auth.py create-user <username>`
    (or set `SHELF_BOOTSTRAP_USER` + `SHELF_BOOTSTRAP_PASSWORD` on initial empty-DB startup).
  - Rate limiting trusts `X-Forwarded-For` ONLY when the peer IP is in `TRUSTED_PROXIES`
    (default `127.0.0.1,::1`) and reads the rightmost untrusted hop.
  - Thread-local reusable WAL SQLite connections + 30s in-memory session/key caches eliminate
    per-thumbnail SQLite connection storms.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import logging
import os
import secrets
import sqlite3
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("shelf-auth")

DEFAULT_DB_PATH = Path("data/app.db")
LEGACY_AUTH_DB_PATH = Path("data/auth.db")

SESSION_COOKIE_NAME = "shelf_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600
REMEMBER_TTL_SECONDS = 30 * 24 * 3600

PBKDF2_PREFIX = "pbkdf2_sha256$"
PBKDF2_ITERATIONS = 210_000

LOGIN_WINDOW_SECONDS = 60
LOGIN_MAX_FAILURES = 12

SESSION_CACHE_TTL_SECONDS = 30.0
API_KEY_CACHE_TTL_SECONDS = 30.0
API_KEY_TOUCH_INTERVAL_SECONDS = 60.0
API_KEY_PREFIX = "sk_shelf_"
VALID_API_KEY_SCOPES = ("analyze", "admin")

# Endpoints permitted for a server-to-server key with scope='analyze'.
ANALYZE_SCOPE_ENDPOINTS = {
    ("POST", "/api/analyze"),
    ("GET", "/api/health"),
}

WEB_DIR = Path("web")

PUBLIC_PATHS = {
    "/login",
    "/login.html",
    "/style.css",
    "/favicon.ico",
    "/api/auth/login",
    "/api/auth/logout",
    "/api/auth/me",
}

ASSET_EXTENSIONS = {
    ".js",
    ".css",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".svg",
    ".ico",
    ".json",
    ".map",
    ".woff",
    ".woff2",
}


class AuthError(ValueError):
    """Invalid user input or credential operation."""


def default_db_path() -> Path:
    env_auth = os.environ.get("SHELF_AUTH_DB", "").strip()
    if env_auth:
        return Path(env_auth)
    env_app = os.environ.get("SHELF_APP_DB", "").strip()
    if env_app:
        return Path(env_app)
    if DEFAULT_DB_PATH.is_file():
        return DEFAULT_DB_PATH
    if LEGACY_AUTH_DB_PATH.is_file():
        return LEGACY_AUTH_DB_PATH
    return DEFAULT_DB_PATH


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    if not isinstance(password, str) or len(password) == 0:
        raise AuthError("Password cannot be empty.")
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"{PBKDF2_PREFIX}{PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Verify password against a PBKDF2-SHA256 hash. Plaintext values are rejected."""
    if not password or not stored or not stored.startswith(PBKDF2_PREFIX):
        return False
    parts = stored.split("$")
    if len(parts) != 4:
        return False
    _, iter_str, salt_hex, expected_hex = parts
    try:
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        if iterations < 1:
            return False
    except ValueError:
        return False
    actual_hex = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    ).hex()
    return hmac.compare_digest(actual_hex, expected_hex)


def sanitize_username(username: str) -> str:
    clean = (username or "").strip()
    if not clean:
        raise AuthError("Username cannot be empty.")
    if len(clean) > 80:
        raise AuthError("Username is too long (max 80 characters).")
    if any(ch.isspace() for ch in clean):
        raise AuthError("Username cannot contain whitespace.")
    return clean


def sanitize_key_name(name: str) -> str:
    clean = (name or "").strip()
    if not clean:
        raise AuthError("API key name cannot be empty.")
    if len(clean) > 80:
        raise AuthError("API key name is too long (max 80 characters).")
    return clean


def safe_next_url(next_url: str | None) -> str:
    if not next_url:
        return "/"
    candidate = next_url.strip()
    if not candidate.startswith("/") or candidate.startswith("//"):
        return "/"
    if "\\" in candidate or "\r" in candidate or "\n" in candidate:
        return "/"
    path_only = candidate.split("?", 1)[0]
    if path_only in {"/login", "/login.html"}:
        return "/"
    return candidate


class AuthStore:
    """SQLite WAL-backed user, session, and scoped API key store with connection reuse."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_db_path()
        self._lock = threading.Lock()
        self._conn_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._local = threading.local()
        self._connections: set[sqlite3.Connection] = set()
        self._session_cache: dict[str, tuple[float, dict]] = {}
        self._api_key_cache: dict[str, tuple[float, dict]] = {}
        self._api_key_last_touch: dict[int, float] = {}
        self._initialized = False

    def _get_conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        self._local.conn = conn
        with self._conn_lock:
            self._connections.add(conn)
        return conn

    def close(self) -> None:
        with self._conn_lock:
            conns = list(self._connections)
            self._connections.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")
        self.clear_caches()

    def clear_caches(self) -> None:
        with self._cache_lock:
            self._session_cache.clear()
            self._api_key_cache.clear()

    def ensure_initialized(self) -> None:
        if self._initialized and self.db_path.is_file():
            return
        with self._lock:
            if self._initialized and self.db_path.is_file():
                return
            conn = self._get_conn()
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    username_snapshot TEXT NOT NULL,
                    password_hash_snapshot TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS api_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    key_prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    scope TEXT NOT NULL DEFAULT 'analyze',
                    created_at TEXT NOT NULL,
                    last_used_at TEXT,
                    revoked_at TEXT
                );
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if count == 0:
                boot_user = os.environ.get("SHELF_BOOTSTRAP_USER", "").strip()
                boot_pass = os.environ.get("SHELF_BOOTSTRAP_PASSWORD", "")
                if boot_user and boot_pass:
                    clean = sanitize_username(boot_user)
                    now = _utc_now_iso()
                    conn.execute(
                        """
                        INSERT INTO users (username, password_hash, created_at, updated_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (clean, hash_password(boot_pass), now, now),
                    )
                    logger.info("Bootstrapped initial admin user '%s' from environment.", clean)
                else:
                    logger.warning(
                        "Auth DB %s has 0 users. Create an admin account with: "
                        "python auth.py --db %s create-user <username>",
                        self.db_path,
                        self.db_path,
                    )
            conn.commit()
            self._initialized = True

    def authenticate(self, username: str, password: str) -> dict | None:
        self.ensure_initialized()
        clean = (username or "").strip()
        if not clean or not password:
            return None
        conn = self._get_conn()
        row = conn.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (clean,),
        ).fetchone()
        if row is None:
            return None
        if not verify_password(password, str(row["password_hash"])):
            return None
        return {"id": int(row["id"]), "username": str(row["username"])}

    def create_session(self, user_id: int, remember: bool = False) -> tuple[str, int]:
        self.ensure_initialized()
        ttl = REMEMBER_TTL_SECONDS if remember else SESSION_TTL_SECONDS
        now = int(time.time())
        expires_at = now + ttl
        raw_token = secrets.token_urlsafe(32)
        token_hash = _sha256_hex(raw_token)
        with self._lock:
            conn = self._get_conn()
            user = conn.execute(
                "SELECT id, username, password_hash FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if user is None:
                raise AuthError("User does not exist.")
            conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            conn.execute(
                """
                INSERT INTO sessions (
                    token_hash, user_id, username_snapshot,
                    password_hash_snapshot, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    token_hash,
                    user["id"],
                    user["username"],
                    user["password_hash"],
                    now,
                    expires_at,
                ),
            )
            conn.commit()
        user_dict = {"id": int(user["id"]), "username": str(user["username"])}
        with self._cache_lock:
            self._session_cache[token_hash] = (
                time.monotonic() + SESSION_CACHE_TTL_SECONDS,
                user_dict,
            )
        return raw_token, ttl

    def get_session_user(self, raw_token: str | None) -> dict | None:
        if not raw_token:
            return None
        self.ensure_initialized()
        token_hash = _sha256_hex(raw_token)
        now_mono = time.monotonic()
        with self._cache_lock:
            cached = self._session_cache.get(token_hash)
            if cached is not None:
                exp_mono, user_dict = cached
                if exp_mono > now_mono:
                    return dict(user_dict)
                self._session_cache.pop(token_hash, None)

        now = int(time.time())
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT
                s.token_hash,
                s.username_snapshot,
                s.password_hash_snapshot,
                s.expires_at,
                u.id AS user_id,
                u.username,
                u.password_hash
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()
        if row is None:
            return None
        valid = (
            int(row["expires_at"]) > now
            and hmac.compare_digest(row["username"], row["username_snapshot"])
            and hmac.compare_digest(row["password_hash"], row["password_hash_snapshot"])
        )
        if not valid:
            with self._lock:
                conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
                conn.commit()
            return None
        user_dict = {"id": int(row["user_id"]), "username": str(row["username"])}
        with self._cache_lock:
            self._session_cache[token_hash] = (
                now_mono + min(SESSION_CACHE_TTL_SECONDS, max(1.0, float(int(row["expires_at"]) - now))),
                user_dict,
            )
        return dict(user_dict)

    def delete_session(self, raw_token: str | None) -> None:
        if not raw_token:
            return
        self.ensure_initialized()
        token_hash = _sha256_hex(raw_token)
        with self._cache_lock:
            self._session_cache.pop(token_hash, None)
        with self._lock:
            conn = self._get_conn()
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
            conn.commit()

    def list_users(self) -> list[dict]:
        self.ensure_initialized()
        rows = self._get_conn().execute(
            "SELECT id, username, password_hash, created_at, updated_at FROM users ORDER BY id"
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "username": str(r["username"]),
                "hashed": str(r["password_hash"]).startswith(PBKDF2_PREFIX),
                "created_at": str(r["created_at"]),
                "updated_at": str(r["updated_at"]),
            }
            for r in rows
        ]

    def create_user(self, username: str, password: str) -> dict:
        self.ensure_initialized()
        clean = sanitize_username(username)
        pw_hash = hash_password(password)
        now = _utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO users (username, password_hash, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (clean, pw_hash, now, now),
                )
            except sqlite3.IntegrityError as exc:
                raise AuthError(f"User '{clean}' already exists.") from exc
            conn.commit()
            user_id = int(cur.lastrowid)
        return {"id": user_id, "username": clean}

    def update_user(
        self,
        current_username: str,
        *,
        new_username: str | None = None,
        new_password: str | None = None,
    ) -> dict:
        self.ensure_initialized()
        target = sanitize_username(current_username)
        if new_username is None and new_password is None:
            raise AuthError("Provide a new username, a new password, or both.")
        next_username = sanitize_username(new_username) if new_username is not None else None
        next_hash = hash_password(new_password) if new_password is not None else None

        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT id, username, password_hash FROM users WHERE username = ?",
                (target,),
            ).fetchone()
            if row is None:
                raise AuthError(f"User '{target}' not found.")
            final_username = next_username or str(row["username"])
            final_hash = next_hash or str(row["password_hash"])
            try:
                conn.execute(
                    """
                    UPDATE users
                    SET username = ?, password_hash = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (final_username, final_hash, _utc_now_iso(), row["id"]),
                )
            except sqlite3.IntegrityError as exc:
                raise AuthError(f"Username '{final_username}' is already taken.") from exc
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (row["id"],))
            conn.commit()
            user_id = int(row["id"])
        with self._cache_lock:
            self._session_cache.clear()
        return {"id": user_id, "username": final_username}

    def delete_user(self, username: str) -> bool:
        self.ensure_initialized()
        clean = sanitize_username(username)
        with self._lock:
            conn = self._get_conn()
            cur = conn.execute("DELETE FROM users WHERE username = ?", (clean,))
            conn.commit()
            deleted = cur.rowcount > 0
        if deleted:
            with self._cache_lock:
                self._session_cache.clear()
        return deleted

    # ------------------------------------------------------------------ #
    # Scoped server-to-server API keys

    def create_api_key(self, name: str, scope: str = "analyze") -> dict:
        self.ensure_initialized()
        clean_name = sanitize_key_name(name)
        clean_scope = (scope or "analyze").strip().lower()
        if clean_scope not in VALID_API_KEY_SCOPES:
            raise AuthError(f"Invalid API key scope '{scope}'. Must be one of: {', '.join(VALID_API_KEY_SCOPES)}.")

        raw_key = API_KEY_PREFIX + secrets.token_urlsafe(32)
        key_prefix = raw_key[: len(API_KEY_PREFIX) + 8]
        key_hash = _sha256_hex(raw_key)
        now = _utc_now_iso()

        with self._lock:
            conn = self._get_conn()
            cur = conn.execute(
                """
                INSERT INTO api_keys (name, key_prefix, key_hash, scope, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_name, key_prefix, key_hash, clean_scope, now),
            )
            conn.commit()
            key_id = int(cur.lastrowid)

        return {
            "id": key_id,
            "name": clean_name,
            "key_prefix": key_prefix,
            "scope": clean_scope,
            "created_at": now,
            "api_key": raw_key,  # Returned once on creation; never stored in plaintext.
        }

    def authenticate_api_key(self, raw_key: str | None) -> dict | None:
        if not raw_key:
            return None
        clean = raw_key.strip()
        if not clean:
            return None
        self.ensure_initialized()
        key_hash = _sha256_hex(clean)
        now_mono = time.monotonic()

        with self._cache_lock:
            cached = self._api_key_cache.get(key_hash)
            if cached is not None:
                exp_mono, info = cached
                if exp_mono > now_mono:
                    self._touch_api_key_throttled(info["id"], now_mono)
                    return dict(info)
                self._api_key_cache.pop(key_hash, None)

        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT id, name, key_prefix, scope, created_at, last_used_at, revoked_at
            FROM api_keys
            WHERE key_hash = ?
            """,
            (key_hash,),
        ).fetchone()
        if row is None or row["revoked_at"] is not None:
            return None

        info = {
            "id": int(row["id"]),
            "name": str(row["name"]),
            "key_prefix": str(row["key_prefix"]),
            "scope": str(row["scope"]),
        }
        with self._cache_lock:
            self._api_key_cache[key_hash] = (now_mono + API_KEY_CACHE_TTL_SECONDS, info)
        self._touch_api_key_throttled(info["id"], now_mono)
        return dict(info)

    def _touch_api_key_throttled(self, key_id: int, now_mono: float) -> None:
        last = self._api_key_last_touch.get(key_id, 0.0)
        if now_mono - last < API_KEY_TOUCH_INTERVAL_SECONDS:
            return
        self._api_key_last_touch[key_id] = now_mono
        try:
            with self._lock:
                conn = self._get_conn()
                conn.execute(
                    "UPDATE api_keys SET last_used_at = ? WHERE id = ?",
                    (_utc_now_iso(), key_id),
                )
                conn.commit()
        except sqlite3.Error:
            pass

    def list_api_keys(self) -> list[dict]:
        self.ensure_initialized()
        rows = self._get_conn().execute(
            """
            SELECT id, name, key_prefix, scope, created_at, last_used_at, revoked_at
            FROM api_keys
            ORDER BY id
            """
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "name": str(r["name"]),
                "key_prefix": str(r["key_prefix"]),
                "scope": str(r["scope"]),
                "created_at": str(r["created_at"]),
                "last_used_at": r["last_used_at"],
                "revoked_at": r["revoked_at"],
                "active": r["revoked_at"] is None,
            }
            for r in rows
        ]

    def revoke_api_key(self, identifier: str | int) -> bool:
        """Revoke an API key by numeric ID, key_prefix, or exact name."""
        self.ensure_initialized()
        ident = str(identifier).strip()
        if not ident:
            raise AuthError("Specify an API key ID, prefix, or name.")
        now = _utc_now_iso()
        with self._lock:
            conn = self._get_conn()
            if ident.isdigit():
                cur = conn.execute(
                    "UPDATE api_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                    (now, int(ident)),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE api_keys
                    SET revoked_at = ?
                    WHERE (key_prefix = ? OR name = ?) AND revoked_at IS NULL
                    """,
                    (now, ident, ident),
                )
            conn.commit()
            revoked = cur.rowcount > 0
        if revoked:
            with self._cache_lock:
                self._api_key_cache.clear()
        return revoked


class _LoginRateLimiter:
    def __init__(self) -> None:
        self._failures: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def is_limited(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - LOGIN_WINDOW_SECONDS
        with self._lock:
            recent = [t for t in self._failures[key] if t > cutoff]
            if recent:
                self._failures[key] = recent
            else:
                self._failures.pop(key, None)
            return len(recent) >= LOGIN_MAX_FAILURES

    def record_failure(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._failures[key].append(now)

    def clear(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


_default_store: AuthStore | None = None


def get_default_store() -> AuthStore:
    global _default_store
    if _default_store is None:
        _default_store = AuthStore()
    return _default_store


def _store_for_request(request: Request) -> AuthStore:
    store = getattr(request.app.state, "auth_store", None)
    if store is None:
        store = get_default_store()
        request.app.state.auth_store = store
    return store


def _wants_html(request: Request) -> bool:
    path = request.url.path
    if path.startswith("/api/") or path.startswith("/gallery-media/") or path.startswith("/results/"):
        return False
    if Path(path).suffix.lower() in ASSET_EXTENSIONS:
        return False
    if request.method not in ("GET", "HEAD"):
        return False
    accept = request.headers.get("accept", "")
    return path in {"/", "/index.html", "/catalog.html", "/dashboard.html", "/eval.html", "/docs", "/redoc"} or "text/html" in accept


def _trusted_proxies() -> set[str]:
    raw = os.environ.get("TRUSTED_PROXIES", "127.0.0.1,::1")
    return {part.strip() for part in raw.split(",") if part.strip()}


def _is_https(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    peer = request.client.host if request.client else ""
    if peer in _trusted_proxies():
        forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        return forwarded == "https"
    return False


def _client_key(request: Request) -> str:
    """Determine client IP safely without trusting client-spoofed X-Forwarded-For headers."""
    peer = request.client.host if request.client else "unknown"
    trusted = _trusted_proxies()
    if peer not in trusted:
        return peer
    raw_xff = request.headers.get("x-forwarded-for", "")
    if not raw_xff:
        return peer
    hops = [part.strip() for part in raw_xff.split(",") if part.strip()]
    # Walk right-to-left: nginx appends the real peer IP on the right.
    for hop in reversed(hops):
        if hop not in trusted:
            return hop
    return hops[0] if hops else peer


def _extract_api_key(request: Request) -> str | None:
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    x_api_key = request.headers.get("x-api-key", "").strip()
    return x_api_key or None


def _api_key_allows(scope: str, method: str, path: str) -> bool:
    if scope == "admin":
        return True
    if scope == "analyze":
        return (method.upper(), path) in ANALYZE_SCOPE_ENDPOINTS
    return False


class AuthMiddleware(BaseHTTPMiddleware):
    """Require either a valid scoped API key or an admin session cookie."""

    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS":
            return await call_next(request)

        store = _store_for_request(request)
        store.ensure_initialized()

        path = request.url.path
        request.state.user = None
        request.state.api_client = None

        # 1) Machine-to-machine API key authentication (Authorization: Bearer or X-API-Key).
        raw_api_key = _extract_api_key(request)
        if raw_api_key is not None:
            key_info = store.authenticate_api_key(raw_api_key)
            if key_info is None:
                return JSONResponse({"detail": "Invalid or revoked API key"}, status_code=401)
            if not _api_key_allows(key_info["scope"], request.method, path):
                return JSONResponse(
                    {"detail": f"API key scope '{key_info['scope']}' does not permit {request.method} {path}"},
                    status_code=403,
                )
            request.state.api_client = key_info
            return await call_next(request)

        # 2) Admin browser session cookie authentication.
        raw_token = request.cookies.get(SESSION_COOKIE_NAME)
        user = store.get_session_user(raw_token)

        if path in {"/login", "/login.html"}:
            if user is not None:
                dest = safe_next_url(request.query_params.get("next"))
                return RedirectResponse(dest, status_code=302)
            response = await call_next(request)
            response.headers["Cache-Control"] = "no-store"
            return response

        if path in PUBLIC_PATHS:
            return await call_next(request)

        if user is None:
            if _wants_html(request):
                target = path
                if request.url.query:
                    target = f"{path}?{request.url.query}"
                safe_target = safe_next_url(target)
                if safe_target == "/":
                    return RedirectResponse("/login.html", status_code=302)
                return RedirectResponse(f"/login.html?next={quote(safe_target, safe='/?=&')}", status_code=302)
            return JSONResponse({"detail": "Authentication required"}, status_code=401)

        request.state.user = user
        response = await call_next(request)
        if path in {"/", "/index.html", "/catalog.html", "/dashboard.html", "/eval.html", "/api/auth/me"}:
            response.headers["Cache-Control"] = "no-store"
        return response


class LoginBody(BaseModel):
    username: str = Field(..., min_length=1, max_length=80)
    password: str = Field(..., min_length=1, max_length=256)
    remember: bool = False


class CreateApiKeyBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    scope: str = Field("analyze")


_rate_limiter = _LoginRateLimiter()
router = APIRouter(tags=["auth"])


@router.get("/login", include_in_schema=False)
@router.get("/login.html", include_in_schema=False)
def login_page():
    login_file = WEB_DIR / "login.html"
    if not login_file.is_file():
        raise HTTPException(404, "Login page not found")
    return FileResponse(login_file, headers={"Cache-Control": "no-store"})


@router.post("/api/auth/login")
def login(body: LoginBody, request: Request, response: Response):
    client_key = _client_key(request)
    if _rate_limiter.is_limited(client_key):
        raise HTTPException(429, "Too many failed login attempts. Wait a minute and try again.")

    store = _store_for_request(request)
    user = store.authenticate(body.username, body.password)
    if user is None:
        _rate_limiter.record_failure(client_key)
        raise HTTPException(401, "Invalid username or password.")

    _rate_limiter.clear(client_key)
    token, max_age = store.create_session(user["id"], remember=body.remember)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=_is_https(request),
        path="/",
    )
    return {"authenticated": True, "username": user["username"]}


@router.post("/api/auth/logout")
def logout(request: Request, response: Response):
    store = _store_for_request(request)
    store.delete_session(request.cookies.get(SESSION_COOKIE_NAME))
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"authenticated": False}


@router.get("/api/auth/me")
def me(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    store = _store_for_request(request)
    user = store.get_session_user(request.cookies.get(SESSION_COOKIE_NAME))
    if user is None:
        raise HTTPException(401, "Authentication required")
    return {"authenticated": True, "username": user["username"]}


@router.get("/api/auth/keys")
def list_api_keys_api(request: Request):
    store = _store_for_request(request)
    return {"keys": store.list_api_keys()}


@router.post("/api/auth/keys")
def create_api_key_api(body: CreateApiKeyBody, request: Request):
    store = _store_for_request(request)
    try:
        return store.create_api_key(body.name, scope=body.scope)
    except AuthError as exc:
        raise HTTPException(400, str(exc))


@router.delete("/api/auth/keys/{key_id}")
def revoke_api_key_api(key_id: str, request: Request):
    store = _store_for_request(request)
    try:
        revoked = store.revoke_api_key(key_id)
    except AuthError as exc:
        raise HTTPException(400, str(exc))
    if not revoked:
        raise HTTPException(404, "Active API key not found.")
    return {"revoked": True, "id": key_id}


def configure_auth(app, db_path: Path | str | None = None) -> AuthStore:
    """Attach auth router, middleware, and SQLite store to a FastAPI app."""
    store = AuthStore(db_path)
    store.ensure_initialized()
    app.state.auth_store = store
    app.include_router(router)
    app.add_middleware(AuthMiddleware)
    return store


# ---------------------------------------------------------------------- #
# Terminal CLI for managing users & scoped API keys


def _prompt_password(confirm: bool = True) -> str:
    pw1 = getpass.getpass("New password: ")
    if not pw1:
        raise AuthError("Password cannot be empty.")
    if confirm:
        pw2 = getpass.getpass("Confirm password: ")
        if pw1 != pw2:
            raise AuthError("Passwords do not match.")
    return pw1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage login credentials and scoped API keys for the Shelf Recognition app.",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Path to SQLite database (default: SHELF_AUTH_DB, SHELF_APP_DB, or data/app.db).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Initialize auth schema in SQLite.")
    sub.add_parser("list", help="List configured admin users.")

    p_pw = sub.add_parser("set-password", help="Update a user's password.")
    p_pw.add_argument("username", nargs="?", default=None, help="Username (defaults to sole user if only one).")
    p_pw.add_argument("--password", "-p", default=None, help="New password (prompts securely if omitted).")

    p_up = sub.add_parser("update-user", help="Update username and/or password.")
    p_up.add_argument("username", help="Current username.")
    p_up.add_argument("--username", "-u", dest="new_username", default=None, help="New username.")
    p_up.add_argument("--password", "-p", dest="new_password", default=None, help="New password.")

    p_add = sub.add_parser("create-user", help="Create a new admin user.")
    p_add.add_argument("username", help="Username.")
    p_add.add_argument("--password", "-p", default=None, help="Password (prompts securely if omitted).")

    p_del = sub.add_parser("delete-user", help="Delete a user.")
    p_del.add_argument("username", help="Username to delete.")

    p_key_new = sub.add_parser("create-key", help="Create a scoped server-to-server API key.")
    p_key_new.add_argument("name", help="Client label (e.g. 'partner-backend').")
    p_key_new.add_argument(
        "--scope",
        choices=VALID_API_KEY_SCOPES,
        default="analyze",
        help="Key scope: 'analyze' (POST /api/analyze + GET /api/health only) or 'admin'.",
    )

    sub.add_parser("list-keys", help="List API keys (prefixes and status only).")

    p_key_rev = sub.add_parser("revoke-key", help="Revoke an API key by ID, prefix, or name.")
    p_key_rev.add_argument("identifier", help="Key ID, key prefix, or exact name.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    store = AuthStore(args.db)

    try:
        if args.command == "init":
            store.ensure_initialized()
            print(f"Initialized {store.db_path} ({len(store.list_users())} user(s)).")
            return 0

        if args.command == "list":
            users = store.list_users()
            for u in users:
                kind = "pbkdf2" if u["hashed"] else "invalid"
                print(f"{u['id']}\t{u['username']}\t[{kind}]\tupdated={u['updated_at']}")
            return 0

        if args.command == "set-password":
            target = args.username
            if target is None:
                users = store.list_users()
                if len(users) == 1:
                    target = users[0]["username"]
                else:
                    raise AuthError("Specify a username (multiple users exist).")
            pw = args.password if args.password is not None else _prompt_password()
            updated = store.update_user(target, new_password=pw)
            print(f"Updated password for '{updated['username']}' and cleared active sessions.")
            return 0

        if args.command == "update-user":
            new_pw = args.new_password
            if args.new_username is None and new_pw is None:
                new_pw = _prompt_password()
            updated = store.update_user(
                args.username,
                new_username=args.new_username,
                new_password=new_pw,
            )
            print(f"Updated user -> '{updated['username']}' and cleared active sessions.")
            return 0

        if args.command == "create-user":
            pw = args.password if args.password is not None else _prompt_password()
            created = store.create_user(args.username, pw)
            print(f"Created user '{created['username']}'.")
            return 0

        if args.command == "delete-user":
            deleted = store.delete_user(args.username)
            if not deleted:
                raise AuthError(f"User '{args.username}' not found.")
            print(f"Deleted user '{args.username}'.")
            return 0

        if args.command == "create-key":
            created = store.create_api_key(args.name, scope=args.scope)
            print(
                f"Created API key id={created['id']} name={created['name']} "
                f"scope={created['scope']} prefix={created['key_prefix']}"
            )
            print(f"API_KEY={created['api_key']}")
            print("Save this key now — it cannot be retrieved again.")
            return 0

        if args.command == "list-keys":
            for k in store.list_api_keys():
                state = "active" if k["active"] else f"revoked({k['revoked_at']})"
                print(
                    f"{k['id']}\t{k['name']}\t{k['key_prefix']}\tscope={k['scope']}\t"
                    f"{state}\tlast_used={k['last_used_at'] or '-'}"
                )
            return 0

        if args.command == "revoke-key":
            revoked = store.revoke_api_key(args.identifier)
            if not revoked:
                raise AuthError(f"Active API key '{args.identifier}' not found.")
            print(f"Revoked API key '{args.identifier}'.")
            return 0

    except AuthError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
