"""Single-owner authentication, SQLite credential store, and CLI manager.

Protects every page and API endpoint behind an HttpOnly session cookie.
Default credentials are created automatically on first run when the users
table is empty:
    username: ramy
    password: r

Credentials live in SQLite (default: data/auth.db) and can be updated either:
  1. Via terminal:  python auth.py set-password ramy
                    python auth.py update-user ramy --username newname --password newpass
  2. Directly in SQLite:
                    UPDATE users SET password_hash = 'newpass' WHERE username = 'ramy';
     (Any non-hashed value in password_hash is accepted once and upgraded
     in-place to PBKDF2-SHA256 on next login.)
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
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

DEFAULT_DB_PATH = Path("data/auth.db")
DEFAULT_USERNAME = "ramy"
DEFAULT_PASSWORD = "r"

SESSION_COOKIE_NAME = "shelf_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600
REMEMBER_TTL_SECONDS = 30 * 24 * 3600

PBKDF2_PREFIX = "pbkdf2_sha256$"
PBKDF2_ITERATIONS = 210_000

LOGIN_WINDOW_SECONDS = 60
LOGIN_MAX_FAILURES = 12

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
    env_path = os.environ.get("SHELF_AUTH_DB", "").strip()
    return Path(env_path) if env_path else DEFAULT_DB_PATH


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


def verify_password(password: str, stored: str) -> tuple[bool, bool]:
    """Verify password against stored value.

    Returns (matched, needs_rehash). Plaintext values written directly into
    SQLite `password_hash` are accepted and flagged for automatic upgrade.
    """
    if not password or not stored:
        return False, False
    if stored.startswith(PBKDF2_PREFIX):
        parts = stored.split("$")
        if len(parts) != 4:
            return False, False
        _, iter_str, salt_hex, expected_hex = parts
        try:
            iterations = int(iter_str)
            salt = bytes.fromhex(salt_hex)
            if iterations < 1:
                return False, False
        except ValueError:
            return False, False
        actual_hex = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            iterations,
        ).hex()
        return hmac.compare_digest(actual_hex, expected_hex), False
    matched = hmac.compare_digest(password, stored)
    return matched, matched


def sanitize_username(username: str) -> str:
    clean = (username or "").strip()
    if not clean:
        raise AuthError("Username cannot be empty.")
    if len(clean) > 80:
        raise AuthError("Username is too long (max 80 characters).")
    if any(ch.isspace() for ch in clean):
        raise AuthError("Username cannot contain whitespace.")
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
    """SQLite-backed user and session store."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_db_path()
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def ensure_initialized(self) -> None:
        if self._initialized and self.db_path.is_file():
            return
        with self._lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT NOT NULL UNIQUE,
                        password_hash TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        token_hash TEXT PRIMARY KEY,
                        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        username_snapshot TEXT NOT NULL,
                        password_hash_snapshot TEXT NOT NULL,
                        created_at INTEGER NOT NULL,
                        expires_at INTEGER NOT NULL
                    )
                    """
                )
                count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
                if count == 0:
                    now = _utc_now_iso()
                    conn.execute(
                        """
                        INSERT INTO users (username, password_hash, created_at, updated_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (DEFAULT_USERNAME, hash_password(DEFAULT_PASSWORD), now, now),
                    )
                conn.commit()
            self._initialized = True

    def authenticate(self, username: str, password: str) -> dict | None:
        self.ensure_initialized()
        clean = (username or "").strip()
        if not clean or not password:
            return None
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT id, username, password_hash FROM users WHERE username = ?",
                    (clean,),
                ).fetchone()
                if row is None:
                    return None
                matched, needs_rehash = verify_password(password, row["password_hash"])
                if not matched:
                    return None
                if needs_rehash:
                    new_hash = hash_password(password)
                    conn.execute(
                        "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                        (new_hash, _utc_now_iso(), row["id"]),
                    )
                    conn.commit()
                return {"id": int(row["id"]), "username": str(row["username"])}

    def create_session(self, user_id: int, remember: bool = False) -> tuple[str, int]:
        self.ensure_initialized()
        ttl = REMEMBER_TTL_SECONDS if remember else SESSION_TTL_SECONDS
        now = int(time.time())
        expires_at = now + ttl
        raw_token = secrets.token_urlsafe(32)
        token_hash = _sha256_hex(raw_token)
        with self._lock:
            with self._connect() as conn:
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
        return raw_token, ttl

    def get_session_user(self, raw_token: str | None) -> dict | None:
        if not raw_token:
            return None
        self.ensure_initialized()
        token_hash = _sha256_hex(raw_token)
        now = int(time.time())
        with self._connect() as conn:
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
            return {"id": int(row["user_id"]), "username": str(row["username"])}

    def delete_session(self, raw_token: str | None) -> None:
        if not raw_token:
            return
        self.ensure_initialized()
        token_hash = _sha256_hex(raw_token)
        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
                conn.commit()

    def list_users(self) -> list[dict]:
        self.ensure_initialized()
        with self._connect() as conn:
            rows = conn.execute(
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
            with self._connect() as conn:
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
            with self._connect() as conn:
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
                return {"id": int(row["id"]), "username": final_username}

    def delete_user(self, username: str) -> bool:
        self.ensure_initialized()
        clean = sanitize_username(username)
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM users WHERE username = ?", (clean,))
                conn.commit()
                return cur.rowcount > 0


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
    return path in {"/", "/index.html", "/catalog.html", "/dashboard.html", "/docs", "/redoc"} or "text/html" in accept


def _is_https(request: Request) -> bool:
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return request.url.scheme == "https" or forwarded == "https"


def _client_key(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded_for:
        return forwarded_for
    return request.client.host if request.client else "unknown"


class AuthMiddleware(BaseHTTPMiddleware):
    """Require a valid session cookie on every page and API endpoint."""

    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS":
            return await call_next(request)

        store = _store_for_request(request)
        store.ensure_initialized()

        path = request.url.path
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
        if path in {"/", "/index.html", "/catalog.html", "/dashboard.html", "/api/auth/me"}:
            response.headers["Cache-Control"] = "no-store"
        return response


class LoginBody(BaseModel):
    username: str = Field(..., min_length=1, max_length=80)
    password: str = Field(..., min_length=1, max_length=256)
    remember: bool = False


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


def configure_auth(app, db_path: Path | str | None = None) -> AuthStore:
    """Attach auth router, middleware, and SQLite store to a FastAPI app."""
    store = AuthStore(db_path)
    store.ensure_initialized()
    app.state.auth_store = store
    app.include_router(router)
    app.add_middleware(AuthMiddleware)
    return store


# ---------------------------------------------------------------------- #
# Terminal CLI for managing users & passwords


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
        description="Manage login credentials for the Shelf Recognition app.",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Path to SQLite auth database (default: SHELF_AUTH_DB or data/auth.db).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Initialize auth DB and seed default user if empty.")
    sub.add_parser("list", help="List configured users.")

    p_pw = sub.add_parser("set-password", help="Update a user's password.")
    p_pw.add_argument("username", nargs="?", default=None, help="Username (defaults to sole user if only one).")
    p_pw.add_argument("--password", "-p", default=None, help="New password (prompts securely if omitted).")

    p_up = sub.add_parser("update-user", help="Update username and/or password.")
    p_up.add_argument("username", help="Current username.")
    p_up.add_argument("--username", "-u", dest="new_username", default=None, help="New username.")
    p_up.add_argument("--password", "-p", dest="new_password", default=None, help="New password.")

    p_add = sub.add_parser("create-user", help="Create a new user.")
    p_add.add_argument("username", help="Username.")
    p_add.add_argument("--password", "-p", default=None, help="Password (prompts securely if omitted).")

    p_del = sub.add_parser("delete-user", help="Delete a user.")
    p_del.add_argument("username", help="Username to delete.")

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
                kind = "pbkdf2" if u["hashed"] else "plaintext"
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

    except AuthError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
