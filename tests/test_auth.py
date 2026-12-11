import os
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

import app as main_app_module
import auth
import dashboard as dashboard_module


class AuthStoreAndCliTests(unittest.TestCase):
    def test_empty_db_does_not_seed_default_credentials_and_rejects_plaintext(self) -> None:
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "auth.db"
            store = auth.AuthStore(db_path)
            try:
                store.ensure_initialized()
                # No hardcoded ramy/r auto-seeding!
                self.assertEqual(store.list_users(), [])
                self.assertIsNone(store.authenticate("ramy", "r"))

                # Explicitly create an admin user via CLI.
                rc = auth.main(["--db", str(db_path), "create-user", "admin", "--password", "StrongPass!2026"])
                self.assertEqual(rc, 0)
                users = store.list_users()
                self.assertEqual(len(users), 1)
                self.assertEqual(users[0]["username"], "admin")
                self.assertTrue(users[0]["hashed"])

                user = store.authenticate("admin", "StrongPass!2026")
                self.assertIsNotNone(user)
                self.assertIsNone(store.authenticate("admin", "wrong"))

                token, _ = store.create_session(user["id"])
                self.assertIsNotNone(store.get_session_user(token))

                # Update password and username via CLI.
                rc = auth.main(
                    [
                        "--db",
                        str(db_path),
                        "update-user",
                        "admin",
                        "--username",
                        "ops_admin",
                        "--password",
                        "RotatedSecret#99",
                    ]
                )
                self.assertEqual(rc, 0)

                # Clear local store cache (simulating CLI running in another process).
                store.clear_caches()
                self.assertIsNone(store.get_session_user(token))
                self.assertIsNone(store.authenticate("admin", "StrongPass!2026"))
                self.assertIsNotNone(store.authenticate("ops_admin", "RotatedSecret#99"))

                # Plaintext password written directly into SQLite MUST be rejected.
                with closing(sqlite3.connect(db_path)) as conn:
                    conn.execute(
                        "UPDATE users SET password_hash = ? WHERE username = ?",
                        ("plaintext_pw", "ops_admin"),
                    )
                    conn.commit()
                store.clear_caches()
                self.assertIsNone(store.authenticate("ops_admin", "plaintext_pw"))
            finally:
                store.close()

    def test_env_bootstrap_creates_initial_user_only_when_empty(self) -> None:
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "auth.db"
            with patch.dict(
                os.environ,
                {"SHELF_BOOTSTRAP_USER": "rootadmin", "SHELF_BOOTSTRAP_PASSWORD": "InitPass!1"},
                clear=False,
            ):
                store = auth.AuthStore(db_path)
                try:
                    store.ensure_initialized()
                    self.assertIsNotNone(store.authenticate("rootadmin", "InitPass!1"))
                finally:
                    store.close()

    def test_scoped_api_key_lifecycle_and_cli(self) -> None:
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "auth.db"
            store = auth.AuthStore(db_path)
            try:
                created = store.create_api_key("partner-backend", scope="analyze")
                raw_key = created["api_key"]
                self.assertTrue(raw_key.startswith(auth.API_KEY_PREFIX))

                authed = store.authenticate_api_key(raw_key)
                self.assertIsNotNone(authed)
                self.assertEqual(authed["name"], "partner-backend")
                self.assertEqual(authed["scope"], "analyze")
                self.assertIsNone(store.authenticate_api_key("sk_shelf_invalid"))

                # Revoking immediately rejects the key.
                self.assertTrue(store.revoke_api_key(created["id"]))
                self.assertIsNone(store.authenticate_api_key(raw_key))

                # Invalid scope raises AuthError.
                with self.assertRaises(auth.AuthError):
                    store.create_api_key("bad-scope", scope="superuser")
            finally:
                store.close()


class AuthMiddlewareTests(unittest.TestCase):
    def _configure_temp_auth(self, fastapi_app, tmp_dir: str) -> auth.AuthStore:
        db_path = Path(tmp_dir) / "auth.db"
        old = getattr(fastapi_app.state, "auth_store", None)
        if old is not None:
            old.close()
        store = auth.AuthStore(db_path)
        store.ensure_initialized()
        store.create_user("admin", "SecretPass!1")
        fastapi_app.state.auth_store = store
        auth._rate_limiter = auth._LoginRateLimiter()
        return store

    def test_dashboard_app_blocks_unauthenticated_and_allows_after_login(self) -> None:
        with TemporaryDirectory() as tmp:
            store = self._configure_temp_auth(dashboard_module.app, tmp)
            try:
                client = TestClient(dashboard_module.app)

                # Public pages/styles accessible without login.
                self.assertEqual(client.get("/login.html").status_code, 200)
                self.assertEqual(client.get("/login").status_code, 200)
                self.assertEqual(client.get("/style.css").status_code, 200)

                # All HTML pages redirect to /login.html when unauthenticated.
                for page in ("/", "/index.html", "/catalog.html", "/dashboard.html", "/docs", "/redoc"):
                    resp = client.get(page, follow_redirects=False)
                    self.assertEqual(resp.status_code, 302, page)
                    self.assertTrue(resp.headers["location"].startswith("/login.html"), page)

                # Protected APIs, scripts, and OpenAPI schema return 401.
                for path in (
                    "/api/auth/me",
                    "/api/dashboard/overview",
                    "/api/catalog/skus",
                    "/api/reports",
                    "/app.js",
                    "/catalog.js",
                    "/dashboard.js",
                    "/openapi.json",
                ):
                    resp = client.get(path, follow_redirects=False)
                    self.assertEqual(resp.status_code, 401, path)

                # Bad credentials rejected.
                bad = client.post("/api/auth/login", json={"username": "admin", "password": "wrong"})
                self.assertEqual(bad.status_code, 401)

                # Valid credentials succeed and set HttpOnly cookie.
                ok = client.post("/api/auth/login", json={"username": "admin", "password": "SecretPass!1"})
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(ok.json(), {"authenticated": True, "username": "admin"})
                self.assertIn(auth.SESSION_COOKIE_NAME, ok.cookies)

                # Authenticated requests succeed across all pages and APIs.
                me = client.get("/api/auth/me")
                self.assertEqual(me.status_code, 200)
                self.assertEqual(me.json()["username"], "admin")
                self.assertEqual(me.headers.get("cache-control"), "no-store")

                for page in ("/index.html", "/catalog.html", "/dashboard.html", "/app.js", "/api/reports"):
                    resp = client.get(page, follow_redirects=False)
                    self.assertEqual(resp.status_code, 200, page)

                # Visiting /login.html while signed in redirects away from login.
                already = client.get("/login.html?next=/catalog.html", follow_redirects=False)
                self.assertEqual(already.status_code, 302)
                self.assertEqual(already.headers["location"], "/catalog.html")

                # Open-redirect protection on next param.
                evil = client.get("/login.html?next=//evil.example.com", follow_redirects=False)
                self.assertEqual(evil.status_code, 302)
                self.assertEqual(evil.headers["location"], "/")

                # Logout invalidates session.
                out = client.post("/api/auth/logout")
                self.assertEqual(out.status_code, 200)
                self.assertEqual(client.get("/api/auth/me").status_code, 401)
                self.assertEqual(client.get("/dashboard.html", follow_redirects=False).status_code, 302)
            finally:
                store.close()

    def test_main_app_scoped_api_key_and_rate_limit_spoof_protection(self) -> None:
        with TemporaryDirectory() as tmp:
            store = self._configure_temp_auth(main_app_module.app, tmp)
            try:
                api_key = store.create_api_key("mobile-backend", scope="analyze")["api_key"]
                client = TestClient(main_app_module.app)

                self.assertEqual(client.get("/", follow_redirects=False).status_code, 302)
                self.assertEqual(client.get("/api/skus").status_code, 401)
                self.assertEqual(client.post("/api/analyze").status_code, 401)

                # Invalid API key -> 401
                self.assertEqual(
                    client.get("/api/health", headers={"Authorization": "Bearer sk_shelf_fake"}).status_code,
                    401,
                )

                # Valid analyze-scoped API key cannot access admin endpoints -> 403!
                auth_headers = {"Authorization": f"Bearer {api_key}"}
                for blocked in (
                    ("GET", "/api/catalog/skus"),
                    ("GET", "/api/dashboard/overview"),
                    ("GET", "/api/reports"),
                    ("GET", "/api/scans"),
                    ("GET", "/api/perf"),
                    ("POST", "/api/save-crop"),
                ):
                    resp = client.request(blocked[0], blocked[1], headers=auth_headers)
                    self.assertEqual(resp.status_code, 403, f"Expected 403 for {blocked}")

                # Spoofing X-Forwarded-For from an untrusted peer (testclient) MUST NOT bypass rate limit.
                for i in range(auth.LOGIN_MAX_FAILURES):
                    r = client.post(
                        "/api/auth/login",
                        json={"username": "admin", "password": "bad"},
                        headers={"X-Forwarded-For": f"10.0.0.{i + 1}"},
                    )
                    self.assertEqual(r.status_code, 401)
                locked = client.post(
                    "/api/auth/login",
                    json={"username": "admin", "password": "SecretPass!1"},
                    headers={"X-Forwarded-For": "203.0.113.99"},
                )
                self.assertEqual(locked.status_code, 429)

                # Clear rate limiter and confirm normal admin login still works.
                auth._rate_limiter = auth._LoginRateLimiter()
                ok = client.post("/api/auth/login", json={"username": "admin", "password": "SecretPass!1"})
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(client.get("/index.html").status_code, 200)
                self.assertEqual(client.get("/api/skus").status_code, 200)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
