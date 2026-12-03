import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

import app as main_app_module
import auth
import dashboard as dashboard_module


class AuthStoreAndCliTests(unittest.TestCase):
    def test_default_user_seeded_once_and_cli_updates(self) -> None:
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "auth.db"
            store = auth.AuthStore(db_path)
            store.ensure_initialized()

            users = store.list_users()
            self.assertEqual(len(users), 1)
            self.assertEqual(users[0]["username"], "ramy")
            self.assertTrue(users[0]["hashed"])

            user = store.authenticate("ramy", "r")
            self.assertIsNotNone(user)
            self.assertIsNone(store.authenticate("ramy", "wrong"))

            token, _ = store.create_session(user["id"])
            self.assertIsNotNone(store.get_session_user(token))

            # Update password and username via CLI.
            rc = auth.main(["--db", str(db_path), "update-user", "ramy", "--username", "ramy2", "--password", "secret99"])
            self.assertEqual(rc, 0)

            # Old session is invalidated and old credentials rejected.
            self.assertIsNone(store.get_session_user(token))
            self.assertIsNone(store.authenticate("ramy", "r"))
            self.assertIsNotNone(store.authenticate("ramy2", "secret99"))

            # Re-initializing does NOT recreate 'ramy' because users table is non-empty.
            store2 = auth.AuthStore(db_path)
            store2.ensure_initialized()
            self.assertEqual([u["username"] for u in store2.list_users()], ["ramy2"])

    def test_direct_sqlite_edit_works_and_auto_hashes(self) -> None:
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "auth.db"
            store = auth.AuthStore(db_path)
            user = store.authenticate("ramy", "r")
            self.assertIsNotNone(user)
            token, _ = store.create_session(user["id"])

            # Simulate user editing SQLite database directly with a plaintext password.
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    "UPDATE users SET username = ?, password_hash = ? WHERE id = ?",
                    ("boss", "directpass123", user["id"]),
                )
                conn.commit()

            # Existing session is invalidated immediately after direct DB change.
            self.assertIsNone(store.get_session_user(token))

            # Old password fails; direct plaintext password works and auto-upgrades to PBKDF2.
            self.assertIsNone(store.authenticate("boss", "r"))
            authed = store.authenticate("boss", "directpass123")
            self.assertEqual(authed["username"], "boss")

            with sqlite3.connect(db_path) as conn:
                stored_hash = conn.execute("SELECT password_hash FROM users WHERE id = ?", (user["id"],)).fetchone()[0]
            self.assertTrue(stored_hash.startswith(auth.PBKDF2_PREFIX))
            self.assertIsNotNone(store.authenticate("boss", "directpass123"))


class AuthMiddlewareTests(unittest.TestCase):
    def _configure_temp_auth(self, fastapi_app, tmp_dir: str) -> auth.AuthStore:
        db_path = Path(tmp_dir) / "auth.db"
        store = auth.AuthStore(db_path)
        store.ensure_initialized()
        fastapi_app.state.auth_store = store
        auth._rate_limiter = auth._LoginRateLimiter()
        return store

    def test_dashboard_app_blocks_unauthenticated_and_allows_after_login(self) -> None:
        with TemporaryDirectory() as tmp:
            self._configure_temp_auth(dashboard_module.app, tmp)
            client = TestClient(dashboard_module.app)

            # Public pages/styles accessible without login.
            self.assertEqual(client.get("/login.html").status_code, 200)
            self.assertEqual(client.get("/login").status_code, 200)
            self.assertEqual(client.get("/style.css").status_code, 200)

            # All HTML pages redirect to /login.html when unauthenticated.
            for page in ("/", "/index.html", "/catalog.html", "/dashboard.html"):
                resp = client.get(page, follow_redirects=False)
                self.assertEqual(resp.status_code, 302, page)
                self.assertTrue(resp.headers["location"].startswith("/login.html"), page)

            # Protected APIs, scripts, and OpenAPI docs return 401.
            for path in (
                "/api/auth/me",
                "/api/dashboard/overview",
                "/api/catalog/skus",
                "/api/reports",
                "/app.js",
                "/catalog.js",
                "/dashboard.js",
                "/docs",
                "/openapi.json",
            ):
                resp = client.get(path, follow_redirects=False)
                self.assertEqual(resp.status_code, 401, path)

            # Bad credentials rejected.
            bad = client.post("/api/auth/login", json={"username": "ramy", "password": "wrong"})
            self.assertEqual(bad.status_code, 401)

            # Default credentials succeed and set HttpOnly cookie.
            ok = client.post("/api/auth/login", json={"username": "ramy", "password": "r"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json(), {"authenticated": True, "username": "ramy"})
            self.assertIn(auth.SESSION_COOKIE_NAME, ok.cookies)

            # Authenticated requests succeed across all pages and APIs.
            me = client.get("/api/auth/me")
            self.assertEqual(me.status_code, 200)
            self.assertEqual(me.json()["username"], "ramy")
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

    def test_main_app_blocks_unauthenticated_api_and_pages(self) -> None:
        with TemporaryDirectory() as tmp:
            self._configure_temp_auth(main_app_module.app, tmp)
            # Do not enter lifespan (avoids loading YOLO/DINOv3 weights in unit tests).
            client = TestClient(main_app_module.app)

            self.assertEqual(client.get("/", follow_redirects=False).status_code, 302)
            self.assertEqual(client.get("/catalog.html", follow_redirects=False).status_code, 302)
            self.assertEqual(client.get("/api/skus").status_code, 401)
            self.assertEqual(client.get("/api/gallery").status_code, 401)
            self.assertEqual(client.post("/api/analyze").status_code, 401)

            ok = client.post("/api/auth/login", json={"username": "ramy", "password": "r"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(client.get("/index.html").status_code, 200)
            self.assertEqual(client.get("/api/skus").status_code, 200)


if __name__ == "__main__":
    unittest.main()
