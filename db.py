"""Unified SQLite WAL database for SKUs, embeddings, scan history, and API keys.

Single crash-safe source of truth on the CPU VPS (`data/app.db` by default).
Uses WAL mode + thread-local reusable connections + `busy_timeout` so multiple
uvicorn workers can read/write safely without FAISS file-desync corruption.

Zero PyTorch / Ultralytics / Transformers dependencies.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from sku_attributes import parse_sku_name

DEFAULT_APP_DB_PATH = Path("data/app.db")
DEFAULT_CANVAS_W = 224
DEFAULT_CANVAS_H = 640
DEFAULT_EMBEDDING_DIM = 768
DEFAULT_MODEL_ID = "runs/dinov3_sampler"

EXTERNAL_ID_RE = re.compile(r"[^a-zA-Z0-9._:-]+")


class DbError(ValueError):
    """Raised on invalid SKU metadata or database constraint violations."""


def default_app_db_path() -> Path:
    env_path = os.environ.get("SHELF_APP_DB", "").strip()
    return Path(env_path) if env_path else DEFAULT_APP_DB_PATH


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_external_id(raw: str) -> str:
    clean = EXTERNAL_ID_RE.sub("_", (raw or "").strip()).strip("._-:")
    if not clean:
        raise DbError("external_id cannot be empty.")
    if len(clean) > 120:
        raise DbError("external_id is too long (max 120 characters).")
    return clean


def generate_clean_sku_metadata(sku_id: str, packaging_type: str) -> dict[str, Any]:
    """Derive clean default external_id, display_name, and parsed attributes."""
    attrs = parse_sku_name(sku_id, packaging_type)
    parts: list[str] = []
    if attrs.brand and attrs.brand != "unknown":
        parts.append(attrs.brand)
    if attrs.line:
        parts.append(attrs.line)
    if attrs.flavor:
        parts.append(attrs.flavor)
    if attrs.volume_ml:
        parts.append(f"{attrs.volume_ml}ml")
    if packaging_type:
        parts.append(packaging_type)

    base_slug = "_".join(parts) if parts else f"{sku_id}_{packaging_type}"
    base_slug = EXTERNAL_ID_RE.sub("_", base_slug.lower()).strip("_") or f"{sku_id}_{packaging_type}"

    label_parts: list[str] = []
    if attrs.brand and attrs.brand != "unknown":
        label_parts.append(attrs.brand.replace("_", " ").title())
    if attrs.line:
        label_parts.append(attrs.line.replace("_", " ").title())
    if attrs.flavor:
        label_parts.append(attrs.flavor.replace("_", " ").title())
    if attrs.volume_ml:
        if attrs.volume_ml >= 1000 and attrs.volume_ml % 1000 == 0:
            label_parts.append(f"{attrs.volume_ml // 1000}L")
        elif attrs.volume_ml >= 1000:
            label_parts.append(f"{attrs.volume_ml / 1000:.2f}".rstrip("0").rstrip(".") + "L")
        else:
            label_parts.append(f"{attrs.volume_ml}ml")
    display_name = " ".join(label_parts) if label_parts else sku_id
    if packaging_type:
        display_name = f"{display_name} ({packaging_type})"

    return {
        "external_id": base_slug[:100],
        "display_name": display_name[:160],
        "brand": attrs.brand if attrs.brand != "unknown" else None,
        "line": attrs.line or None,
        "volume_ml": attrs.volume_ml,
        "flavor": attrs.flavor or None,
    }


def vector_to_blob(vec: np.ndarray) -> tuple[bytes, int]:
    arr = np.ascontiguousarray(np.asarray(vec, dtype=np.float32).reshape(-1))
    return arr.tobytes(), int(arr.shape[0])


def blob_to_vector(blob: bytes, dim: int) -> np.ndarray:
    arr = np.frombuffer(blob, dtype=np.float32)
    if dim > 0 and arr.size != dim:
        raise DbError(f"Corrupt embedding blob (got {arr.size} floats, expected {dim}).")
    return arr.copy()


class AppDB:
    """Thread-safe SQLite WAL store shared across app, catalog, pipeline, and auth."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_app_db_path()
        self._init_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._conn_lock = threading.Lock()
        self._local = threading.local()
        self._connections: set[sqlite3.Connection] = set()
        self._initialized = False

    def _get_conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            self.db_path,
            timeout=15.0,
            check_same_thread=False,
        )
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

    def ensure_initialized(self) -> None:
        if self._initialized and self.db_path.is_file():
            return
        with self._init_lock:
            if self._initialized and self.db_path.is_file():
                return
            conn = self._get_conn()
            with self._write_lock:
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

                    CREATE TABLE IF NOT EXISTS skus (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        sku_id TEXT NOT NULL,
                        packaging_type TEXT NOT NULL,
                        external_id TEXT NOT NULL UNIQUE,
                        display_name TEXT NOT NULL,
                        brand TEXT,
                        line TEXT,
                        volume_ml INTEGER,
                        flavor TEXT,
                        metadata_reviewed INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE(sku_id, packaging_type)
                    );

                    CREATE TABLE IF NOT EXISTS gallery_images (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        sku_ref_id INTEGER NOT NULL REFERENCES skus(id) ON DELETE CASCADE,
                        image_path TEXT NOT NULL UNIQUE,
                        filename TEXT NOT NULL,
                        md5 TEXT,
                        embedding BLOB,
                        embedding_dim INTEGER,
                        model_id TEXT,
                        status TEXT NOT NULL DEFAULT 'indexed',
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_gallery_images_sku
                        ON gallery_images(sku_ref_id);
                    CREATE INDEX IF NOT EXISTS idx_gallery_images_status
                        ON gallery_images(status);

                    CREATE TABLE IF NOT EXISTS gallery_meta (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        version INTEGER NOT NULL DEFAULT 1,
                        model_id TEXT NOT NULL,
                        canvas_w INTEGER NOT NULL,
                        canvas_h INTEGER NOT NULL,
                        embedding_dim INTEGER NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS scans (
                        id TEXT PRIMARY KEY,
                        client_key_id INTEGER,
                        client_name TEXT,
                        source_filename TEXT,
                        image_key TEXT NOT NULL,
                        storage_backend TEXT NOT NULL,
                        width INTEGER NOT NULL,
                        height INTEGER NOT NULL,
                        total_detections INTEGER NOT NULL,
                        recognized INTEGER NOT NULL,
                        unknown INTEGER NOT NULL,
                        timings_json TEXT NOT NULL,
                        counts_json TEXT NOT NULL,
                        needs_review INTEGER NOT NULL DEFAULT 0,
                        quality_json TEXT,
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_scans_created_at
                        ON scans(created_at DESC);

                    CREATE TABLE IF NOT EXISTS scan_detections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        scan_id TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
                        det_id INTEGER NOT NULL,
                        sku_id TEXT,
                        external_id TEXT,
                        packaging TEXT,
                        status TEXT NOT NULL,
                        reason TEXT,
                        det_conf REAL NOT NULL,
                        similarity REAL,
                        margin REAL,
                        box_json TEXT NOT NULL,
                        match_path TEXT,
                        runner_up_json TEXT,
                        UNIQUE(scan_id, det_id)
                    );

                    CREATE INDEX IF NOT EXISTS idx_scan_detections_scan
                        ON scan_detections(scan_id);
                    """
                )
                # Safe idempotent schema upgrades for existing app.db files
                sku_cols = {
                    r[1] for r in conn.execute("PRAGMA table_info(skus)").fetchall()
                }
                if "metadata_reviewed" not in sku_cols:
                    conn.execute(
                        "ALTER TABLE skus ADD COLUMN metadata_reviewed INTEGER NOT NULL DEFAULT 0"
                    )

                scan_cols = {
                    r[1] for r in conn.execute("PRAGMA table_info(scans)").fetchall()
                }
                if "needs_review" not in scan_cols:
                    conn.execute(
                        "ALTER TABLE scans ADD COLUMN needs_review INTEGER NOT NULL DEFAULT 0"
                    )
                if "quality_json" not in scan_cols:
                    conn.execute("ALTER TABLE scans ADD COLUMN quality_json TEXT")

                row = conn.execute("SELECT id FROM gallery_meta WHERE id = 1").fetchone()
                if row is None:
                    conn.execute(
                        """
                        INSERT INTO gallery_meta (
                            id, version, model_id, canvas_w, canvas_h, embedding_dim, updated_at
                        ) VALUES (1, 1, ?, ?, ?, ?, ?)
                        """,
                        (
                            DEFAULT_MODEL_ID,
                            DEFAULT_CANVAS_W,
                            DEFAULT_CANVAS_H,
                            DEFAULT_EMBEDDING_DIM,
                            _utc_now_iso(),
                        ),
                    )
                conn.commit()
            self._initialized = True

    # ------------------------------------------------------------------ #
    # Gallery meta & version

    def get_gallery_meta(self) -> dict[str, Any]:
        self.ensure_initialized()
        row = self._get_conn().execute(
            "SELECT version, model_id, canvas_w, canvas_h, embedding_dim, updated_at FROM gallery_meta WHERE id = 1"
        ).fetchone()
        return dict(row)

    def get_gallery_version(self) -> int:
        self.ensure_initialized()
        row = self._get_conn().execute("SELECT version FROM gallery_meta WHERE id = 1").fetchone()
        return int(row["version"]) if row else 1

    def set_gallery_meta(
        self,
        *,
        model_id: str,
        canvas_w: int,
        canvas_h: int,
        embedding_dim: int,
        bump_version: bool = True,
    ) -> int:
        self.ensure_initialized()
        conn = self._get_conn()
        with self._write_lock:
            if bump_version:
                conn.execute(
                    """
                    UPDATE gallery_meta
                    SET version = version + 1,
                        model_id = ?,
                        canvas_w = ?,
                        canvas_h = ?,
                        embedding_dim = ?,
                        updated_at = ?
                    WHERE id = 1
                    """,
                    (model_id, int(canvas_w), int(canvas_h), int(embedding_dim), _utc_now_iso()),
                )
            else:
                conn.execute(
                    """
                    UPDATE gallery_meta
                    SET model_id = ?,
                        canvas_w = ?,
                        canvas_h = ?,
                        embedding_dim = ?,
                        updated_at = ?
                    WHERE id = 1
                    """,
                    (model_id, int(canvas_w), int(canvas_h), int(embedding_dim), _utc_now_iso()),
                )
            conn.commit()
            row = conn.execute("SELECT version FROM gallery_meta WHERE id = 1").fetchone()
            return int(row["version"])

    def _bump_gallery_version_locked(self, conn: sqlite3.Connection) -> int:
        conn.execute(
            "UPDATE gallery_meta SET version = version + 1, updated_at = ? WHERE id = 1",
            (_utc_now_iso(),),
        )
        row = conn.execute("SELECT version FROM gallery_meta WHERE id = 1").fetchone()
        return int(row["version"])

    # ------------------------------------------------------------------ #
    # SKUs

    def _allocate_unique_external_id_locked(
        self,
        conn: sqlite3.Connection,
        candidate: str,
        exclude_sku_ref_id: int | None = None,
    ) -> str:
        base = sanitize_external_id(candidate)
        suffix = 0
        while True:
            probe = base if suffix == 0 else f"{base}_{suffix}"
            row = conn.execute(
                "SELECT id FROM skus WHERE external_id = ?",
                (probe,),
            ).fetchone()
            if row is None or (exclude_sku_ref_id is not None and int(row["id"]) == exclude_sku_ref_id):
                return probe
            suffix += 1

    def ensure_sku(
        self,
        sku_id: str,
        packaging_type: str,
        *,
        external_id: str | None = None,
        display_name: str | None = None,
        brand: str | None = None,
        line: str | None = None,
        volume_ml: int | None = None,
        flavor: str | None = None,
    ) -> dict[str, Any]:
        self.ensure_initialized()
        conn = self._get_conn()
        with self._write_lock:
            existing = conn.execute(
                "SELECT * FROM skus WHERE sku_id = ? AND packaging_type = ?",
                (sku_id, packaging_type),
            ).fetchone()
            if existing is not None:
                item = dict(existing)
                item["metadata_reviewed"] = bool(item.get("metadata_reviewed", 0))
                return item

            defaults = generate_clean_sku_metadata(sku_id, packaging_type)
            has_custom_ext = external_id is not None and bool(external_id.strip())
            has_custom_name = display_name is not None and bool(display_name.strip())
            chosen_ext = (
                sanitize_external_id(external_id)
                if has_custom_ext
                else self._allocate_unique_external_id_locked(conn, defaults["external_id"])
            )
            chosen_name = (
                display_name.strip()[:160]
                if has_custom_name
                else defaults["display_name"]
            )
            reviewed = 1 if (has_custom_ext or has_custom_name) else 0
            now = _utc_now_iso()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO skus (
                        sku_id, packaging_type, external_id, display_name,
                        brand, line, volume_ml, flavor, metadata_reviewed, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sku_id,
                        packaging_type,
                        chosen_ext,
                        chosen_name,
                        brand if brand is not None else defaults["brand"],
                        line if line is not None else defaults["line"],
                        volume_ml if volume_ml is not None else defaults["volume_ml"],
                        flavor if flavor is not None else defaults["flavor"],
                        reviewed,
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DbError(f"SKU external_id '{chosen_ext}' is already in use.") from exc
            conn.commit()
            row = conn.execute("SELECT * FROM skus WHERE id = ?", (cur.lastrowid,)).fetchone()
            item = dict(row)
            item["metadata_reviewed"] = bool(item.get("metadata_reviewed", 0))
            return item

    def get_sku(self, sku_id: str, packaging_type: str) -> dict[str, Any] | None:
        self.ensure_initialized()
        row = self._get_conn().execute(
            "SELECT * FROM skus WHERE sku_id = ? AND packaging_type = ?",
            (sku_id, packaging_type),
        ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["metadata_reviewed"] = bool(item.get("metadata_reviewed", 0))
        return item

    def list_skus(self) -> list[dict[str, Any]]:
        self.ensure_initialized()
        rows = self._get_conn().execute(
            """
            SELECT
                s.*,
                COUNT(g.id) AS total_images,
                SUM(CASE WHEN g.status = 'indexed' THEN 1 ELSE 0 END) AS indexed_images,
                SUM(CASE WHEN g.status = 'pending_embed' THEN 1 ELSE 0 END) AS pending_images
            FROM skus s
            LEFT JOIN gallery_images g ON g.sku_ref_id = s.id
            GROUP BY s.id
            ORDER BY s.packaging_type, s.sku_id
            """
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["total_images"] = int(item["total_images"] or 0)
            item["indexed_images"] = int(item["indexed_images"] or 0)
            item["pending_images"] = int(item["pending_images"] or 0)
            item["metadata_reviewed"] = bool(item.get("metadata_reviewed", 0))
            out.append(item)
        return out

    def update_sku_metadata(
        self,
        sku_id: str,
        packaging_type: str,
        *,
        external_id: str | None = None,
        display_name: str | None = None,
        mark_reviewed: bool = True,
    ) -> dict[str, Any]:
        """Update editable metadata (external_id, display_name) without renaming folders."""
        self.ensure_initialized()
        conn = self._get_conn()
        with self._write_lock:
            row = conn.execute(
                "SELECT * FROM skus WHERE sku_id = ? AND packaging_type = ?",
                (sku_id, packaging_type),
            ).fetchone()
            if row is None:
                raise DbError(f"SKU not found: {packaging_type}/{sku_id}")

            new_ext = (
                sanitize_external_id(external_id)
                if external_id is not None and external_id.strip()
                else str(row["external_id"])
            )
            new_name = (
                display_name.strip()[:160]
                if display_name is not None and display_name.strip()
                else str(row["display_name"])
            )
            new_reviewed = 1 if mark_reviewed else int(row["metadata_reviewed"] or 0)
            try:
                conn.execute(
                    """
                    UPDATE skus
                    SET external_id = ?, display_name = ?, metadata_reviewed = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_ext, new_name, new_reviewed, _utc_now_iso(), row["id"]),
                )
            except sqlite3.IntegrityError as exc:
                raise DbError(f"external_id '{new_ext}' is already assigned to another SKU.") from exc
            self._bump_gallery_version_locked(conn)
            conn.commit()
            updated = conn.execute("SELECT * FROM skus WHERE id = ?", (row["id"],)).fetchone()
            item = dict(updated)
            item["metadata_reviewed"] = bool(item.get("metadata_reviewed", 0))
            return item

    def bulk_update_sku_metadata(
        self,
        rows: list[dict[str, Any]],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Atomically validate and apply bulk external_id / display_name updates."""
        self.ensure_initialized()
        conn = self._get_conn()
        with self._write_lock:
            existing_rows = conn.execute("SELECT * FROM skus").fetchall()
            by_key: dict[tuple[str, str], dict[str, Any]] = {
                (str(r["sku_id"]), str(r["packaging_type"])): dict(r)
                for r in existing_rows
            }

            errors: list[dict[str, Any]] = []
            seen_keys: set[tuple[str, str]] = set()
            planned: list[dict[str, Any]] = []
            unchanged = 0

            for idx, raw in enumerate(rows, start=1):
                sku_id = str(raw.get("sku_id") or "").strip()
                packaging = str(raw.get("packaging_type") or "").strip().lower()
                if not sku_id or not packaging:
                    errors.append(
                        {"row": idx, "sku_id": sku_id, "packaging_type": packaging, "error": "Missing sku_id or packaging_type."}
                    )
                    continue
                key = (sku_id, packaging)
                if key in seen_keys:
                    errors.append(
                        {"row": idx, "sku_id": sku_id, "packaging_type": packaging, "error": f"Duplicate SKU row: {packaging}/{sku_id}."}
                    )
                    continue
                seen_keys.add(key)

                cur = by_key.get(key)
                if cur is None:
                    errors.append(
                        {"row": idx, "sku_id": sku_id, "packaging_type": packaging, "error": f"Unknown SKU: {packaging}/{sku_id}."}
                    )
                    continue

                raw_ext = raw.get("external_id")
                raw_name = raw.get("display_name")
                try:
                    new_ext = (
                        sanitize_external_id(str(raw_ext))
                        if raw_ext is not None and str(raw_ext).strip()
                        else str(cur["external_id"])
                    )
                except DbError as exc:
                    errors.append({"row": idx, "sku_id": sku_id, "packaging_type": packaging, "error": str(exc)})
                    continue

                new_name = (
                    str(raw_name).strip()[:160]
                    if raw_name is not None and str(raw_name).strip()
                    else str(cur["display_name"])
                )

                cur_reviewed = int(cur.get("metadata_reviewed") or 0)
                raw_rev = raw.get("metadata_reviewed")
                changed_meta = (new_ext != str(cur["external_id"])) or (new_name != str(cur["display_name"]))
                if changed_meta:
                    new_reviewed = 1
                elif raw_rev is not None and str(raw_rev).strip() != "":
                    new_reviewed = 1 if str(raw_rev).strip().lower() in ("1", "true", "yes", "y") else 0
                else:
                    new_reviewed = cur_reviewed

                if not changed_meta and new_reviewed == cur_reviewed:
                    unchanged += 1
                    continue

                planned.append(
                    {
                        "row": idx,
                        "id": int(cur["id"]),
                        "sku_id": sku_id,
                        "packaging_type": packaging,
                        "old_external_id": str(cur["external_id"]),
                        "external_id": new_ext,
                        "old_display_name": str(cur["display_name"]),
                        "display_name": new_name,
                        "metadata_reviewed": bool(new_reviewed),
                        "_reviewed_int": new_reviewed,
                    }
                )

            # Check cross-row external_id uniqueness against the resulting full table state.
            planned_by_id = {p["id"]: p for p in planned}
            owner_by_ext: dict[str, tuple[int, str, str]] = {}
            for r in existing_rows:
                rid = int(r["id"])
                p = planned_by_id.get(rid)
                final_ext = p["external_id"] if p is not None else str(r["external_id"])
                if final_ext in owner_by_ext:
                    other_id, other_pack, other_sku = owner_by_ext[final_ext]
                    offending = p or planned_by_id.get(other_id)
                    errors.append(
                        {
                            "row": offending["row"] if offending else 0,
                            "sku_id": str(r["sku_id"]),
                            "packaging_type": str(r["packaging_type"]),
                            "error": f"Duplicate external_id '{final_ext}' conflicts with {other_pack}/{other_sku}.",
                        }
                    )
                else:
                    owner_by_ext[final_ext] = (rid, str(r["packaging_type"]), str(r["sku_id"]))

            changes_out = [
                {k: v for k, v in p.items() if not k.startswith("_") and k != "id"}
                for p in planned
            ]
            if errors:
                return {
                    "dry_run": dry_run,
                    "ok": False,
                    "updated": 0,
                    "unchanged": unchanged,
                    "errors": errors,
                    "changes": changes_out,
                }
            if dry_run or not planned:
                return {
                    "dry_run": dry_run,
                    "ok": True,
                    "updated": len(planned),
                    "unchanged": unchanged,
                    "errors": [],
                    "changes": changes_out,
                }

            now = _utc_now_iso()
            try:
                # Two-phase external_id update so swaps (A<->B) never violate UNIQUE(external_id).
                for p in planned:
                    if p["external_id"] != p["old_external_id"]:
                        conn.execute(
                            "UPDATE skus SET external_id = ? WHERE id = ?",
                            (f"__bulk_swap_{p['id']}_{now}__", p["id"]),
                        )
                for p in planned:
                    conn.execute(
                        """
                        UPDATE skus
                        SET external_id = ?, display_name = ?, metadata_reviewed = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (p["external_id"], p["display_name"], p["_reviewed_int"], now, p["id"]),
                    )
                self._bump_gallery_version_locked(conn)
                conn.commit()
            except sqlite3.IntegrityError as exc:
                conn.rollback()
                raise DbError(f"Bulk metadata update failed: {exc}") from exc

            return {
                "dry_run": False,
                "ok": True,
                "updated": len(planned),
                "unchanged": unchanged,
                "errors": [],
                "changes": changes_out,
            }

    def rename_sku(
        self,
        sku_id: str,
        packaging_type: str,
        new_sku_id: str,
        new_packaging_type: str,
        path_map: dict[str, str],
        *,
        external_id: str | None = None,
        display_name: str | None = None,
    ) -> dict[str, Any] | None:
        """Move a SKU slug/packaging while keeping its stable external_id intact."""
        self.ensure_initialized()
        conn = self._get_conn()
        with self._write_lock:
            row = conn.execute(
                "SELECT * FROM skus WHERE sku_id = ? AND packaging_type = ?",
                (sku_id, packaging_type),
            ).fetchone()
            if row is None:
                return None

            has_custom_ext = external_id is not None and bool(external_id.strip())
            has_custom_name = display_name is not None and bool(display_name.strip())
            new_ext = sanitize_external_id(external_id) if has_custom_ext else str(row["external_id"])
            new_name = display_name.strip()[:160] if has_custom_name else str(row["display_name"])
            new_reviewed = 1 if (has_custom_ext or has_custom_name) else int(row["metadata_reviewed"] or 0)
            try:
                conn.execute(
                    """
                    UPDATE skus
                    SET sku_id = ?, packaging_type = ?, external_id = ?, display_name = ?,
                        metadata_reviewed = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_sku_id, new_packaging_type, new_ext, new_name, new_reviewed, _utc_now_iso(), row["id"]),
                )
            except sqlite3.IntegrityError as exc:
                raise DbError(f"Target SKU or external_id already exists.") from exc

            for old_path, new_path in path_map.items():
                conn.execute(
                    "UPDATE gallery_images SET image_path = ? WHERE image_path = ?",
                    (new_path, old_path),
                )
            self._bump_gallery_version_locked(conn)
            conn.commit()
            updated = conn.execute("SELECT * FROM skus WHERE id = ?", (row["id"],)).fetchone()
            item = dict(updated)
            item["metadata_reviewed"] = bool(item.get("metadata_reviewed", 0))
            return item

    def delete_sku(self, sku_id: str, packaging_type: str) -> bool:
        self.ensure_initialized()
        conn = self._get_conn()
        with self._write_lock:
            cur = conn.execute(
                "DELETE FROM skus WHERE sku_id = ? AND packaging_type = ?",
                (sku_id, packaging_type),
            )
            if cur.rowcount > 0:
                self._bump_gallery_version_locked(conn)
            conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------ #
    # Gallery images & embeddings

    def upsert_gallery_images(
        self,
        records: list[dict[str, Any]],
        vectors: np.ndarray | None = None,
        *,
        model_id: str | None = None,
        status: str = "indexed",
    ) -> int:
        """Insert or update gallery image rows (+ optional embeddings) atomically."""
        if not records:
            return self.get_gallery_version()
        if vectors is not None and len(vectors) != len(records):
            raise DbError("records and vectors must have the same length.")

        self.ensure_initialized()
        conn = self._get_conn()
        with self._write_lock:
            now = _utc_now_iso()
            meta = conn.execute("SELECT model_id FROM gallery_meta WHERE id = 1").fetchone()
            effective_model = model_id or (str(meta["model_id"]) if meta else DEFAULT_MODEL_ID)

            for idx, rec in enumerate(records):
                sku_id = rec["sku_id"]
                packaging = rec["packaging_type"]
                row = conn.execute(
                    "SELECT id FROM skus WHERE sku_id = ? AND packaging_type = ?",
                    (sku_id, packaging),
                ).fetchone()
                if row is None:
                    defaults = generate_clean_sku_metadata(sku_id, packaging)
                    ext_id = self._allocate_unique_external_id_locked(conn, defaults["external_id"])
                    cur = conn.execute(
                        """
                        INSERT INTO skus (
                            sku_id, packaging_type, external_id, display_name,
                            brand, line, volume_ml, flavor, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sku_id,
                            packaging,
                            ext_id,
                            defaults["display_name"],
                            defaults["brand"],
                            defaults["line"],
                            defaults["volume_ml"],
                            defaults["flavor"],
                            now,
                            now,
                        ),
                    )
                    sku_ref_id = int(cur.lastrowid)
                else:
                    sku_ref_id = int(row["id"])

                blob: bytes | None = None
                dim: int | None = None
                row_status = status
                if vectors is not None:
                    blob, dim = vector_to_blob(vectors[idx])
                    row_status = "indexed"
                elif status == "indexed":
                    row_status = "pending_embed"

                image_path = rec["image_path"]
                filename = rec.get("filename") or Path(image_path).name
                md5 = rec.get("md5")

                conn.execute(
                    """
                    INSERT INTO gallery_images (
                        sku_ref_id, image_path, filename, md5,
                        embedding, embedding_dim, model_id, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(image_path) DO UPDATE SET
                        sku_ref_id = excluded.sku_ref_id,
                        filename = excluded.filename,
                        md5 = COALESCE(excluded.md5, gallery_images.md5),
                        embedding = COALESCE(excluded.embedding, gallery_images.embedding),
                        embedding_dim = COALESCE(excluded.embedding_dim, gallery_images.embedding_dim),
                        model_id = CASE
                            WHEN excluded.embedding IS NOT NULL THEN excluded.model_id
                            ELSE gallery_images.model_id
                        END,
                        status = CASE
                            WHEN excluded.embedding IS NOT NULL THEN 'indexed'
                            ELSE excluded.status
                        END
                    """,
                    (
                        sku_ref_id,
                        image_path,
                        filename,
                        md5,
                        blob,
                        dim,
                        effective_model if blob is not None else None,
                        row_status,
                        now,
                    ),
                )

            version = self._bump_gallery_version_locked(conn)
            conn.commit()
            return version

    def remove_gallery_paths(self, image_paths: list[str]) -> int:
        if not image_paths:
            return self.get_gallery_version()
        self.ensure_initialized()
        conn = self._get_conn()
        with self._write_lock:
            placeholders = ",".join("?" for _ in image_paths)
            cur = conn.execute(
                f"DELETE FROM gallery_images WHERE image_path IN ({placeholders})",
                tuple(image_paths),
            )
            version = self._bump_gallery_version_locked(conn) if cur.rowcount > 0 else self.get_gallery_version()
            conn.commit()
            return version

    def list_pending_gallery_images(self) -> list[dict[str, Any]]:
        self.ensure_initialized()
        rows = self._get_conn().execute(
            """
            SELECT g.id, g.image_path, g.filename, g.md5, s.sku_id, s.packaging_type, s.external_id
            FROM gallery_images g
            JOIN skus s ON s.id = g.sku_ref_id
            WHERE g.status = 'pending_embed' OR g.embedding IS NULL
            ORDER BY g.id
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def load_indexed_gallery(self) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
        """Return (meta, entries, vectors_float32) for all indexed gallery images."""
        self.ensure_initialized()
        conn = self._get_conn()
        meta = dict(
            conn.execute(
                "SELECT version, model_id, canvas_w, canvas_h, embedding_dim, updated_at FROM gallery_meta WHERE id = 1"
            ).fetchone()
        )
        rows = conn.execute(
            """
            SELECT
                g.id AS db_id,
                g.image_path,
                g.embedding,
                g.embedding_dim,
                s.sku_id,
                s.packaging_type,
                s.external_id,
                s.display_name
            FROM gallery_images g
            JOIN skus s ON s.id = g.sku_ref_id
            WHERE g.status = 'indexed' AND g.embedding IS NOT NULL
            ORDER BY g.id
            """
        ).fetchall()

        dim = int(meta["embedding_dim"] or DEFAULT_EMBEDDING_DIM)
        entries: list[dict[str, Any]] = []
        vecs: list[np.ndarray] = []
        for idx, row in enumerate(rows):
            row_dim = int(row["embedding_dim"] or dim)
            dim = row_dim
            vecs.append(blob_to_vector(row["embedding"], row_dim))
            entries.append(
                {
                    "id": idx,
                    "db_id": int(row["db_id"]),
                    "sku_id": str(row["sku_id"]),
                    "packaging_type": str(row["packaging_type"]),
                    "external_id": str(row["external_id"]),
                    "display_name": str(row["display_name"]),
                    "image_path": str(row["image_path"]),
                }
            )
        vectors = np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, dim), dtype=np.float32)
        return meta, entries, vectors

    def gallery_index_stats(self) -> dict[str, Any]:
        self.ensure_initialized()
        conn = self._get_conn()
        meta = dict(
            conn.execute(
                "SELECT version, model_id, canvas_w, canvas_h, embedding_dim, updated_at FROM gallery_meta WHERE id = 1"
            ).fetchone()
        )
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'indexed' AND embedding IS NOT NULL THEN 1 ELSE 0 END) AS indexed,
                SUM(CASE WHEN status = 'pending_embed' OR embedding IS NULL THEN 1 ELSE 0 END) AS pending
            FROM gallery_images
            """
        ).fetchone()
        indexed = int(row["indexed"] or 0)
        pending = int(row["pending"] or 0)
        return {
            "exists": indexed > 0 or pending > 0,
            "version": int(meta["version"]),
            "model": meta["model_id"],
            "canvas": {"width": int(meta["canvas_w"]), "height": int(meta["canvas_h"])},
            "num_vectors": indexed,
            "pending_embed": pending,
            "stale": pending > 0,
            "updated_at": meta["updated_at"],
        }

    # ------------------------------------------------------------------ #
    # Scans & detections history

    def record_scan(
        self,
        *,
        scan_id: str,
        image_key: str,
        storage_backend: str,
        width: int,
        height: int,
        summary: dict[str, Any],
        counts: list[dict[str, Any]],
        detections: list[dict[str, Any]],
        timings_ms: dict[str, Any],
        needs_review: bool = False,
        quality: dict[str, Any] | None = None,
        client_key_id: int | None = None,
        client_name: str | None = None,
        source_filename: str | None = None,
    ) -> None:
        self.ensure_initialized()
        conn = self._get_conn()
        with self._write_lock:
            now = _utc_now_iso()
            conn.execute(
                """
                INSERT INTO scans (
                    id, client_key_id, client_name, source_filename,
                    image_key, storage_backend, width, height,
                    total_detections, recognized, unknown,
                    timings_json, counts_json, needs_review, quality_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scan_id,
                    client_key_id,
                    client_name,
                    source_filename,
                    image_key,
                    storage_backend,
                    int(width),
                    int(height),
                    int(summary.get("total_detections", len(detections))),
                    int(summary.get("recognized", 0)),
                    int(summary.get("unknown", 0)),
                    json.dumps(timings_ms, ensure_ascii=False),
                    json.dumps(counts, ensure_ascii=False),
                    1 if needs_review else 0,
                    json.dumps(quality, ensure_ascii=False) if quality is not None else None,
                    now,
                ),
            )
            det_rows = [
                (
                    scan_id,
                    int(det["id"]),
                    det.get("sku_id"),
                    det.get("external_id"),
                    det.get("packaging"),
                    str(det.get("status") or "unknown"),
                    det.get("reason"),
                    float(det.get("det_conf") or 0.0),
                    det.get("similarity"),
                    det.get("margin"),
                    json.dumps(det.get("box") or [0, 0, 0, 0]),
                    det.get("match_path"),
                    json.dumps(det["runner_up"]) if det.get("runner_up") is not None else None,
                )
                for det in detections
            ]
            if det_rows:
                conn.executemany(
                    """
                    INSERT INTO scan_detections (
                        scan_id, det_id, sku_id, external_id, packaging,
                        status, reason, det_conf, similarity, margin,
                        box_json, match_path, runner_up_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    det_rows,
                )
            conn.commit()

    def get_scan(self, scan_id: str, *, include_detections: bool = True) -> dict[str, Any] | None:
        self.ensure_initialized()
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        if row is None:
            return None
        out = {
            "id": str(row["id"]),
            "client_key_id": row["client_key_id"],
            "client_name": row["client_name"],
            "source_filename": row["source_filename"],
            "image_key": str(row["image_key"]),
            "storage_backend": str(row["storage_backend"]),
            "width": int(row["width"]),
            "height": int(row["height"]),
            "summary": {
                "total_detections": int(row["total_detections"]),
                "recognized": int(row["recognized"]),
                "unknown": int(row["unknown"]),
            },
            "timings_ms": json.loads(row["timings_json"]),
            "counts": json.loads(row["counts_json"]),
            "needs_review": bool(row["needs_review"]),
            "quality": json.loads(row["quality_json"]) if row["quality_json"] else None,
            "created_at": str(row["created_at"]),
        }
        if include_detections:
            det_rows = conn.execute(
                "SELECT * FROM scan_detections WHERE scan_id = ? ORDER BY det_id",
                (scan_id,),
            ).fetchall()
            out["detections"] = [
                {
                    "id": int(d["det_id"]),
                    "sku_id": d["sku_id"],
                    "external_id": d["external_id"],
                    "packaging": d["packaging"],
                    "status": str(d["status"]),
                    "reason": d["reason"],
                    "det_conf": float(d["det_conf"]),
                    "similarity": d["similarity"],
                    "margin": d["margin"],
                    "box": json.loads(d["box_json"]),
                    "match_path": d["match_path"],
                    "runner_up": json.loads(d["runner_up_json"]) if d["runner_up_json"] else None,
                    "crop_url": f"/api/scans/{scan_id}/crops/{int(d['det_id'])}",
                }
                for d in det_rows
            ]
        return out

    def get_scan_detection(self, scan_id: str, det_id: int) -> dict[str, Any] | None:
        self.ensure_initialized()
        row = self._get_conn().execute(
            """
            SELECT d.*, s.image_key, s.storage_backend
            FROM scan_detections d
            JOIN scans s ON s.id = d.scan_id
            WHERE d.scan_id = ? AND d.det_id = ?
            """,
            (scan_id, int(det_id)),
        ).fetchone()
        if row is None:
            return None
        return {
            "scan_id": str(row["scan_id"]),
            "det_id": int(row["det_id"]),
            "image_key": str(row["image_key"]),
            "storage_backend": str(row["storage_backend"]),
            "box": json.loads(row["box_json"]),
            "det_conf": float(row["det_conf"]),
            "sku_id": row["sku_id"],
            "external_id": row["external_id"],
            "packaging": row["packaging"],
            "status": str(row["status"]),
        }

    def list_scans(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        needs_review: bool | None = None,
    ) -> list[dict[str, Any]]:
        self.ensure_initialized()
        where = ""
        params: list[Any] = []
        if needs_review is not None:
            where = "WHERE needs_review = ?"
            params.append(1 if needs_review else 0)
        params.extend([int(limit), int(offset)])
        rows = self._get_conn().execute(
            f"""
            SELECT * FROM scans
            {where}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            tuple(params),
        ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "client_name": r["client_name"],
                "source_filename": r["source_filename"],
                "storage_backend": str(r["storage_backend"]),
                "width": int(r["width"]),
                "height": int(r["height"]),
                "summary": {
                    "total_detections": int(r["total_detections"]),
                    "recognized": int(r["recognized"]),
                    "unknown": int(r["unknown"]),
                },
                "needs_review": bool(r["needs_review"]),
                "quality": json.loads(r["quality_json"]) if r["quality_json"] else None,
                "image_url": f"/api/scans/{r['id']}/image",
                "timings_ms": json.loads(r["timings_json"]),
                "counts": json.loads(r["counts_json"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    def scan_stats(self) -> dict[str, Any]:
        self.ensure_initialized()
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                COALESCE(SUM(total_detections), 0) AS total_detections,
                COALESCE(SUM(recognized), 0) AS total_recognized,
                COALESCE(SUM(unknown), 0) AS total_unknown,
                COALESCE(SUM(needs_review), 0) AS needs_review_scans
            FROM scans
            """
        ).fetchone()
        by_client = conn.execute(
            """
            SELECT COALESCE(client_name, 'unknown') AS client, COUNT(*) AS scans
            FROM scans
            GROUP BY COALESCE(client_name, 'unknown')
            ORDER BY scans DESC
            """
        ).fetchall()
        top_skus = conn.execute(
            """
            SELECT
                sku_id,
                external_id,
                packaging,
                COUNT(*) AS facings,
                ROUND(AVG(similarity), 4) AS avg_confidence
            FROM scan_detections
            WHERE status = 'recognized' AND sku_id IS NOT NULL
            GROUP BY sku_id, packaging
            ORDER BY facings DESC
            LIMIT 20
            """
        ).fetchall()
        by_day = conn.execute(
            """
            SELECT
                SUBSTR(created_at, 1, 10) AS day,
                COUNT(*) AS scans,
                COALESCE(SUM(recognized), 0) AS recognized,
                COALESCE(SUM(unknown), 0) AS unknown,
                COALESCE(SUM(needs_review), 0) AS needs_review
            FROM scans
            GROUP BY SUBSTR(created_at, 1, 10)
            ORDER BY day DESC
            LIMIT 30
            """
        ).fetchall()
        total_dets = int(row["total_detections"] or 0)
        total_rec = int(row["total_recognized"] or 0)
        return {
            "total_scans": int(row["total_scans"] or 0),
            "needs_review_scans": int(row["needs_review_scans"] or 0),
            "total_detections": total_dets,
            "total_recognized": total_rec,
            "total_unknown": int(row["total_unknown"] or 0),
            "recognition_rate": round(total_rec / total_dets, 4) if total_dets > 0 else 0.0,
            "by_client": [{"client": str(r["client"]), "scans": int(r["scans"])} for r in by_client],
            "top_skus": [
                {
                    "sku_id": str(r["sku_id"]),
                    "external_id": r["external_id"],
                    "packaging_type": r["packaging"],
                    "facings": int(r["facings"]),
                    "avg_confidence": float(r["avg_confidence"]) if r["avg_confidence"] is not None else None,
                }
                for r in top_skus
            ],
            "by_day": [
                {
                    "day": str(r["day"]),
                    "scans": int(r["scans"]),
                    "recognized": int(r["recognized"]),
                    "unknown": int(r["unknown"]),
                    "needs_review": int(r["needs_review"]),
                }
                for r in by_day
            ],
        }


_default_db: AppDB | None = None


def get_default_db() -> AppDB:
    global _default_db
    if _default_db is None:
        _default_db = AppDB()
        _default_db.ensure_initialized()
    return _default_db
