"""Idempotent one-shot migration from legacy files into unified SQLite WAL (`data/app.db`).

Migrates (without deleting any source files, so rollback is instant):
  1. `data/auth.db` -> `users`, `sessions`
  2. `gallery/faiss.index` + `gallery/metadata.json` -> `skus`, `gallery_images` (indexed), `gallery_meta`
  3. `data/single_products/{bottle|can|carton}/{sku}/*` -> ensures every folder/file exists in `skus`
     and `gallery_images` (any un-indexed image on disk is marked `pending_embed`).
  4. `data/catalog.csv` (if present, supports UTF-16/UTF-8/Latin-1) -> enriches clean `skus` attributes.

Run:
    python migrate_to_db.py
    python migrate_to_db.py --app-db data/app.db --auth-db data/auth.db --gallery gallery
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from db import (
    DEFAULT_APP_DB_PATH,
    DEFAULT_CANVAS_H,
    DEFAULT_CANVAS_W,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_MODEL_ID,
    AppDB,
)
from enroll import PACKAGING_CLASSES, list_sku_images, posix_from_cwd
from sku_attributes import DEFAULT_CATALOG_CSV, load_catalog_csv, resolve_sku_attributes

logger = logging.getLogger("migrate-to-db")


def _md5_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def migrate_auth(app_db: AppDB, auth_db_path: Path) -> dict[str, int]:
    """Copy existing users and sessions from legacy data/auth.db into app.db."""
    if not auth_db_path.is_file() or auth_db_path.resolve() == app_db.db_path.resolve():
        return {"users_copied": 0, "sessions_copied": 0}

    users_copied = 0
    sessions_copied = 0
    id_map: dict[int, int] = {}

    with closing(sqlite3.connect(auth_db_path)) as src:
        src.row_factory = sqlite3.Row
        tables = {
            r[0]
            for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "users" not in tables:
            return {"users_copied": 0, "sessions_copied": 0}

        src_users = src.execute(
            "SELECT id, username, password_hash, created_at, updated_at FROM users ORDER BY id"
        ).fetchall()
        src_sessions = (
            src.execute(
                """
                SELECT token_hash, user_id, username_snapshot,
                       password_hash_snapshot, created_at, expires_at
                FROM sessions
                """
            ).fetchall()
            if "sessions" in tables
            else []
        )

    dst = app_db._get_conn()
    with app_db._write_lock:
        for u in src_users:
            existing = dst.execute(
                "SELECT id FROM users WHERE username = ?",
                (u["username"],),
            ).fetchone()
            if existing is not None:
                id_map[int(u["id"])] = int(existing["id"])
                continue
            cur = dst.execute(
                """
                INSERT INTO users (username, password_hash, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (u["username"], u["password_hash"], u["created_at"], u["updated_at"]),
            )
            id_map[int(u["id"])] = int(cur.lastrowid)
            users_copied += 1

        for s in src_sessions:
            mapped_uid = id_map.get(int(s["user_id"]))
            if mapped_uid is None:
                continue
            cur = dst.execute(
                """
                INSERT OR IGNORE INTO sessions (
                    token_hash, user_id, username_snapshot,
                    password_hash_snapshot, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    s["token_hash"],
                    mapped_uid,
                    s["username_snapshot"],
                    s["password_hash_snapshot"],
                    int(s["created_at"]),
                    int(s["expires_at"]),
                ),
            )
            if cur.rowcount > 0:
                sessions_copied += 1
        dst.commit()

    return {"users_copied": users_copied, "sessions_copied": sessions_copied}


def migrate_gallery(
    app_db: AppDB,
    *,
    gallery_dir: Path = Path("gallery"),
    products_root: Path = Path("data/single_products"),
    catalog_csv: Path = DEFAULT_CATALOG_CSV,
) -> dict[str, Any]:
    """Import FAISS vectors, metadata.json, catalog.csv attributes, and disk folders."""
    catalog_map = load_catalog_csv(catalog_csv) if catalog_csv.is_file() else {}

    indexed_count = 0
    pending_count = 0
    skus_ensured = 0

    meta_path = gallery_dir / "metadata.json"
    index_path = gallery_dir / "faiss.index"
    indexed_paths: set[str] = set()

    if meta_path.is_file() and index_path.is_file():
        import faiss

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        index = faiss.read_index(str(index_path))
        entries = meta.get("entries") or []
        if index.ntotal != len(entries):
            raise ValueError(
                f"Gallery size mismatch during migration: faiss has {index.ntotal}, metadata has {len(entries)}"
            )
        vectors = (
            index.reconstruct_n(0, index.ntotal).astype(np.float32)
            if index.ntotal
            else np.zeros((0, int(meta.get("embedding_dim") or DEFAULT_EMBEDDING_DIM)), dtype=np.float32)
        )
        canvas = meta.get("image_canvas") or {}
        model_id = str(meta.get("model") or DEFAULT_MODEL_ID)
        canvas_w = int(canvas.get("width") or DEFAULT_CANVAS_W)
        canvas_h = int(canvas.get("height") or DEFAULT_CANVAS_H)
        emb_dim = int(meta.get("embedding_dim") or (vectors.shape[1] if vectors.ndim == 2 else DEFAULT_EMBEDDING_DIM))

        app_db.set_gallery_meta(
            model_id=model_id,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            embedding_dim=emb_dim,
            bump_version=False,
        )

        # Ensure SKUs with enriched catalog attributes first.
        seen_sku_keys: set[tuple[str, str]] = set()
        for entry in entries:
            key = (entry["sku_id"], entry["packaging_type"])
            if key in seen_sku_keys:
                continue
            seen_sku_keys.add(key)
            attr = resolve_sku_attributes(entry["sku_id"], entry["packaging_type"], catalog_map)
            app_db.ensure_sku(
                entry["sku_id"],
                entry["packaging_type"],
                brand=(attr.brand if attr and attr.brand != "unknown" else None),
                line=(attr.line or None) if attr else None,
                volume_ml=attr.volume_ml if attr else None,
                flavor=(attr.flavor or None) if attr else None,
            )
            skus_ensured += 1

        records = []
        for entry in entries:
            img_path = str(entry["image_path"])
            indexed_paths.add(img_path)
            records.append(
                {
                    "sku_id": entry["sku_id"],
                    "packaging_type": entry["packaging_type"],
                    "image_path": img_path,
                    "filename": Path(img_path).name,
                    "md5": _md5_file(Path(img_path)),
                }
            )
        if records:
            app_db.upsert_gallery_images(records, vectors, model_id=model_id, status="indexed")
            indexed_count = len(records)

    # Scan data/single_products for empty SKU folders and un-indexed photos.
    pending_records: list[dict[str, Any]] = []
    if products_root.is_dir():
        for packaging in PACKAGING_CLASSES:
            class_dir = products_root / packaging
            if not class_dir.is_dir():
                continue
            for sku_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
                sku_id = sku_dir.name
                attr = resolve_sku_attributes(sku_id, packaging, catalog_map)
                app_db.ensure_sku(
                    sku_id,
                    packaging,
                    brand=(attr.brand if attr and attr.brand != "unknown" else None),
                    line=(attr.line or None) if attr else None,
                    volume_ml=attr.volume_ml if attr else None,
                    flavor=(attr.flavor or None) if attr else None,
                )
                for img in list_sku_images(sku_dir):
                    rel = posix_from_cwd(img)
                    if rel in indexed_paths:
                        continue
                    pending_records.append(
                        {
                            "sku_id": sku_id,
                            "packaging_type": packaging,
                            "image_path": rel,
                            "filename": img.name,
                            "md5": _md5_file(img),
                        }
                    )
    if pending_records:
        app_db.upsert_gallery_images(pending_records, None, status="pending_embed")
        pending_count = len(pending_records)

    return {
        "skus_total": len(app_db.list_skus()),
        "indexed_vectors": indexed_count,
        "pending_embed": pending_count,
        "gallery_version": app_db.get_gallery_version(),
    }


def run_migration(
    *,
    app_db_path: Path = DEFAULT_APP_DB_PATH,
    auth_db_path: Path = Path("data/auth.db"),
    gallery_dir: Path = Path("gallery"),
    products_root: Path = Path("data/single_products"),
    catalog_csv: Path = DEFAULT_CATALOG_CSV,
) -> dict[str, Any]:
    app_db = AppDB(app_db_path)
    app_db.ensure_initialized()
    try:
        auth_summary = migrate_auth(app_db, auth_db_path)
        gallery_summary = migrate_gallery(
            app_db,
            gallery_dir=gallery_dir,
            products_root=products_root,
            catalog_csv=catalog_csv,
        )
        return {
            "app_db": str(app_db_path),
            "auth": auth_summary,
            "gallery": gallery_summary,
        }
    finally:
        app_db.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate legacy auth.db + FAISS gallery into data/app.db.")
    parser.add_argument("--app-db", type=Path, default=DEFAULT_APP_DB_PATH)
    parser.add_argument("--auth-db", type=Path, default=Path("data/auth.db"))
    parser.add_argument("--gallery", type=Path, default=Path("gallery"))
    parser.add_argument("--products", type=Path, default=Path("data/single_products"))
    parser.add_argument("--catalog-csv", type=Path, default=DEFAULT_CATALOG_CSV)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summary = run_migration(
        app_db_path=args.app_db,
        auth_db_path=args.auth_db,
        gallery_dir=args.gallery,
        products_root=args.products,
        catalog_csv=args.catalog_csv,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
