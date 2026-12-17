import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from enroll import (
    EnrollError,
    add_image_bytes,
    create_sku,
    delete_image,
    delete_sku,
    list_sku_images,
    move_sku,
    sanitize_filename,
    sanitize_sku_id,
)


def _jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (40, 80)) -> bytes:
    from io import BytesIO

    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


class CatalogEnrollTests(unittest.TestCase):
    def test_sanitize_sku_and_filename(self) -> None:
        self.assertEqual(sanitize_sku_id("Ramy Orange 1.25L"), "ramy_orange_1.25l")
        self.assertEqual(sanitize_filename("My Photo.PNG"), "My_Photo.png")
        with self.assertRaises(EnrollError):
            sanitize_sku_id("...")

    def test_create_add_delete_and_move(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            created = create_sku(root, "Ramy Orange", "bottle")
            self.assertEqual(created["sku_id"], "ramy_orange")
            self.assertTrue((root / "bottle" / "ramy_orange").is_dir())

            first = add_image_bytes(root, "ramy_orange", "bottle", "front.jpg", _jpeg_bytes((10, 20, 30)))
            self.assertFalse(first["already_existed"])
            self.assertEqual(first["filename"], "front.jpg")

            dup = add_image_bytes(root, "ramy_orange", "bottle", "front-copy.jpg", _jpeg_bytes((10, 20, 30)))
            self.assertTrue(dup["already_existed"])
            self.assertEqual(dup["filename"], "front.jpg")

            second = add_image_bytes(root, "ramy_orange", "bottle", "side.jpg", _jpeg_bytes((200, 10, 10)))
            self.assertEqual(len(list_sku_images(root / "bottle" / "ramy_orange")), 2)

            moved = move_sku(root, "ramy_orange", "bottle", new_sku_id="ramy_orange_125l", new_packaging_type="carton")
            self.assertTrue(moved["moved"])
            self.assertFalse((root / "bottle" / "ramy_orange").exists())
            self.assertEqual(len(list_sku_images(root / "carton" / "ramy_orange_125l")), 2)
            self.assertTrue(moved["path_map"])

            deleted = delete_image(root, "ramy_orange_125l", "carton", "side.jpg")
            self.assertTrue(deleted["deleted"])
            self.assertEqual(deleted["n_images"], 1)

            with self.assertRaises(EnrollError):
                delete_sku(root, "ramy_orange_125l", "carton", force=False)

            gone = delete_sku(root, "ramy_orange_125l", "carton", force=True)
            self.assertTrue(gone["deleted"])
            self.assertFalse((root / "carton" / "ramy_orange_125l").exists())

    def test_rejects_non_image_bytes(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_sku(root, "x", "can")
            with self.assertRaises(EnrollError):
                add_image_bytes(root, "x", "can", "nope.jpg", b"not-an-image")

    def test_create_duplicate_sku_fails(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_sku(root, "same", "bottle")
            with self.assertRaises(EnrollError):
                create_sku(root, "same", "bottle")


class SkuMetadataAndCsvTests(unittest.TestCase):
    def test_metadata_reviewed_migration_and_bulk_swap(self) -> None:
        import sqlite3
        from db import AppDB

        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            # Simulate a pre-upgrade skus table without metadata_reviewed
            conn = sqlite3.connect(db_path)
            conn.execute(
                """
                CREATE TABLE skus (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sku_id TEXT NOT NULL,
                    packaging_type TEXT NOT NULL,
                    external_id TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    brand TEXT, line TEXT, volume_ml INTEGER, flavor TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    UNIQUE(sku_id, packaging_type)
                )
                """
            )
            conn.execute(
                """
                INSERT INTO skus (sku_id, packaging_type, external_id, display_name, created_at, updated_at)
                VALUES ('ramy_orange_125l', 'bottle', 'ext_a', 'Ramy Orange 1.25L', '2026-01-01', '2026-01-01'),
                       ('ramy_citron_125l', 'bottle', 'ext_b', 'Ramy Citron 1.25L', '2026-01-01', '2026-01-01')
                """
            )
            conn.commit()
            conn.close()

            db = AppDB(db_path)
            try:
                db.ensure_initialized()
                rows = db.list_skus()
                self.assertEqual(len(rows), 2)
                self.assertTrue(all(r["metadata_reviewed"] is False for r in rows))

                # Dry-run swap external_ids A <-> B + update designation
                swap_payload = [
                    {
                        "sku_id": "ramy_orange_125l",
                        "packaging_type": "bottle",
                        "external_id": "ext_b",
                        "display_name": "Ramy Orange 1.25L PET",
                    },
                    {
                        "sku_id": "ramy_citron_125l",
                        "packaging_type": "bottle",
                        "external_id": "ext_a",
                        "display_name": "Ramy Citron 1.25L PET",
                    },
                ]
                v_before = db.get_gallery_version()
                preview = db.bulk_update_sku_metadata(swap_payload, dry_run=True)
                self.assertTrue(preview["ok"])
                self.assertEqual(preview["updated"], 2)
                self.assertEqual(db.get_gallery_version(), v_before)
                # Confirm dry-run wrote nothing
                self.assertEqual(db.get_sku("ramy_orange_125l", "bottle")["external_id"], "ext_a")

                # Duplicate external_id fails cleanly with zero writes
                dup_res = db.bulk_update_sku_metadata(
                    [
                        {
                            "sku_id": "ramy_orange_125l",
                            "packaging_type": "bottle",
                            "external_id": "ext_b",
                            "display_name": "Dup Test",
                        }
                    ],
                    dry_run=False,
                )
                self.assertFalse(dup_res["ok"])
                self.assertTrue(dup_res["errors"])
                self.assertEqual(db.get_sku("ramy_orange_125l", "bottle")["external_id"], "ext_a")

                # Commit valid swap
                applied = db.bulk_update_sku_metadata(swap_payload, dry_run=False)
                self.assertTrue(applied["ok"])
                self.assertEqual(applied["updated"], 2)
                self.assertGreater(db.get_gallery_version(), v_before)
                orange = db.get_sku("ramy_orange_125l", "bottle")
                citron = db.get_sku("ramy_citron_125l", "bottle")
                self.assertEqual(orange["external_id"], "ext_b")
                self.assertEqual(orange["display_name"], "Ramy Orange 1.25L PET")
                self.assertTrue(orange["metadata_reviewed"])
                self.assertEqual(citron["external_id"], "ext_a")
                self.assertTrue(citron["metadata_reviewed"])
            finally:
                db.close()

    def test_csv_export_import_and_dashboard_overview_endpoints(self) -> None:
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        import catalog
        import dashboard
        from db import AppDB

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            gallery_root = root / "single_products"
            create_sku(gallery_root, "ifri_orange_125l", "bottle")
            add_image_bytes(gallery_root, "ifri_orange_125l", "bottle", "a.jpg", _jpeg_bytes((20, 120, 40)))
            db = AppDB(root / "app.db")
            db.ensure_initialized()

            api = FastAPI()
            api.state.db = db
            api.state.pipeline = None
            api.include_router(catalog.router)
            api.include_router(dashboard.router)

            try:
                with (
                    patch.object(catalog, "GALLERY_ROOT", gallery_root),
                    patch.object(dashboard, "GALLERY_ROOT", gallery_root),
                    patch.object(dashboard, "EVAL_ROOT", root / "eval"),
                    patch.object(dashboard, "GALLERY_DIR", root / "gallery"),
                ):
                    client = TestClient(api)

                    # 1) Create SKU using designation only (folder slug auto-derived)
                    r_create = client.post(
                        "/api/catalog/skus",
                        json={
                            "packaging_type": "can",
                            "display_name": "Hamoud Selecto 33cl",
                            "external_id": "6130001112223",
                        },
                    )
                    self.assertEqual(r_create.status_code, 200, r_create.text)
                    created = r_create.json()
                    self.assertEqual(created["sku_id"], "hamoud_selecto_33cl")
                    self.assertEqual(created["display_name"], "Hamoud Selecto 33cl")
                    self.assertEqual(created["external_id"], "6130001112223")
                    self.assertTrue(created["metadata_reviewed"])

                    # 2) Dashboard overview exposes display_name, external_id, and unreviewed flag
                    r_ov = client.get("/api/dashboard/overview")
                    self.assertEqual(r_ov.status_code, 200)
                    ov = r_ov.json()
                    self.assertEqual(ov["kpis"]["unreviewed_metadata"], 1)
                    by_key = {(s["packaging_type"], s["sku_id"]): s for s in ov["skus"]}
                    self.assertIn("unreviewed", by_key[("bottle", "ifri_orange_125l")]["flags"])
                    self.assertNotIn("unreviewed", by_key[("can", "hamoud_selecto_33cl")]["flags"])

                    # 3) Export CSV
                    r_exp = client.get("/api/catalog/metadata/export-csv")
                    self.assertEqual(r_exp.status_code, 200)
                    csv_text = r_exp.content.decode("utf-8-sig")
                    self.assertIn("sku_id,packaging_type,external_id,display_name,metadata_reviewed", csv_text)
                    self.assertIn("ifri_orange_125l,bottle", csv_text)
                    self.assertIn("6130001112223", csv_text)

                    # 4) Import semicolon-delimited CSV with 'designation' alias (dry_run + apply)
                    import_csv = (
                        "sku_id;packaging_type;external_id;designation\n"
                        "ifri_orange_125l;bottle;6130999888777;Ifri Gazouz Orange 1.25L\n"
                    ).encode("utf-8")
                    r_dry = client.post(
                        "/api/catalog/metadata/import-csv?dry_run=true",
                        files={"file": ("meta.csv", import_csv, "text/csv")},
                    )
                    self.assertEqual(r_dry.status_code, 200, r_dry.text)
                    self.assertTrue(r_dry.json()["ok"])
                    self.assertEqual(r_dry.json()["updated"], 1)

                    r_apply = client.post(
                        "/api/catalog/metadata/import-csv?dry_run=false",
                        files={"file": ("meta.csv", import_csv, "text/csv")},
                    )
                    self.assertEqual(r_apply.status_code, 200, r_apply.text)
                    self.assertTrue(r_apply.json()["ok"])
                    self.assertEqual(r_apply.json()["updated"], 1)

                    updated = db.get_sku("ifri_orange_125l", "bottle")
                    self.assertEqual(updated["external_id"], "6130999888777")
                    self.assertEqual(updated["display_name"], "Ifri Gazouz Orange 1.25L")
                    self.assertTrue(updated["metadata_reviewed"])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
