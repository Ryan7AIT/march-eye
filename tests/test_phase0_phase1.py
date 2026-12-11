"""Tests for Phase 0 & Phase 1: SQLite WAL AppDB, Storage (local/s3/cold-storage),
immutable snapshots, lock-free remote concurrency, on-demand cropping, and unified enrollment.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import faiss
import httpx
import numpy as np
from PIL import Image

import gpu_worker
from db import AppDB, DbError
from embed_gallery import write_outputs
from migrate_to_db import run_migration
from pipeline import PipelineConfig, ShelfPipeline
from recognize import l2_normalize
from remote_gpu import RemoteGpuClient
from storage import (
    HttpColdStorage,
    LocalStorage,
    OnDemandCropper,
    S3Storage,
    StorageError,
    create_storage_from_env,
)


def _jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (120, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _unit_vec(index: int, dim: int = 8) -> np.ndarray:
    vec = np.zeros((dim,), dtype=np.float32)
    vec[index] = 1.0
    return l2_normalize(vec)


class AppDbAndMigrationTests(unittest.TestCase):
    def test_clean_sku_table_external_id_editing_and_idempotent_migration(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            gallery_dir = root / "gallery"
            products_dir = root / "single_products"
            img_path = products_dir / "bottle" / "ramy_125l_annans" / "01.jpg"
            img_path.parent.mkdir(parents=True, exist_ok=True)
            img_path.write_bytes(_jpeg_bytes((20, 40, 60)))

            vectors = np.stack([_unit_vec(0, 8)])
            records = [
                {
                    "sku_id": "ramy_125l_annans",
                    "packaging_type": "bottle",
                    "image_path": img_path.as_posix(),
                }
            ]
            index = faiss.IndexFlatIP(8)
            index.add(vectors)
            write_outputs(gallery_dir, index, records, vectors, "runs/dinov3_sampler", 224, 640)

            app_db_path = root / "app.db"
            res1 = run_migration(
                app_db_path=app_db_path,
                auth_db_path=root / "missing_auth.db",
                gallery_dir=gallery_dir,
                products_root=products_dir,
                catalog_csv=root / "missing.csv",
            )
            self.assertEqual(res1["gallery"]["indexed_vectors"], 1)
            self.assertEqual(res1["gallery"]["skus_total"], 1)

            # Re-running migration is idempotent (no duplicate SKUs or vectors).
            res2 = run_migration(
                app_db_path=app_db_path,
                auth_db_path=root / "missing_auth.db",
                gallery_dir=gallery_dir,
                products_root=products_dir,
                catalog_csv=root / "missing.csv",
            )
            self.assertEqual(res2["gallery"]["indexed_vectors"], 1)
            self.assertEqual(res2["gallery"]["skus_total"], 1)

            db = AppDB(app_db_path)
            try:
                sku = db.get_sku("ramy_125l_annans", "bottle")
                self.assertIsNotNone(sku)
                # Normalized auto-generated external_id fixes typo 'annans' -> 'ananas'.
                self.assertIn("ananas", sku["external_id"])
                self.assertIn("1250ml", sku["external_id"])

                # Admin edits external_id (barcode/partner ID) and display_name later.
                updated = db.update_sku_metadata(
                    "ramy_125l_annans",
                    "bottle",
                    external_id="EAN-6130001234567",
                    display_name="Ramy Ananas 1.25L Bottle",
                )
                self.assertEqual(updated["external_id"], "EAN-6130001234567")
                self.assertEqual(updated["display_name"], "Ramy Ananas 1.25L Bottle")

                # Duplicate external_id is rejected cleanly.
                db.ensure_sku("ramy_2l_orange", "bottle")
                with self.assertRaises(DbError):
                    db.update_sku_metadata("ramy_2l_orange", "bottle", external_id="EAN-6130001234567")
            finally:
                db.close()


class StorageBackendsTests(unittest.TestCase):
    def test_local_storage_atomic_and_path_traversal_blocked(self) -> None:
        with TemporaryDirectory() as tmp:
            store = LocalStorage(Path(tmp) / "scans", max_mb=0.001)
            key = store.put_bytes("scans/2026/12/a.jpg", _jpeg_bytes((10, 20, 30)))
            self.assertEqual(key, "scans/2026/12/a.jpg")
            self.assertTrue(store.exists(key))
            self.assertTrue(len(store.get_bytes(key)) > 0)

            with self.assertRaises(StorageError):
                store.put_bytes("../escape.jpg", b"nope")
            with self.assertRaises(StorageError):
                store.get_bytes("scans/../../secret.txt")

    def test_s3_storage_and_presigned_url_with_mock_client(self) -> None:
        objects: dict[str, bytes] = {}

        class _FakeBody:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def read(self) -> bytes:
                return self._data

        class _FakeBoto:
            def put_object(self, Bucket, Key, Body, ContentType):
                objects[f"{Bucket}/{Key}"] = Body

            def get_object(self, Bucket, Key):
                return {"Body": _FakeBody(objects[f"{Bucket}/{Key}"])}

            def head_object(self, Bucket, Key):
                if f"{Bucket}/{Key}" not in objects:
                    raise KeyError("missing")

            def delete_object(self, Bucket, Key):
                objects.pop(f"{Bucket}/{Key}", None)

            def generate_presigned_url(self, _op, Params, ExpiresIn):
                return f"https://r2.example/{Params['Bucket']}/{Params['Key']}?exp={ExpiresIn}"

        s3 = S3Storage(bucket="shelf-prod", prefix="v2", client=_FakeBoto())
        s3.put_bytes("scans/2026/12/s1.jpg", b"abc123")
        self.assertTrue(s3.exists("scans/2026/12/s1.jpg"))
        self.assertEqual(s3.get_bytes("scans/2026/12/s1.jpg"), b"abc123")
        url = s3.presigned_get_url("scans/2026/12/s1.jpg", expires_s=120)
        self.assertIn("v2/scans/2026/12/s1.jpg", url)
        self.assertTrue(s3.delete("scans/2026/12/s1.jpg"))
        self.assertFalse(s3.exists("scans/2026/12/s1.jpg"))

    def test_cold_storage_mount_and_http_modes(self) -> None:
        with TemporaryDirectory() as tmp:
            # 1) cold-storage mounted share via factory env vars
            mount_dir = Path(tmp) / "mnt-cold-storage"
            with patch.dict(
                os.environ,
                {"STORAGE_BACKEND": "cold-storage", "COLD_STORAGE_PATH": str(mount_dir)},
                clear=False,
            ):
                cs = create_storage_from_env()
                self.assertEqual(cs.backend_name, "cold-storage")
                cs.put_bytes("scans/2026/12/cold1.jpg", b"hello-cold")
                self.assertEqual(cs.get_bytes("scans/2026/12/cold1.jpg"), b"hello-cold")

            # 2) cold-storage over HTTP/WebDAV
            bucket: dict[str, bytes] = {}

            def handler(req: httpx.Request) -> httpx.Response:
                if req.headers.get("X-API-Key") != "cold-secret":
                    return httpx.Response(401)
                path = req.url.path
                if req.method == "PUT":
                    bucket[path] = req.content
                    return httpx.Response(201)
                if req.method == "GET":
                    if path not in bucket:
                        return httpx.Response(404)
                    return httpx.Response(200, content=bucket[path])
                if req.method == "HEAD":
                    return httpx.Response(200 if path in bucket else 404)
                if req.method == "DELETE":
                    bucket.pop(path, None)
                    return httpx.Response(204)
                return httpx.Response(405)

            http_cs = HttpColdStorage(
                base_url="http://cold-storage.local",
                api_key="cold-secret",
                prefix="shelf",
                transport=httpx.MockTransport(handler),
            )
            try:
                http_cs.put_bytes("scans/2026/12/c2.jpg", b"cold-bytes")
                self.assertTrue(http_cs.exists("scans/2026/12/c2.jpg"))
                self.assertEqual(http_cs.get_bytes("scans/2026/12/c2.jpg"), b"cold-bytes")
                self.assertTrue(http_cs.delete("scans/2026/12/c2.jpg"))
                self.assertFalse(http_cs.exists("scans/2026/12/c2.jpg"))
            finally:
                http_cs.close()

            # 3) cold-storage over HTTPS POST returning a photo URL
            uploaded: dict[str, bytes] = {}

            def post_handler(req: httpx.Request) -> httpx.Response:
                if req.method == "POST" and req.url.path == "/upload":
                    uploaded["/photos/abc123.jpg"] = b"stored-jpeg-bytes"
                    return httpx.Response(
                        200,
                        json={"url": "https://cold-storage.company.local/photos/abc123.jpg"},
                    )
                if req.method == "GET" and req.url.path == "/photos/abc123.jpg":
                    return httpx.Response(200, content=uploaded["/photos/abc123.jpg"])
                return httpx.Response(404)

            post_cs = HttpColdStorage(
                base_url="https://cold-storage.company.local",
                upload_method="POST",
                upload_path="/upload",
                transport=httpx.MockTransport(post_handler),
            )
            try:
                stored_url = post_cs.put_bytes("scans/2026/12/s1.jpg", b"stored-jpeg-bytes")
                self.assertEqual(stored_url, "https://cold-storage.company.local/photos/abc123.jpg")
                self.assertEqual(post_cs.get_bytes(stored_url), b"stored-jpeg-bytes")
                self.assertEqual(post_cs.presigned_get_url(stored_url), stored_url)
            finally:
                post_cs.close()

    def test_env_loader_reads_dotenv_without_overriding_os_env(self) -> None:
        from env_loader import load_dotenv

        with TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "# comment\nSTORAGE_BACKEND=cold-storage\nEXISTING_VAR=from_file\nQUOTED='hello world'\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"EXISTING_VAR": "from_os"}, clear=False):
                os.environ.pop("STORAGE_BACKEND", None)
                os.environ.pop("QUOTED", None)
                self.assertTrue(load_dotenv(env_path))
                self.assertEqual(os.environ.get("STORAGE_BACKEND"), "cold-storage")
                self.assertEqual(os.environ.get("EXISTING_VAR"), "from_os")
                self.assertEqual(os.environ.get("QUOTED"), "hello world")

    def test_on_demand_cropper_caches_original_image_fetch(self) -> None:
        with TemporaryDirectory() as tmp:
            store = LocalStorage(Path(tmp) / "scans")
            store.put_bytes("scans/2026/12/s1.jpg", _jpeg_bytes((200, 100, 50), size=(200, 300)))
            fetches = 0
            orig_get = store.get_bytes

            def counting_get(key: str) -> bytes:
                nonlocal fetches
                fetches += 1
                return orig_get(key)

            store.get_bytes = counting_get  # type: ignore[method-assign]
            cropper = OnDemandCropper(max_cached_images=4)
            for i in range(10):
                crop = cropper.slice_crop_jpeg(store, "scans/2026/12/s1.jpg", [10 + i, 20, 80 + i, 120])
                self.assertTrue(len(crop) > 100)
            # 10 crop requests must fetch the original from storage only ONCE!
            self.assertEqual(fetches, 1)


class LockFreePipelineAndMultiWorkerTests(unittest.TestCase):
    def _make_remote(self, *, delay_s: float = 0.0, fail_embed: bool = False) -> RemoteGpuClient:
        def handler(request: httpx.Request) -> httpx.Response:
            if delay_s > 0:
                time.sleep(delay_s)
            if request.url.path == "/detect-and-embed":
                vecs = np.stack([_unit_vec(0, 8), _unit_vec(5, 8)])
                return httpx.Response(
                    200,
                    json={
                        "width": 120,
                        "height": 160,
                        "model_id": "runs/dinov3_sampler",
                        "canvas": {"width": 224, "height": 640},
                        "embedding_dim": 8,
                        "detections": [
                            {"id": 0, "det_conf": 0.93, "box": [10, 10, 50, 100]},
                            {"id": 1, "det_conf": 0.85, "box": [60, 10, 110, 100]},
                        ],
                        "embeddings_b64": gpu_worker.encode_vectors_b64(vecs),
                        "timings_ms": {"detect": 10.0, "embed": 8.0},
                    },
                )
            if request.url.path == "/embed":
                if fail_embed:
                    return httpx.Response(503, json={"detail": "GPU offline"})
                vecs = np.stack([_unit_vec(1, 8)])
                return httpx.Response(
                    200,
                    json={
                        "model_id": "runs/dinov3_sampler",
                        "canvas": {"width": 224, "height": 640},
                        "count": 1,
                        "embedding_dim": 8,
                        "embeddings_b64": gpu_worker.encode_vectors_b64(vecs),
                        "embed_ms": 5.0,
                    },
                )
            return httpx.Response(404)

        return RemoteGpuClient(
            base_url="https://fake-pod.runpod.net",
            api_key="k",
            transport=httpx.MockTransport(handler),
        )

    def test_concurrent_remote_analyzes_do_not_serialize_and_save_single_original(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = AppDB(root / "app.db")
            db.ensure_initialized()
            db.set_gallery_meta(model_id="runs/dinov3_sampler", canvas_w=224, canvas_h=640, embedding_dim=8)
            db.upsert_gallery_images(
                [
                    {
                        "sku_id": "ramy_125l_orange",
                        "packaging_type": "bottle",
                        "image_path": "data/single_products/bottle/ramy_125l_orange/01.jpg",
                    }
                ],
                np.stack([_unit_vec(0, 8)]),
            )
            storage = LocalStorage(root / "scans")
            remote = self._make_remote(delay_s=0.20)
            pipe = ShelfPipeline(PipelineConfig(), remote_client=remote, db=db, storage=storage)
            try:
                results: list[dict] = []
                errors: list[Exception] = []

                def worker():
                    try:
                        results.append(pipe.analyze(_jpeg_bytes((30, 40, 50)), client_name="partner-api"))
                    except Exception as exc:
                        errors.append(exc)

                t0 = time.perf_counter()
                t1 = threading.Thread(target=worker)
                t2 = threading.Thread(target=worker)
                t1.start()
                t2.start()
                t1.join()
                t2.join()
                elapsed = time.perf_counter() - t0

                self.assertEqual(errors, [])
                self.assertEqual(len(results), 2)
                # Two 200ms remote calls ran concurrently (< 0.36s instead of >= 0.40s serialized).
                self.assertLess(elapsed, 0.37)

                # Only 1 original image stored per scan (2 total files, ZERO crop JPEGs on disk).
                stored_files = list((root / "scans").rglob("*.*"))
                self.assertEqual(len(stored_files), 2)

                # Scan history recorded in SQLite with detections and on-demand crop URLs.
                scan = db.get_scan(results[0]["request_id"])
                self.assertIsNotNone(scan)
                self.assertEqual(scan["client_name"], "partner-api")
                self.assertEqual(len(scan["detections"]), 2)
                self.assertTrue(results[0]["detections"][0]["crop_url"].startswith("/api/scans/"))
                self.assertIsNotNone(results[0]["detections"][0]["external_id"])
            finally:
                pipe.close()
                db.close()

    def test_multi_worker_snapshot_reload_and_pending_reconciliation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db1 = AppDB(root / "app.db")
            db2 = AppDB(root / "app.db")
            db1.ensure_initialized()
            db1.set_gallery_meta(model_id="runs/dinov3_sampler", canvas_w=224, canvas_h=640, embedding_dim=8)
            db1.upsert_gallery_images(
                [
                    {
                        "sku_id": "sku_a",
                        "packaging_type": "bottle",
                        "image_path": str(root / "a.jpg"),
                    }
                ],
                np.stack([_unit_vec(0, 8)]),
            )

            p1 = ShelfPipeline(PipelineConfig(), remote_client=self._make_remote(), db=db1)
            p2 = ShelfPipeline(PipelineConfig(), remote_client=self._make_remote(), db=db2)
            try:
                self.assertEqual(p1.index.ntotal, 1)
                self.assertEqual(p2.index.ntotal, 1)

                # Worker 1 adds a new image -> Worker 2 auto-reloads on version bump!
                img_b = root / "b.jpg"
                img_b.write_bytes(_jpeg_bytes((10, 200, 10)))
                p1.add_gallery_images(
                    [{"sku_id": "sku_b", "packaging_type": "can", "image_path": str(img_b)}],
                    [Image.new("RGB", (40, 40), (10, 200, 10))],
                )
                self.assertEqual(p1.index.ntotal, 2)
                self.assertEqual(p2.index.ntotal, 2)
                self.assertEqual(p1.gallery_version, p2.gallery_version)

                # Simulate offline GPU queuing pending_embed, then reconciling when GPU recovers.
                img_c = root / "c.jpg"
                img_c.write_bytes(_jpeg_bytes((200, 200, 10)))
                p1.record_pending_gallery_images(
                    [{"sku_id": "sku_c", "packaging_type": "carton", "image_path": str(img_c)}]
                )
                self.assertEqual(len(db1.list_pending_gallery_images()), 1)

                reconciled = p1.reconcile_pending_embeddings()
                self.assertEqual(reconciled["indexed"], 1)
                self.assertEqual(len(db1.list_pending_gallery_images()), 0)
                self.assertEqual(p2.index.ntotal, 3)
            finally:
                p1.close()
                p2.close()
                db1.close()
                db2.close()


class EndToEndAppApiTests(unittest.TestCase):
    """End-to-end FastAPI tests: scoped API key analyze, scans/crops, save-crop live sync, path security."""

    def test_end_to_end_api_key_analyze_scans_on_demand_crop_and_security(self) -> None:
        from fastapi.testclient import TestClient

        import app as main_app_module
        import auth

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "app.db"
            gallery_root = root / "single_products"
            (gallery_root / "bottle" / "ramy_125l_orange").mkdir(parents=True, exist_ok=True)
            img0 = gallery_root / "bottle" / "ramy_125l_orange" / "01.jpg"
            img0.write_bytes(_jpeg_bytes((10, 20, 30)))

            app_db = AppDB(db_path)
            app_db.ensure_initialized()
            app_db.set_gallery_meta(model_id="runs/dinov3_sampler", canvas_w=224, canvas_h=640, embedding_dim=8)
            app_db.upsert_gallery_images(
                [
                    {
                        "sku_id": "ramy_125l_orange",
                        "packaging_type": "bottle",
                        "image_path": img0.as_posix(),
                    }
                ],
                np.stack([_unit_vec(0, 8)]),
            )

            auth_store = auth.AuthStore(db_path)
            auth_store.ensure_initialized()
            auth_store.create_user("admin", "AdminSecret!2026")
            api_key = auth_store.create_api_key("erp-backend", scope="analyze")["api_key"]

            storage = LocalStorage(root / "scans")
            cropper = OnDemandCropper()
            remote = LockFreePipelineAndMultiWorkerTests()._make_remote()
            pipe = ShelfPipeline(PipelineConfig(), remote_client=remote, db=app_db, storage=storage)

            old_state = {
                "db": getattr(main_app_module.app.state, "db", None),
                "storage": getattr(main_app_module.app.state, "storage", None),
                "cropper": getattr(main_app_module.app.state, "cropper", None),
                "pipeline": getattr(main_app_module.app.state, "pipeline", None),
                "auth_store": getattr(main_app_module.app.state, "auth_store", None),
            }
            main_app_module.app.state.db = app_db
            main_app_module.app.state.storage = storage
            main_app_module.app.state.cropper = cropper
            main_app_module.app.state.pipeline = pipe
            main_app_module.app.state.auth_store = auth_store

            try:
                with (
                    patch.object(main_app_module, "GALLERY_MEDIA_ROOT", gallery_root.resolve()),
                    patch("catalog.GALLERY_ROOT", gallery_root.resolve()),
                ):
                    client = TestClient(main_app_module.app)

                    # 1) External server-to-server call with scoped analyze API key
                    r_health = client.get("/api/health", headers={"Authorization": f"Bearer {api_key}"})
                    self.assertEqual(r_health.status_code, 200)
                    self.assertEqual(r_health.json()["storage"]["backend"], "local")

                    r_analyze = client.post(
                        "/api/analyze",
                        headers={"Authorization": f"Bearer {api_key}"},
                        files={"file": ("shelf.jpg", _jpeg_bytes((20, 40, 80)), "image/jpeg")},
                    )
                    self.assertEqual(r_analyze.status_code, 200, r_analyze.text)
                    body = r_analyze.json()
                    scan_id = body["request_id"]
                    self.assertEqual(body["summary"]["recognized"], 1)
                    self.assertEqual(body["summary"]["unknown"], 1)
                    self.assertTrue(body["detections"][0]["crop_url"].startswith(f"/api/scans/{scan_id}/crops/"))

                    # 2) Scoped key blocked from admin scan/catalog endpoints (403)
                    self.assertEqual(
                        client.get("/api/scans", headers={"Authorization": f"Bearer {api_key}"}).status_code,
                        403,
                    )
                    self.assertEqual(
                        client.get("/api/catalog/skus", headers={"Authorization": f"Bearer {api_key}"}).status_code,
                        403,
                    )

                    # 3) Admin signs in via session cookie and inspects persisted scan + on-demand crop
                    r_login = client.post(
                        "/api/auth/login",
                        json={"username": "admin", "password": "AdminSecret!2026"},
                    )
                    self.assertEqual(r_login.status_code, 200)

                    r_scans = client.get("/api/scans")
                    self.assertEqual(r_scans.status_code, 200)
                    self.assertEqual(r_scans.json()["stats"]["total_scans"], 1)
                    self.assertEqual(r_scans.json()["scans"][0]["client_name"], "erp-backend")

                    r_img = client.get(f"/api/scans/{scan_id}/image")
                    self.assertEqual(r_img.status_code, 200)
                    self.assertEqual(r_img.headers["content-type"], "image/jpeg")

                    r_crop = client.get(f"/api/scans/{scan_id}/crops/1")
                    self.assertEqual(r_crop.status_code, 200)
                    self.assertEqual(r_crop.headers["content-type"], "image/jpeg")

                    # 4) Admin saves unknown detection crop to gallery -> live index updated immediately!
                    r_save = client.post(
                        "/api/save-crop",
                        json={
                            "request_id": scan_id,
                            "det_id": 1,
                            "sku_id": "new_brand_1l_cola",
                            "packaging_type": "bottle",
                        },
                    )
                    self.assertEqual(r_save.status_code, 200, r_save.text)
                    self.assertTrue(r_save.json()["indexed"])
                    self.assertEqual(pipe.index.ntotal, 2)

                    # 5) Admin edits external_id & display_name via PATCH /api/catalog/skus/...
                    r_patch = client.patch(
                        "/api/catalog/skus/bottle/new_brand_1l_cola",
                        json={
                            "external_id": "BARCODE-99887766",
                            "display_name": "New Brand Cola 1L",
                        },
                    )
                    self.assertEqual(r_patch.status_code, 200, r_patch.text)
                    self.assertEqual(r_patch.json()["external_id"], "BARCODE-99887766")

                    # 6) Prefix-traversal check on /gallery-media returns 404
                    evil_sibling = root / "single_products_evil"
                    evil_sibling.mkdir(parents=True, exist_ok=True)
                    (evil_sibling / "secret.txt").write_text("top-secret", encoding="utf-8")
                    r_evil = client.get(f"/gallery-media/{(evil_sibling / 'secret.txt').as_posix()}")
                    self.assertEqual(r_evil.status_code, 404)

                    # 7) Oversized upload aborted with 413
                    with patch.object(main_app_module, "MAX_UPLOAD_BYTES", 100):
                        r_big = client.post(
                            "/api/analyze",
                            files={"file": ("big.jpg", b"x" * 200, "image/jpeg")},
                        )
                        self.assertEqual(r_big.status_code, 413)
            finally:
                pipe.close()
                auth_store.close()
                app_db.close()
                for k, v in old_state.items():
                    setattr(main_app_module.app.state, k, v)


class Phase1VpsImportIsolationTests(unittest.TestCase):
    def test_new_modules_import_without_gpu_or_optional_cloud_libs(self) -> None:
        code = """
import sys
BLOCKED = {"torch", "torchvision", "ultralytics", "transformers", "open_clip", "tqdm", "boto3", "paramiko"}
class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"Blocked package: {fullname}")
        return None
sys.meta_path.insert(0, _Blocker())
import upload_utils, db, storage, migrate_to_db, auth, pipeline, catalog, reports, app
print("OK")
"""
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
