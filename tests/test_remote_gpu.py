"""Tests for the split VPS + RunPod GPU deployment architecture."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import faiss
import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import gpu_worker
from embed_gallery import write_outputs
from perf_log import PerfLogger, format_perf_line, summarize_perf
from pipeline import PipelineConfig, ShelfPipeline
from recognize import l2_normalize
from remote_gpu import RemoteGpuClient, RemoteGpuError


def _jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (120, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _unit_vec(index: int, dim: int = 8) -> np.ndarray:
    vec = np.zeros((dim,), dtype=np.float32)
    vec[index] = 1.0
    return l2_normalize(vec)


class _FakeGpuEngine:
    """In-memory stand-in for GpuEngine so tests run without loading weights."""

    def __init__(self, dim: int = 8) -> None:
        self.device = "cuda"
        self.gpu_name = "Fake-RTX-4000-Ada"
        self.yolo_weights = "runs/sku110k_s/weights/best.pt"
        self.model_id = "runs/dinov3_ft"
        self.canvas_w = 224
        self.canvas_h = 640
        self.embedding_dim = dim

    def detect_and_embed(self, image_bytes: bytes) -> dict:
        im = Image.open(io.BytesIO(image_bytes))
        w, h = im.size
        vectors = np.stack([_unit_vec(0, self.embedding_dim), _unit_vec(3, self.embedding_dim)])
        return {
            "width": w,
            "height": h,
            "model_id": self.model_id,
            "canvas": {"width": self.canvas_w, "height": self.canvas_h},
            "embedding_dim": self.embedding_dim,
            "detections": [
                {"id": 0, "det_conf": 0.92, "box": [5, 10, 55, 110]},
                {"id": 1, "det_conf": 0.81, "box": [60, 10, 115, 110]},
            ],
            "embeddings_b64": gpu_worker.encode_vectors_b64(vectors),
            "timings_ms": {"detect": 12.3, "embed": 8.4},
        }

    def embed_bytes_list(self, payloads: list[bytes]) -> dict:
        vectors = np.stack([_unit_vec(0, self.embedding_dim) for _ in payloads])
        return {
            "model_id": self.model_id,
            "canvas": {"width": self.canvas_w, "height": self.canvas_h},
            "count": len(payloads),
            "embedding_dim": self.embedding_dim,
            "embeddings_b64": gpu_worker.encode_vectors_b64(vectors),
            "embed_ms": 4.2,
        }


class GpuWorkerApiTests(unittest.TestCase):
    def test_health_and_api_key_auth(self) -> None:
        fake = _FakeGpuEngine(dim=8)
        with (
            patch.object(gpu_worker, "engine", fake),
            patch.dict(os.environ, {"GPU_API_KEY": "super-secret-demo-key"}, clear=False),
        ):
            client = TestClient(gpu_worker.app)

            r_health = client.get("/health")
            self.assertEqual(r_health.status_code, 200)
            body = r_health.json()
            self.assertEqual(body["status"], "ok")
            self.assertEqual(body["model_id"], "runs/dinov3_ft")
            self.assertEqual(body["canvas"], {"width": 224, "height": 640})

            img = _jpeg_bytes((20, 40, 80))

            # Missing key -> 401
            r_no_key = client.post(
                "/detect-and-embed",
                files={"file": ("shelf.jpg", img, "image/jpeg")},
            )
            self.assertEqual(r_no_key.status_code, 401)

            # Wrong key -> 401
            r_bad_key = client.post(
                "/embed",
                headers={"X-API-Key": "wrong-key"},
                files={"files": ("a.jpg", img, "image/jpeg")},
            )
            self.assertEqual(r_bad_key.status_code, 401)

            # Correct key -> 200
            r_ok = client.post(
                "/detect-and-embed",
                headers={"X-API-Key": "super-secret-demo-key"},
                files={"file": ("shelf.jpg", img, "image/jpeg")},
            )
            self.assertEqual(r_ok.status_code, 200)
            data = r_ok.json()
            self.assertEqual(len(data["detections"]), 2)
            self.assertEqual(data["embedding_dim"], 8)

            r_embed = client.post(
                "/embed",
                headers={"X-API-Key": "super-secret-demo-key"},
                files=[
                    ("files", ("a.jpg", img, "image/jpeg")),
                    ("files", ("b.jpg", img, "image/jpeg")),
                ],
            )
            self.assertEqual(r_embed.status_code, 200)
            self.assertEqual(r_embed.json()["count"], 2)


class RemotePipelineTests(unittest.TestCase):
    def _build_temp_gallery(self, gallery_dir: Path, dim: int = 8) -> None:
        vectors = np.stack([_unit_vec(0, dim), _unit_vec(1, dim)])
        records = [
            {
                "sku_id": "ramy_orange_1l",
                "packaging_type": "bottle",
                "image_path": "data/single_products/bottle/ramy_orange_1l/01.jpg",
            },
            {
                "sku_id": "ramy_mango_1l",
                "packaging_type": "carton",
                "image_path": "data/single_products/carton/ramy_mango_1l/01.jpg",
            },
        ]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        write_outputs(gallery_dir, index, records, vectors, "runs/dinov3_ft", 224, 640)

    def _make_mock_transport(self, fake: _FakeGpuEngine, api_key: str) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(
                    200,
                    json={
                        "status": "ok",
                        "device": fake.device,
                        "gpu": fake.gpu_name,
                        "model_id": fake.model_id,
                        "canvas": {"width": fake.canvas_w, "height": fake.canvas_h},
                    },
                )
            if request.headers.get("X-API-Key") != api_key:
                return httpx.Response(401, json={"detail": "Invalid or missing X-API-Key."})
            if request.url.path == "/detect-and-embed":
                return httpx.Response(200, json=fake.detect_and_embed(_jpeg_bytes((10, 20, 30))))
            if request.url.path == "/embed":
                return httpx.Response(200, json=fake.embed_bytes_list([b"x"]))
            return httpx.Response(404)

        return httpx.MockTransport(handler)

    def test_remote_analyze_search_add_and_health(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            gallery_dir = tmp_path / "gallery"
            results_dir = tmp_path / "results"
            self._build_temp_gallery(gallery_dir, dim=8)

            fake = _FakeGpuEngine(dim=8)
            remote = RemoteGpuClient(
                base_url="https://fake-pod-8000.proxy.runpod.net",
                api_key="test-key",
                transport=self._make_mock_transport(fake, "test-key"),
            )
            cfg = PipelineConfig(gallery_dir=gallery_dir, results_root=results_dir)
            pipe = ShelfPipeline(cfg, remote_client=remote)
            try:
                self.assertEqual(pipe.mode, "remote")
                self.assertIsNone(pipe.detector)
                self.assertIsNone(pipe.embedder)

                # Health + gallery compatibility
                health = pipe.check_gpu_health()
                self.assertEqual(health["status"], "ok")
                self.assertTrue(health["gallery_compatible"])

                # Analyze shelf photo: det 0 matches vec[0] -> ramy_orange_1l; det 1 vec[3] -> unknown
                result = pipe.analyze(_jpeg_bytes((30, 60, 90)))
                self.assertEqual(result["summary"]["total_detections"], 2)
                self.assertEqual(result["summary"]["recognized"], 1)
                self.assertEqual(result["summary"]["unknown"], 1)
                self.assertEqual(result["detections"][0]["sku_id"], "ramy_orange_1l")
                self.assertEqual(result["detections"][0]["packaging"], "bottle")
                self.assertEqual(result["detections"][1]["status"], "unknown")

                # Detailed per-stage timings present (remote GPU + VPS stages)
                t = result["timings_ms"]
                for key in (
                    "decode",
                    "gpu_rpc_total",
                    "network",
                    "detect",
                    "gpu_crop",
                    "embed",
                    "crop_write",
                    "faiss_match",
                    "render_write",
                    "pipeline_total",
                    "recognize",
                    "total",
                ):
                    self.assertIn(key, t, f"Missing timing key: {key}")

                req_dir = results_dir / result["request_id"]
                self.assertTrue((req_dir / "plain.jpg").is_file())
                self.assertTrue((req_dir / "annotated.jpg").is_file())
                self.assertEqual(len(list((req_dir / "crops").glob("*.jpg"))), 2)

                # Visual search
                sim = pipe.search_similar(Image.new("RGB", (64, 64), (10, 20, 30)))
                self.assertEqual(sim["skus"][0]["sku_id"], "ramy_orange_1l")
                self.assertIn("faiss_search", sim["timings_ms"])
                self.assertIn("network", sim["timings_ms"])

                # Add gallery image -> updates FAISS & persists metadata on VPS
                add_t = pipe.add_gallery_images(
                    [
                        {
                            "sku_id": "ramy_orange_1l",
                            "packaging_type": "bottle",
                            "image_path": "data/single_products/bottle/ramy_orange_1l/02.jpg",
                        }
                    ],
                    [Image.new("RGB", (64, 64), (15, 25, 35))],
                )
                self.assertEqual(pipe.index.ntotal, 3)
                self.assertIn("persist_index", add_t)
                self.assertIn("network", add_t)
            finally:
                pipe.close()

    def test_remote_offline_raises_remote_gpu_error(self) -> None:
        def failing_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused")

        client = RemoteGpuClient(
            base_url="https://stopped-pod-8000.proxy.runpod.net",
            api_key="test-key",
            transport=httpx.MockTransport(failing_handler),
        )
        try:
            with self.assertRaises(RemoteGpuError) as ctx:
                client.detect_and_embed(_jpeg_bytes((1, 2, 3)))
            self.assertEqual(ctx.exception.status_code, 503)
        finally:
            client.close()


class PerfLoggerTests(unittest.TestCase):
    def test_record_read_and_summarize(self) -> None:
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "logs" / "perf.jsonl"
            pl = PerfLogger(log_path)
            pl.record(
                {
                    "endpoint": "analyze",
                    "request_id": "req_1",
                    "mode": "remote",
                    "status": "ok",
                    "upload_bytes": 1_500_000,
                    "image_size": [2000, 1500],
                    "n_detections": 20,
                    "recognized": 18,
                    "unknown": 2,
                    "timings_ms": {
                        "upload_read": 50.0,
                        "network": 200.0,
                        "detect": 100.0,
                        "embed": 150.0,
                        "faiss_match": 10.0,
                        "request_total": 600.0,
                    },
                }
            )
            pl.record(
                {
                    "endpoint": "analyze",
                    "request_id": "req_2",
                    "mode": "remote",
                    "status": "ok",
                    "timings_ms": {
                        "upload_read": 100.0,
                        "network": 400.0,
                        "detect": 120.0,
                        "embed": 250.0,
                        "faiss_match": 14.0,
                        "request_total": 1000.0,
                    },
                }
            )
            pl.record(
                {
                    "endpoint": "catalog_search",
                    "mode": "remote",
                    "status": "error",
                    "http_status": 503,
                    "timings_ms": {"request_total": 30.0},
                }
            )

            all_rows = pl.read_recent(limit=10)
            self.assertEqual(len(all_rows), 3)
            analyze_rows = pl.read_recent(limit=10, endpoint="analyze")
            self.assertEqual(len(analyze_rows), 2)

            summary = summarize_perf(analyze_rows)
            self.assertEqual(summary["total_requests"], 2)
            self.assertEqual(summary["ok"], 2)
            self.assertEqual(summary["errors"], 0)
            self.assertEqual(summary["stages"]["request_total"]["avg_ms"], 800.0)
            self.assertEqual(summary["stages"]["network"]["max_ms"], 400.0)

            line = format_perf_line(analyze_rows[0])
            self.assertIn("PERF analyze", line)
            self.assertIn("network=200ms", line)
            self.assertIn("faiss_match=10ms", line)


class VpsImportIsolationTests(unittest.TestCase):
    def test_vps_modules_import_without_torch_or_ultralytics(self) -> None:
        """Verify VPS imports succeed even when GPU packages are not installed."""
        code = """
import sys

BLOCKED = {"torch", "torchvision", "ultralytics", "transformers", "open_clip", "tqdm"}

class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"Blocked GPU package: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())

import remote_gpu
import embed_gallery
import recognize
import pipeline
import catalog
import dashboard
import app

print("OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
