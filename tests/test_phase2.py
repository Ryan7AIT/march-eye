"""Tests for Phase 2: configurable pod/serverless GPU client, drift guard, retries,
direct prototype scoring, nested-box IoA dedup, size-sibling tie-breaking,
EXIF normalization, enriched analyze contract, SQLite admin stats, and perf log rotation.
"""

from __future__ import annotations

import base64
import io
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import numpy as np
from PIL import Image

import gpu_worker
import rp_handler
from db import AppDB
from enroll import decode_image
from perf_log import PerfLogger
from pipeline import PipelineConfig, ShelfPipeline
from recognize import (
    build_prototype_matrix,
    build_sku_prototypes,
    decide_match,
    deduplicate_nested_boxes,
    l2_normalize,
    rank_skus_from_prototypes,
    resolve_size_sibling_ties,
)
from remote_gpu import (
    RemoteGpuClient,
    RemoteGpuError,
    ServerlessGpuClient,
    _prepare_serverless_image,
    create_gpu_client_from_env,
)
from sku_attributes import parse_sku_name
from storage import LocalStorage


def _jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (600, 800)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _unit_vec(index: int, dim: int = 8) -> np.ndarray:
    vec = np.zeros((dim,), dtype=np.float32)
    vec[index] = 1.0
    return l2_normalize(vec)


class RemoteGpuRetryDriftAndServerlessTests(unittest.TestCase):
    def test_pod_client_retries_transient_502_and_blocks_model_drift(self) -> None:
        calls = 0

        def handler(req: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(502, text="Bad Gateway")
            vecs = np.stack([_unit_vec(0, 8)])
            return httpx.Response(
                200,
                json={
                    "width": 600,
                    "height": 800,
                    "model_id": "runs/dinov3_sampler",
                    "canvas": {"width": 224, "height": 640},
                    "embedding_dim": 8,
                    "detections": [{"id": 0, "det_conf": 0.9, "box": [10, 10, 80, 180]}],
                    "embeddings_b64": gpu_worker.encode_vectors_b64(vecs),
                    "timings_ms": {"detect": 10.0, "embed": 5.0},
                },
            )

        client = RemoteGpuClient(
            base_url="https://pod.runpod.net",
            api_key="secret",
            max_retries=2,
            retry_backoff_s=0.0,
            transport=httpx.MockTransport(handler),
        )
        try:
            dets, vecs, _ = client.detect_and_embed(
                _jpeg_bytes((10, 20, 30)),
                expected_model_id="runs/dinov3_sampler",
                expected_canvas=(224, 640),
            )
            self.assertEqual(calls, 2)
            self.assertEqual(len(dets), 1)
            self.assertEqual(vecs.shape, (1, 8))

            # Model mismatch -> fail fast with HTTP 503!
            with self.assertRaises(RemoteGpuError) as ctx:
                client.detect_and_embed(
                    _jpeg_bytes((10, 20, 30)),
                    expected_model_id="runs/dinov3_ft",
                    expected_canvas=(224, 640),
                )
            self.assertEqual(ctx.exception.status_code, 503)
            self.assertIn("model mismatch", str(ctx.exception).lower())

            # Canvas mismatch -> fail fast with HTTP 503!
            with self.assertRaises(RemoteGpuError) as ctx2:
                client.detect_and_embed(
                    _jpeg_bytes((10, 20, 30)),
                    expected_model_id="runs/dinov3_sampler",
                    expected_canvas=(224, 224),
                )
            self.assertEqual(ctx2.exception.status_code, 503)
            self.assertIn("canvas mismatch", str(ctx2.exception).lower())
        finally:
            client.close()

    def test_serverless_client_cold_start_polling_and_box_rescaling(self) -> None:
        poll_calls = 0

        def handler(req: httpx.Request) -> httpx.Response:
            nonlocal poll_calls
            self.assertEqual(req.headers.get("Authorization"), "Bearer rp_secret_key")
            if req.url.path.endswith("/runsync"):
                return httpx.Response(200, json={"id": "job-123", "status": "IN_QUEUE"})
            if req.url.path.endswith("/status/job-123"):
                poll_calls += 1
                if poll_calls == 1:
                    return httpx.Response(200, json={"id": "job-123", "status": "IN_PROGRESS"})
                vecs = np.stack([_unit_vec(0, 8)])
                return httpx.Response(
                    200,
                    json={
                        "id": "job-123",
                        "status": "COMPLETED",
                        "output": {
                            "width": 600,
                            "height": 800,
                            "model_id": "runs/dinov3_sampler",
                            "canvas": {"width": 224, "height": 640},
                            "embedding_dim": 8,
                            "detections": [{"id": 0, "det_conf": 0.94, "box": [50, 100, 150, 300]}],
                            "embeddings_b64": gpu_worker.encode_vectors_b64(vecs),
                            "timings_ms": {"detect": 15.0, "embed": 9.0},
                        },
                    },
                )
            if req.url.path.endswith("/health"):
                return httpx.Response(200, json={"workers": {"idle": 1, "running": 0}, "jobs": {}})
            return httpx.Response(404)

        client = ServerlessGpuClient(
            endpoint_id="ep_abc",
            api_key="rp_secret_key",
            poll_interval_s=0.05,
            retry_backoff_s=0.0,
            transport=httpx.MockTransport(handler),
        )
        try:
            health = client.health()
            self.assertEqual(health["backend"], "serverless")
            self.assertEqual(health["workers"]["idle"], 1)

            dets, vecs, timings = client.detect_and_embed(
                _jpeg_bytes((10, 20, 30)),
                expected_model_id="runs/dinov3_sampler",
                expected_canvas=(224, 640),
            )
            self.assertEqual(poll_calls, 2)
            self.assertEqual(len(dets), 1)
            self.assertEqual(vecs.shape, (1, 8))
            self.assertIn("detect", timings)
        finally:
            client.close()

        # Verify oversized image resize + box rescale factor
        big_img = _jpeg_bytes((40, 80, 120), size=(3000, 2000))
        payload, sx, sy = _prepare_serverless_image(big_img, max_bytes=100, max_side=1500)
        self.assertLess(len(payload), len(big_img))
        self.assertAlmostEqual(sx, 2.0, places=2)
        self.assertAlmostEqual(sy, 2.0, places=2)

    def test_env_factory_selects_serverless_or_local(self) -> None:
        with patch.dict(
            os.environ,
            {
                "GPU_BACKEND": "serverless",
                "RUNPOD_ENDPOINT_ID": "ep_test",
                "RUNPOD_API_KEY": "rp_key",
            },
            clear=False,
        ):
            client = create_gpu_client_from_env()
            self.assertIsInstance(client, ServerlessGpuClient)
            client.close()

        with patch.dict(os.environ, {"GPU_BACKEND": "local"}, clear=False):
            self.assertIsNone(create_gpu_client_from_env())

    def test_rp_handler_dispatches_tasks(self) -> None:
        class _FakeEngine:
            device = "cuda"
            gpu_name = "RTX-4000"
            yolo_weights = "best.pt"
            model_id = "runs/dinov3_sampler"
            canvas_w = 224
            canvas_h = 640

            def detect_and_embed(self, raw: bytes) -> dict:
                return {
                    "model_id": self.model_id,
                    "canvas": {"width": self.canvas_w, "height": self.canvas_h},
                    "detections": [{"id": 0, "det_conf": 0.9, "box": [1, 2, 30, 40]}],
                    "embeddings_b64": gpu_worker.encode_vectors_b64(np.stack([_unit_vec(0, 8)])),
                    "embedding_dim": 8,
                    "timings_ms": {"detect": 5.0, "embed": 3.0},
                }

            def embed_bytes_list(self, payloads: list[bytes]) -> dict:
                return {
                    "model_id": self.model_id,
                    "canvas": {"width": self.canvas_w, "height": self.canvas_h},
                    "count": len(payloads),
                    "embedding_dim": 8,
                    "embeddings_b64": gpu_worker.encode_vectors_b64(
                        np.stack([_unit_vec(0, 8) for _ in payloads])
                    ),
                    "timings_ms": {"embed": 2.0},
                }

        with patch.object(rp_handler, "_engine", _FakeEngine()):
            h = rp_handler.handler({"input": {"task": "health"}})
            self.assertEqual(h["status"], "ok")
            b64 = base64.b64encode(_jpeg_bytes((1, 2, 3), size=(64, 64))).decode("ascii")
            res = rp_handler.handler({"input": {"task": "detect_and_embed", "image_b64": b64}})
            self.assertEqual(len(res["detections"]), 1)
            emb = rp_handler.handler({"input": {"task": "embed", "images_b64": [b64, b64]}})
            self.assertEqual(emb["count"], 2)


class MlCountingUpgradesTests(unittest.TestCase):
    def test_direct_prototype_scoring_prevents_32_image_margin_bypass(self) -> None:
        # SKU A has 40 images; SKU B has 1 image almost identical to query (gap = 0.004 < 0.010).
        v_a = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        v_b = l2_normalize(np.array([0.996, 0.089, 0.0, 0.0], dtype=np.float32))
        entries = [
            {"sku_id": "sku_a_40imgs", "packaging_type": "bottle", "image_path": f"a/{i}.jpg"}
            for i in range(40)
        ] + [{"sku_id": "sku_b_1img", "packaging_type": "bottle", "image_path": "b/0.jpg"}]
        vectors = np.vstack([np.tile(v_a, (40, 1)), v_b.reshape(1, -1)])
        prototypes = build_sku_prototypes(vectors, entries)
        proto_mat, proto_keys = build_prototype_matrix(prototypes)

        query = v_a.reshape(1, -1)
        ranks = rank_skus_from_prototypes(query, proto_mat, proto_keys)[0]
        # Both SKUs MUST be present (no top-32 image saturation hiding SKU B!)
        self.assertEqual(len(ranks), 2)
        self.assertEqual(ranks[0]["sku_id"], "sku_a_40imgs")
        self.assertEqual(ranks[1]["sku_id"], "sku_b_1img")

        decision = decide_match(ranks, threshold=0.85, margin=0.01)
        self.assertEqual(decision["status"], "unknown")
        self.assertEqual(decision["reason"], "low_margin")

    def test_nested_box_ioa_dedup_drops_inner_label_keeps_neighbors(self) -> None:
        dets = [
            {"id": 0, "box": [10, 10, 90, 210], "det_conf": 0.92},   # full bottle 1 (area=16000)
            {"id": 1, "box": [25, 70, 75, 130], "det_conf": 0.65},   # inner label box (area=3000, IoA=1.0)
            {"id": 2, "box": [95, 10, 175, 210], "det_conf": 0.90},  # adjacent bottle 2
        ]
        vecs = np.stack([_unit_vec(0, 8), _unit_vec(1, 8), _unit_vec(2, 8)])
        kept, kept_vecs, dropped = deduplicate_nested_boxes(dets, vecs, ioa_threshold=0.85)
        self.assertEqual(dropped, 1)
        self.assertEqual([d["id"] for d in kept], [0, 2])
        self.assertEqual(kept_vecs.shape, (2, 8))

    def test_size_sibling_tie_breaker_uses_row_neighbors_and_height(self) -> None:
        attrs = {
            ("ramy_125l_orange", "bottle"): parse_sku_name("ramy_125l_orange", "bottle"),
            ("ramy_2l_orange", "bottle"): parse_sku_name("ramy_2l_orange", "bottle"),
        }
        # Same shelf row:
        # det 0: confident 2L bottle (height=200)
        # det 1: ambiguous 1.25L vs 2L tie right next to det 0, also height=198 -> resolves to 2L!
        # det 2: confident 1.25L bottle (height=150)
        # det 3: ambiguous 2L vs 1.25L tie, height=152 -> resolves to 1.25L!
        dets = [
            {
                "id": 0,
                "box": [10, 100, 70, 300],
                "sku_id": "ramy_2l_orange",
                "packaging": "bottle",
                "similarity": 0.95,
                "margin": 0.08,
                "status": "recognized",
                "reason": None,
                "runner_up": {"sku_id": "ramy_125l_orange", "packaging_type": "bottle", "similarity": 0.87, "match_path": "125.jpg"},
                "match_path": "2l.jpg",
            },
            {
                "id": 1,
                "box": [75, 102, 135, 300],
                "sku_id": "ramy_125l_orange",
                "packaging": None,
                "_top_packaging": "bottle",
                "_top_match_path": "125.jpg",
                "similarity": 0.905,
                "margin": 0.005,
                "status": "unknown",
                "reason": "low_margin",
                "runner_up": {"sku_id": "ramy_2l_orange", "packaging_type": "bottle", "similarity": 0.900, "match_path": "2l.jpg"},
            },
            {
                "id": 2,
                "box": [220, 150, 275, 300],
                "sku_id": "ramy_125l_orange",
                "packaging": "bottle",
                "similarity": 0.94,
                "margin": 0.07,
                "status": "recognized",
                "reason": None,
                "runner_up": {"sku_id": "ramy_2l_orange", "packaging_type": "bottle", "similarity": 0.87, "match_path": "2l.jpg"},
                "match_path": "125.jpg",
            },
            {
                "id": 3,
                "box": [280, 148, 335, 300],
                "sku_id": "ramy_2l_orange",
                "packaging": None,
                "_top_packaging": "bottle",
                "_top_match_path": "2l.jpg",
                "similarity": 0.902,
                "margin": 0.004,
                "status": "unknown",
                "reason": "low_margin",
                "runner_up": {"sku_id": "ramy_125l_orange", "packaging_type": "bottle", "similarity": 0.898, "match_path": "125.jpg"},
            },
        ]

        resolved = resolve_size_sibling_ties(dets, attrs, min_threshold=0.85)
        self.assertEqual(resolved, 2)
        self.assertEqual(dets[1]["sku_id"], "ramy_2l_orange")
        self.assertEqual(dets[1]["status"], "recognized")
        self.assertEqual(dets[1]["tie_breaker"], "row_neighbor")
        self.assertEqual(dets[3]["sku_id"], "ramy_125l_orange")
        self.assertEqual(dets[3]["status"], "recognized")

    def test_exif_orientation_transpose_on_catalog_decode(self) -> None:
        # Build a 120x60 landscape JPEG with EXIF Orientation=6 (Rotate 90 CW -> 60x120 portrait).
        im = Image.new("RGB", (120, 60), (200, 100, 50))
        exif = im.getexif()
        exif[274] = 6
        buf = io.BytesIO()
        im.save(buf, format="JPEG", exif=exif)

        decoded = decode_image(buf.getvalue())
        self.assertEqual(decoded.size, (60, 120))


class EnrichedContractAdminStatsAndLogRotationTests(unittest.TestCase):
    def test_enriched_analyze_output_and_sqlite_admin_stats(self) -> None:
        def handler(req: httpx.Request) -> httpx.Response:
            vecs = np.stack([_unit_vec(0, 8), _unit_vec(0, 8), _unit_vec(5, 8)])
            return httpx.Response(
                200,
                json={
                    "width": 600,
                    "height": 800,
                    "model_id": "runs/dinov3_sampler",
                    "canvas": {"width": 224, "height": 640},
                    "embedding_dim": 8,
                    "detections": [
                        {"id": 0, "det_conf": 0.95, "box": [10, 10, 90, 210]},
                        {"id": 1, "det_conf": 0.60, "box": [25, 70, 75, 130]},  # nested inner box -> dropped!
                        {"id": 2, "det_conf": 0.88, "box": [120, 10, 200, 210]},
                    ],
                    "embeddings_b64": gpu_worker.encode_vectors_b64(vecs),
                    "timings_ms": {"detect": 10.0, "embed": 8.0},
                },
            )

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
            remote = RemoteGpuClient(
                base_url="https://pod.runpod.net",
                api_key="k",
                transport=httpx.MockTransport(handler),
            )
            pipe = ShelfPipeline(PipelineConfig(), remote_client=remote, db=db, storage=storage)
            try:
                res = pipe.analyze(_jpeg_bytes((20, 40, 60)), client_name="erp-api")
                # Nested box 1 dropped -> 2 detections remain (1 recognized, 1 unknown -> 50% unknown -> needs_review!)
                self.assertEqual(res["summary"]["total_detections"], 2)
                self.assertEqual(res["summary"]["recognized"], 1)
                self.assertEqual(res["summary"]["unknown"], 1)
                self.assertEqual(res["quality"]["nested_boxes_dropped"], 1)
                self.assertTrue(res["needs_review"])
                self.assertIn("high_unknown_ratio", res["quality"]["issues"])
                self.assertEqual(len(res["counts"]), 1)
                self.assertIsNotNone(res["counts"][0]["external_id"])
                self.assertAlmostEqual(res["counts"][0]["avg_confidence"], 1.0, places=3)

                stats = db.scan_stats()
                self.assertEqual(stats["total_scans"], 1)
                self.assertEqual(stats["needs_review_scans"], 1)
                self.assertEqual(stats["top_skus"][0]["sku_id"], "ramy_125l_orange")
                self.assertEqual(stats["top_skus"][0]["facings"], 1)
            finally:
                pipe.close()
                db.close()

    def test_perf_logger_rotates_when_exceeding_max_bytes(self) -> None:
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "perf.jsonl"
            pl = PerfLogger(log_path, max_bytes=1200)
            for i in range(20):
                pl.record({"endpoint": "analyze", "request_id": f"req_{i}", "status": "ok", "timings_ms": {"total": 100.0}})
            backup = log_path.with_suffix(".jsonl.1")
            self.assertTrue(log_path.is_file())
            self.assertTrue(backup.is_file())
            recent = pl.read_recent(limit=5)
            self.assertGreater(len(recent), 0)
            self.assertEqual(recent[-1]["request_id"], "req_19")


class LatencyOptimizationTests(unittest.TestCase):
    def test_float16_wire_encoding_halves_size_and_preserves_cosine(self) -> None:
        from remote_gpu import _decode_vectors_b64

        rng = np.random.default_rng(42)
        vecs = l2_normalize(rng.normal(size=(32, 768)).astype(np.float32))
        b64_f32 = gpu_worker.encode_vectors_b64(vecs, dtype="float32")
        b64_f16 = gpu_worker.encode_vectors_b64(vecs, dtype="float16")
        self.assertLess(len(b64_f16), len(b64_f32) * 0.55)

        decoded = _decode_vectors_b64(b64_f16, 32, 768, dtype="float16")
        self.assertEqual(decoded.dtype, np.float32)
        self.assertEqual(decoded.shape, (32, 768))
        cosines = (vecs * decoded).sum(axis=1)
        self.assertGreater(float(cosines.min()), 0.9999)

    def test_opencv_letterbox_matches_pil_letterbox_geometry(self) -> None:
        # Synthetic tall bottle gradient crop
        arr = np.zeros((180, 70, 3), dtype=np.uint8)
        arr[:, :, 0] = np.linspace(10, 240, 180, dtype=np.uint8)[:, None]
        arr[:, :, 1] = np.linspace(30, 210, 70, dtype=np.uint8)[None, :]
        arr[:, :, 2] = 120

        pil_out = np.asarray(gpu_worker._letterbox_rect(Image.fromarray(arr), 224, 640), dtype=np.uint8)
        cv_out = np.zeros((640, 224, 3), dtype=np.uint8)
        gpu_worker._letterbox_rgb_into(arr, cv_out, 224, 640)

        self.assertEqual(cv_out.shape, pil_out.shape)
        # Black padding regions match identically and resized content stays closely aligned.
        mean_abs_diff = float(np.abs(cv_out.astype(np.float32) - pil_out.astype(np.float32)).mean())
        self.assertLess(mean_abs_diff, 1.5)

    def test_pod_client_presizes_large_photo_rescales_boxes_and_decodes_float16(self) -> None:
        seen_headers: dict[str, str] = {}
        seen_sizes: list[tuple[int, int]] = []

        def handler(req: httpx.Request) -> httpx.Response:
            seen_headers["x-embedding-dtype"] = req.headers.get("X-Embedding-Dtype", "")
            # Extract multipart JPEG size sent to RunPod
            raw = req.content
            start = raw.find(b"\xff\xd8\xff")
            end = raw.rfind(b"\xff\xd9") + 2
            im = Image.open(io.BytesIO(raw[start:end]))
            seen_sizes.append(im.size)

            vecs = np.stack([_unit_vec(0, 8)])
            return httpx.Response(
                200,
                json={
                    "width": im.size[0],
                    "height": im.size[1],
                    "model_id": "runs/dinov3_sampler",
                    "canvas": {"width": 224, "height": 640},
                    "embedding_dim": 8,
                    "embedding_dtype": "float16",
                    "detections": [{"id": 0, "det_conf": 0.91, "box": [100, 200, 300, 500]}],
                    "embeddings_b64": gpu_worker.encode_vectors_b64(vecs, dtype="float16"),
                    "timings_ms": {
                        "decode": 20.0,
                        "detect": 30.0,
                        "crop": 5.0,
                        "embed_prep": 12.0,
                        "embed_gpu": 45.0,
                        "embed": 57.0,
                    },
                },
            )

        big_photo = _jpeg_bytes((20, 60, 120), size=(3000, 4000))
        client = RemoteGpuClient(
            base_url="https://pod.runpod.net",
            api_key="secret",
            send_max_side=2000,
            wire_dtype="float16",
            transport=httpx.MockTransport(handler),
        )
        try:
            dets, vecs, timings = client.detect_and_embed(
                big_photo,
                expected_model_id="runs/dinov3_sampler",
                expected_canvas=(224, 640),
            )
            self.assertEqual(seen_headers["x-embedding-dtype"], "float16")
            self.assertEqual(seen_sizes[-1], (1500, 2000))
            # Boxes rescaled 2x back to original 3000x4000 coordinates!
            self.assertEqual(dets[0]["box"], [200, 400, 600, 1000])
            self.assertEqual(vecs.dtype, np.float32)
            self.assertAlmostEqual(float(vecs[0, 0]), 1.0, places=3)
            self.assertIn("client_resize", timings)
            self.assertEqual(timings["embed_prep"], 12.0)
            self.assertEqual(timings["embed_gpu"], 45.0)
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
