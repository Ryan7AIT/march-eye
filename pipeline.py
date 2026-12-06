"""Shelf-analysis pipeline for the web app.

Supports two execution modes:
  - Local mode (default when GPU_WORKER_URL is unset): loads YOLO + DINOv3 +
    FAISS in-process on the local GPU/CPU.
  - Remote GPU mode (when GPU_WORKER_URL is set): keeps only the lightweight
    FAISS gallery and image I/O on the VPS, and delegates YOLO detection and
    DINOv3 embedding to the RunPod GPU worker (`gpu_worker.py`).
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from embed_gallery import write_outputs
from recognize import (
    DEFAULT_K_SEARCH,
    DEFAULT_MARGIN,
    DEFAULT_THRESHOLD,
    build_sku_prototypes,
    decide_match,
    gallery_matches,
    load_gallery,
    rank_skus_from_hits,
    read_gallery_metadata,
    require_gallery_match,
    search_index_hits,
)
from remote_gpu import RemoteGpuClient

logger = logging.getLogger("shelf-pipeline")

RECOGNIZED_COLOR = (76, 175, 80)   # green  (BGR-ish, converted below)
UNKNOWN_COLOR = (0, 152, 255)      # orange


def _env_optional(name: str) -> str | None:
    val = os.environ.get(name, "").strip()
    return val or None


@dataclass
class PipelineConfig:
    yolo_weights: Path = field(
        default_factory=lambda: Path(
            os.environ.get("YOLO_WEIGHTS", "runs/sku110k_s/weights/best.pt")
        )
    )
    gallery_dir: Path = Path("gallery")
    embedder_model: str = field(
        default_factory=lambda: os.environ.get("EMBEDDER_MODEL", "runs/dinov3_sampler")
    )
    device: str = "cuda"
    imgsz: int = 1024
    det_conf: float = 0.45
    iou: float = 0.5
    max_det: int = 700
    pad: float = 0.05
    threshold: float = DEFAULT_THRESHOLD
    margin: float = DEFAULT_MARGIN  # inter-product gap: best vs second (sku_id, packaging)
    k_search: int = DEFAULT_K_SEARCH
    results_root: Path = Path("tmp/web")
    keep_last_results: int = 10
    batch_size: int = 32
    gpu_worker_url: str | None = field(default_factory=lambda: _env_optional("GPU_WORKER_URL"))
    gpu_api_key: str | None = field(default_factory=lambda: _env_optional("GPU_API_KEY"))
    gpu_worker_timeout: float = field(
        default_factory=lambda: float(os.environ.get("GPU_WORKER_TIMEOUT", "90"))
    )


@dataclass
class GalleryItem:
    sku_id: str
    packaging_type: str
    image_path: str
    count: int = 0


def _catalog_key(sku_id: str, packaging_type: str) -> tuple[str, str]:
    return (sku_id, packaging_type)


class ShelfPipeline:
    """Holds gallery state and either local models or a remote RunPod GPU client."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        remote_client: RemoteGpuClient | None = None,
    ):
        self.config = config
        self._lock = threading.Lock()
        self.detector = None
        self.embedder = None
        self.remote_gpu: RemoteGpuClient | None = None

        cfg = self.config
        self.index, self.entries = load_gallery(cfg.gallery_dir)
        meta = read_gallery_metadata(cfg.gallery_dir)

        if remote_client is not None or cfg.gpu_worker_url:
            self.mode = "remote"
            self.remote_gpu = remote_client or RemoteGpuClient(
                base_url=cfg.gpu_worker_url,
                api_key=cfg.gpu_api_key,
                timeout_s=cfg.gpu_worker_timeout,
            )
            canvas = meta.get("image_canvas") or {}
            self.embedder_model_id = str(meta.get("model") or cfg.embedder_model)
            self.canvas_width = int(canvas.get("width") or 224)
            self.canvas_height = int(canvas.get("height") or 640)
            logger.info(
                "Remote GPU mode enabled (%s). Models stay off VPS; gallery=%s (%dx%d).",
                self.remote_gpu.base_url,
                self.embedder_model_id,
                self.canvas_width,
                self.canvas_height,
            )
        else:
            import torch
            from ultralytics import YOLO

            from embed_gallery import DinoV3Embedder

            self.mode = "local"
            if cfg.device.startswith("cuda") and not torch.cuda.is_available():
                cfg.device = "cpu"
            if cfg.device == "cpu":
                torch.set_num_threads(os.cpu_count() or 4)

            self.detector = YOLO(str(cfg.yolo_weights))
            self.embedder = DinoV3Embedder(cfg.embedder_model, cfg.device)
            self.embedder_model_id = self.embedder.model_id
            self.canvas_width = self.embedder.canvas_width
            self.canvas_height = self.embedder.canvas_height

            require_gallery_match(
                meta,
                self.embedder_model_id,
                self.canvas_width,
                self.canvas_height,
            )

        # One representative image per (sku_id, packaging) for the UI cards.
        self.sku_catalog: dict[tuple[str, str], GalleryItem] = {}
        self._rebuild_sku_catalog()

        self.prototypes: dict[tuple[str, str], np.ndarray] = {}
        self._rebuild_prototypes()

        if self.mode == "local":
            self._warmup()

    def close(self) -> None:
        if self.remote_gpu is not None:
            self.remote_gpu.close()

    def check_gpu_health(self) -> dict:
        if self.remote_gpu is None:
            return {
                "status": "ok",
                "mode": "local",
                "device": self.config.device,
                "model_id": self.embedder_model_id,
                "canvas": {"width": self.canvas_width, "height": self.canvas_height},
            }
        info = self.remote_gpu.health()
        canvas = info.get("canvas") or {}
        meta = {
            "model": self.embedder_model_id,
            "image_canvas": {"width": self.canvas_width, "height": self.canvas_height},
        }
        compatible = None
        if info.get("model_id") and canvas.get("width") and canvas.get("height"):
            compatible = gallery_matches(
                meta,
                str(info["model_id"]),
                int(canvas["width"]),
                int(canvas["height"]),
            )
        return {
            **info,
            "mode": "remote",
            "gallery_compatible": compatible,
        }

    def _embed_pils_with_timings(
        self, images: list[Image.Image]
    ) -> tuple[np.ndarray, dict[str, float]]:
        if self.remote_gpu is not None:
            return self.remote_gpu.embed_pils_with_timings(images)
        t0 = time.perf_counter()
        vectors = self.embedder.embed_pils(images)
        return vectors, {"embed": round((time.perf_counter() - t0) * 1000, 1)}

    def _embed_pils(self, images: list[Image.Image]) -> np.ndarray:
        vectors, _ = self._embed_pils_with_timings(images)
        return vectors

    def _rebuild_sku_catalog(self) -> None:
        catalog: dict[tuple[str, str], GalleryItem] = {}
        for entry in self.entries:
            key = _catalog_key(entry["sku_id"], entry["packaging_type"])
            catalog.setdefault(
                key,
                GalleryItem(
                    sku_id=entry["sku_id"],
                    packaging_type=entry["packaging_type"],
                    image_path=entry["image_path"],
                ),
            )
        self.sku_catalog = catalog

    def _persist_index(self) -> None:
        """Write the live FAISS index + metadata so the next process sees disk changes."""
        n_total = self.index.ntotal
        dim = self.index.d
        vectors = (
            self.index.reconstruct_n(0, n_total)
            if n_total
            else np.zeros((0, dim), dtype=np.float32)
        )
        records = [
            {
                "sku_id": entry["sku_id"],
                "packaging_type": entry["packaging_type"],
                "image_path": entry["image_path"],
            }
            for entry in self.entries
        ]
        write_outputs(
            self.config.gallery_dir,
            self.index,
            records,
            vectors,
            self.embedder_model_id,
            self.canvas_width,
            self.canvas_height,
        )
        self.entries = [
            {
                "id": i,
                "sku_id": rec["sku_id"],
                "packaging_type": rec["packaging_type"],
                "image_path": rec["image_path"],
            }
            for i, rec in enumerate(records)
        ]
        self._rebuild_prototypes()

    def _rebuild_prototypes(self) -> None:
        """Recompute per-SKU prototypes from the live index (call after any gallery change)."""
        n_total = self.index.ntotal
        if n_total == 0:
            self.prototypes = {}
            return
        vectors = self.index.reconstruct_n(0, n_total)
        self.prototypes = build_sku_prototypes(vectors, self.entries)

    def search_similar(self, image: Image.Image, k_search: int | None = None) -> dict:
        """Embed one photo and return SKU ranks plus matching gallery images."""
        with self._lock:
            t_start = time.perf_counter()
            vectors, embed_timings = self._embed_pils_with_timings([image])
            vector = vectors[0]

            t_faiss = time.perf_counter()
            k = k_search or max(self.config.k_search, 48)
            hits = search_index_hits(vector, self.index, None, k)
            sku_ranks = rank_skus_from_hits(hits, self.entries, vector, self.prototypes)
            faiss_ms = (time.perf_counter() - t_faiss) * 1000
            total_ms = (time.perf_counter() - t_start) * 1000

            images = []
            for entry_id, score in hits:
                entry = self.entries[entry_id]
                images.append(
                    {
                        "sku_id": entry["sku_id"],
                        "packaging_type": entry["packaging_type"],
                        "image_path": entry["image_path"],
                        "similarity": round(float(score), 4),
                    }
                )
            return {
                "skus": [
                    {
                        "sku_id": row["sku_id"],
                        "packaging_type": row["packaging_type"],
                        "match_path": row["match_path"],
                        "similarity": round(float(row["similarity"]), 4),
                    }
                    for row in sku_ranks
                ],
                "images": images,
                "timings_ms": {
                    **embed_timings,
                    "faiss_search": round(faiss_ms, 1),
                    "total": round(total_ms, 1),
                },
            }

    def neighbors_of(self, sku_id: str, packaging_type: str, k: int = 8) -> list[dict]:
        """Nearest other SKUs to this product, using a mean gallery prototype."""
        with self._lock:
            ids = [
                i
                for i, entry in enumerate(self.entries)
                if entry["sku_id"] == sku_id and entry["packaging_type"] == packaging_type
            ]
            if not ids or self.index.ntotal == 0:
                return []
            vectors = self.index.reconstruct_n(0, self.index.ntotal)
            proto = vectors[ids].mean(axis=0)
            norm = float(np.linalg.norm(proto))
            if norm > 0:
                proto = proto / norm
            hits = search_index_hits(
                proto.astype(np.float32),
                self.index,
                None,
                min(self.index.ntotal, max(self.config.k_search, len(ids) + k * 8)),
            )
            ranks = rank_skus_from_hits(hits, self.entries, proto, self.prototypes)
            out = []
            for row in ranks:
                if row["sku_id"] == sku_id and row["packaging_type"] == packaging_type:
                    continue
                out.append(
                    {
                        "sku_id": row["sku_id"],
                        "packaging_type": row["packaging_type"],
                        "match_path": row["match_path"],
                        "similarity": round(float(row["similarity"]), 4),
                    }
                )
                if len(out) >= k:
                    break
            return out

    def add_gallery_images(self, records: list[dict], images: list[Image.Image]) -> dict[str, float]:
        if not records:
            return {}
        if len(records) != len(images):
            raise ValueError("records and images must be the same length.")
        with self._lock:
            t_start = time.perf_counter()
            vectors, embed_timings = self._embed_pils_with_timings(images)
            t_persist = time.perf_counter()
            self.index.add(vectors)
            for rec in records:
                self.entries.append(
                    {
                        "id": len(self.entries),
                        "sku_id": rec["sku_id"],
                        "packaging_type": rec["packaging_type"],
                        "image_path": rec["image_path"],
                    }
                )
                key = _catalog_key(rec["sku_id"], rec["packaging_type"])
                self.sku_catalog.setdefault(
                    key,
                    GalleryItem(
                        sku_id=rec["sku_id"],
                        packaging_type=rec["packaging_type"],
                        image_path=rec["image_path"],
                    ),
                )
            self._persist_index()
            persist_ms = (time.perf_counter() - t_persist) * 1000
            total_ms = (time.perf_counter() - t_start) * 1000
            return {
                **embed_timings,
                "persist_index": round(persist_ms, 1),
                "total": round(total_ms, 1),
            }

    def remove_gallery_paths(self, image_paths: list[str]) -> None:
        drop = set(image_paths)
        if not drop:
            return
        with self._lock:
            keep = [i for i, entry in enumerate(self.entries) if entry["image_path"] not in drop]
            if len(keep) == len(self.entries):
                return
            import faiss

            dim = self.index.d
            if keep:
                vectors = self.index.reconstruct_n(0, self.index.ntotal)[keep]
                new_index = faiss.IndexFlatIP(dim)
                new_index.add(np.ascontiguousarray(vectors, dtype=np.float32))
            else:
                new_index = faiss.IndexFlatIP(dim)
            self.index = new_index
            self.entries = [self.entries[i] for i in keep]
            self._rebuild_sku_catalog()
            self._persist_index()

    def rename_gallery_sku(
        self,
        sku_id: str,
        packaging_type: str,
        new_sku_id: str,
        new_packaging_type: str,
        path_map: dict[str, str],
    ) -> None:
        with self._lock:
            for entry in self.entries:
                if entry["sku_id"] == sku_id and entry["packaging_type"] == packaging_type:
                    entry["sku_id"] = new_sku_id
                    entry["packaging_type"] = new_packaging_type
                    mapped = path_map.get(entry["image_path"])
                    if mapped:
                        entry["image_path"] = mapped
            self._rebuild_sku_catalog()
            self._persist_index()

    def _predict_kwargs(self) -> dict:
        cfg = self.config
        return {
            "imgsz": cfg.imgsz,
            "conf": cfg.det_conf,
            "iou": cfg.iou,
            "max_det": cfg.max_det,
            "device": cfg.device,
            "verbose": False,
        }

    def _warmup(self) -> None:
        """Run a dummy pass so the first user request is fast."""
        import torch

        dummy = np.zeros((self.config.imgsz, self.config.imgsz, 3), dtype=np.uint8)
        self.detector.predict(source=dummy, **self._predict_kwargs())
        with torch.inference_mode():
            pil = Image.fromarray(cv2.cvtColor(dummy, cv2.COLOR_BGR2RGB))
            self.embedder.embed_pils([pil])

    # ------------------------------------------------------------------ #

    def analyze(self, image_bytes: bytes) -> dict:
        with self._lock:
            return self._analyze(image_bytes)

    def _analyze(self, image_bytes: bytes) -> dict:
        cfg = self.config
        t_start = time.perf_counter()

        t_decode = time.perf_counter()
        data = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode the uploaded file as an image.")
        height, width = image.shape[:2]
        decode_ms = (time.perf_counter() - t_decode) * 1000

        request_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        out_dir = cfg.results_root / request_id
        crops_dir = out_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        detections: list[dict] = []
        stage_timings: dict[str, float] = {"decode": round(decode_ms, 1)}

        if self.remote_gpu is not None:
            # --- Remote GPU mode: detect + embed on RunPod, crop + FAISS locally ---
            remote_dets, remote_vectors, gpu_timings = self.remote_gpu.detect_and_embed(
                image_bytes
            )
            stage_timings.update(gpu_timings)
            detect_ms = float(gpu_timings.get("detect", 0.0))

            t_crop = time.perf_counter()
            kept_indices: list[int] = []
            for idx, rdet in enumerate(remote_dets):
                x1, y1, x2, y2 = (int(v) for v in rdet["box"])
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(x1 + 1, min(x2, width))
                y2 = max(y1 + 1, min(y2, height))
                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                det_id = int(rdet.get("id", idx))
                conf = float(rdet.get("det_conf", 0.0))
                crop_name = f"{det_id:04d}_{conf:.2f}.jpg"
                crop_path = crops_dir / crop_name
                cv2.imwrite(str(crop_path), crop)
                if not crop_path.is_file():
                    continue
                kept_indices.append(idx)
                detections.append(
                    {
                        "id": det_id,
                        "packaging": None,
                        "det_conf": round(conf, 3),
                        "box": [x1, y1, x2, y2],
                        "crop_url": f"/results/{request_id}/crops/{crop_name}",
                    }
                )
            crop_write_ms = (time.perf_counter() - t_crop) * 1000

            t_faiss = time.perf_counter()
            if detections:
                vectors = remote_vectors[kept_indices]
                self._match(detections, vectors)
            faiss_match_ms = (time.perf_counter() - t_faiss) * 1000

            stage_timings["crop_write"] = round(crop_write_ms, 1)
            stage_timings["faiss_match"] = round(faiss_match_ms, 1)
            recognize_ms = float(gpu_timings.get("embed", 0.0)) + faiss_match_ms
        else:
            # --- Local mode: Stage 1 detect -> crop -> Stage 2 embed + match ---
            t0 = time.perf_counter()
            results = self.detector.predict(source=image, **self._predict_kwargs())
            detect_ms = (time.perf_counter() - t0) * 1000

            t_crop = time.perf_counter()
            crop_paths: list[Path] = []
            boxes = results[0].boxes
            if boxes is not None:
                for i, box in enumerate(boxes):
                    x1f, y1f, x2f, y2f = box.xyxy[0].tolist()
                    conf = float(box.conf[0].item())

                    x1, y1, x2, y2 = _expand_box(
                        x1f, y1f, x2f, y2f, cfg.pad, width, height
                    )
                    crop = image[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue

                    crop_name = f"{i:04d}_{conf:.2f}.jpg"
                    crop_path = crops_dir / crop_name
                    cv2.imwrite(str(crop_path), crop)
                    # Embed the written JPEG, the same pixels test_similarity.py sees.
                    if not crop_path.is_file():
                        continue
                    crop_paths.append(crop_path)
                    detections.append(
                        {
                            "id": i,
                            "packaging": None,
                            "det_conf": round(conf, 3),
                            "box": [x1, y1, x2, y2],
                            "crop_url": f"/results/{request_id}/crops/{crop_name}",
                        }
                    )
            crop_write_ms = (time.perf_counter() - t_crop) * 1000

            t_embed = time.perf_counter()
            vectors = (
                self.embedder.embed_paths(crop_paths, cfg.batch_size)
                if crop_paths
                else np.zeros((0, self.index.d), dtype=np.float32)
            )
            embed_ms = (time.perf_counter() - t_embed) * 1000

            t_faiss = time.perf_counter()
            if crop_paths:
                self._match(detections, vectors)
            faiss_match_ms = (time.perf_counter() - t_faiss) * 1000

            stage_timings["detect"] = round(detect_ms, 1)
            stage_timings["crop_write"] = round(crop_write_ms, 1)
            stage_timings["embed"] = round(embed_ms, 1)
            stage_timings["faiss_match"] = round(faiss_match_ms, 1)
            recognize_ms = embed_ms + faiss_match_ms

        # --- Aggregate ----------------------------------------------------
        gallery = {
            key: GalleryItem(g.sku_id, g.packaging_type, g.image_path)
            for key, g in self.sku_catalog.items()
        }
        recognized_total = 0
        unknown_total = 0
        for det in detections:
            if det["status"] == "recognized":
                key = _catalog_key(det["sku_id"], det["packaging"])
                item = gallery.get(key)
                if item is not None:
                    item.count += 1
                recognized_total += 1
            else:
                unknown_total += 1

        t_render = time.perf_counter()
        plain_name = "plain.jpg"
        cv2.imwrite(str(out_dir / plain_name), image)
        annotated = _draw_annotated(image, detections)
        annotated_name = "annotated.jpg"
        cv2.imwrite(str(out_dir / annotated_name), annotated)

        self._prune_old_results(keep=request_id)
        render_write_ms = (time.perf_counter() - t_render) * 1000
        total_ms = (time.perf_counter() - t_start) * 1000

        timings_ms = {
            **stage_timings,
            "render_write": round(render_write_ms, 1),
            "detect": round(detect_ms, 1),
            "recognize": round(recognize_ms, 1),
            "pipeline_total": round(total_ms, 1),
            "total": round(total_ms, 1),
        }

        return {
            "request_id": request_id,
            "image": {
                "width": width,
                "height": height,
                "plain_url": f"/results/{request_id}/{plain_name}",
                "annotated_url": f"/results/{request_id}/{annotated_name}",
            },
            "summary": {
                "total_detections": len(detections),
                "recognized": recognized_total,
                "unknown": unknown_total,
            },
            "gallery": [
                {
                    "sku_id": g.sku_id,
                    "packaging_type": g.packaging_type,
                    "image_url": "/gallery-media/" + g.image_path,
                    "count": g.count,
                }
                for g in sorted(
                    gallery.values(),
                    key=lambda g: (-g.count, g.sku_id, g.packaging_type),
                )
            ],
            "unknown_counts": {"unknown": unknown_total},
            "detections": detections,
            "timings_ms": timings_ms,
        }

    # ------------------------------------------------------------------ #

    def _match(self, detections: list[dict], vectors: np.ndarray) -> None:
        """Full-gallery inter-product search; fills status/sku fields in place.

        Retrieves top-k gallery *images* as candidates, scores each
        (sku_id, packaging_type) against its prototypes (mean / k-means), then
        applies threshold + inter-product margin.
        Packaging is copied from the matched gallery folder, not from YOLO.
        """
        cfg = self.config
        for det, vector in zip(detections, vectors):
            hits = search_index_hits(vector, self.index, None, cfg.k_search)
            sku_ranks = rank_skus_from_hits(hits, self.entries, vector, self.prototypes)
            decision = decide_match(sku_ranks, cfg.threshold, cfg.margin)

            det["sku_id"] = decision["sku_id"]
            det["similarity"] = decision["similarity"]
            det["margin"] = decision["margin"]
            if decision["runner_up"] is not None:
                det["runner_up"] = decision["runner_up"]
            det["status"] = decision["status"]
            det["reason"] = decision["reason"]
            if decision["status"] == "recognized":
                det["packaging"] = decision.get("packaging_type")
                det["match_path"] = decision.get("match_path")
            else:
                det["packaging"] = None

    def _prune_old_results(self, keep: str) -> None:
        root = self.config.results_root
        if not root.is_dir():
            return
        dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name)
        excess = len(dirs) - self.config.keep_last_results
        for old in dirs[:max(excess, 0)]:
            if old.name == keep:
                continue
            for f in old.rglob("*"):
                if f.is_file():
                    f.unlink(missing_ok=True)
            for d in sorted(old.rglob("*"), reverse=True):
                if d.is_dir():
                    d.rmdir()
            old.rmdir()


def _expand_box(
    x1: float, y1: float, x2: float, y2: float, pad: float, w: int, h: int
) -> tuple[int, int, int, int]:
    dx = (x2 - x1) * pad
    dy = (y2 - y1) * pad
    x1 = max(0, min(int(x1 - dx), w - 1))
    y1 = max(0, min(int(y1 - dy), h - 1))
    x2 = max(x1 + 1, min(int(x2 + dx), w))
    y2 = max(y1 + 1, min(int(y2 + dy), h))
    return x1, y1, x2, y2


def _draw_annotated(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Draw boxes only. Green = recognized, orange = unknown. No SKU text."""
    annotated = image.copy()
    thickness = max(2, round(min(image.shape[:2]) / 400))
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        color = RECOGNIZED_COLOR if det["status"] == "recognized" else UNKNOWN_COLOR
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
    return annotated
