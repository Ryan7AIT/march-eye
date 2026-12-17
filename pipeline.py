"""Shelf-analysis pipeline for the web app & headless API.

Supports two execution modes:
  - Local mode (when GPU_WORKER_URL is unset): loads YOLO + DINOv3 + FAISS in-process.
  - Remote GPU mode (when GPU_WORKER_URL is set): keeps only lightweight gallery
    matching on the VPS and delegates YOLO detection + DINOv3 embedding to the
    RunPod GPU worker (`gpu_worker.py`).

Concurrency & state architecture (Phase 1):
  - Holds an immutable `GallerySnapshot` (FAISS index, entries, per-SKU prototypes,
    and catalog metadata) swapped atomically whenever `gallery_meta.version` in
    `AppDB` changes — enabling `--workers 2..4` and zero locking across remote GPU
    HTTP calls or object-storage uploads.
  - When `storage` + `db` are provided, `analyze()` persists ONLY the single
    original shelf photo to `storage` (`local`, `s3`, or `cold-storage`) and logs
    all detections/counts to SQLite WAL (`data/app.db`). Crops are sliced on demand
    when an admin audits or enrolls a detection.
"""

from __future__ import annotations

import io
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import faiss
import numpy as np
from PIL import Image, ImageOps

from db import AppDB
from embed_gallery import write_outputs
from recognize import (
    DEFAULT_K_SEARCH,
    DEFAULT_MARGIN,
    DEFAULT_THRESHOLD,
    build_prototype_matrix,
    build_sku_prototypes,
    decide_match,
    deduplicate_nested_boxes,
    gallery_matches,
    load_gallery,
    rank_skus_from_hits,
    rank_skus_from_prototypes,
    read_gallery_metadata,
    require_gallery_match,
    resolve_size_sibling_ties,
    search_index_hits,
)
from remote_gpu import RemoteGpuClient, ServerlessGpuClient, create_gpu_client_from_env
from sku_attributes import parse_sku_name
from storage import StorageBackend
from upload_utils import configure_image_safety

configure_image_safety()

logger = logging.getLogger("shelf-pipeline")

RECOGNIZED_COLOR = (76, 175, 80)   # green  (BGR-ish)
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
    batch_size: int = field(
        default_factory=lambda: int(os.environ.get("EMBED_BATCH_SIZE", "32"))
    )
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
    external_id: str | None = None
    display_name: str | None = None
    sim_sum: float = 0.0


@dataclass(frozen=True)
class GallerySnapshot:
    """Immutable in-memory view of the gallery index, prototypes, and SKU catalog."""

    version: int
    index: Any
    entries: tuple[dict[str, Any], ...]
    prototypes: dict[tuple[str, str], np.ndarray]
    proto_matrix: np.ndarray
    proto_keys: tuple[tuple[str, str], ...]
    sku_match_paths: dict[tuple[str, str], str]
    sku_attrs: dict[tuple[str, str], Any]
    sku_catalog: dict[tuple[str, str], GalleryItem]
    model_id: str
    canvas_width: int
    canvas_height: int
    embedding_dim: int


def _catalog_key(sku_id: str, packaging_type: str) -> tuple[str, str]:
    return (sku_id, packaging_type)


def _build_sku_catalog(entries: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> dict[tuple[str, str], GalleryItem]:
    catalog: dict[tuple[str, str], GalleryItem] = {}
    for entry in entries:
        key = _catalog_key(entry["sku_id"], entry["packaging_type"])
        catalog.setdefault(
            key,
            GalleryItem(
                sku_id=entry["sku_id"],
                packaging_type=entry["packaging_type"],
                image_path=entry["image_path"],
                external_id=entry.get("external_id"),
                display_name=entry.get("display_name"),
            ),
        )
    return catalog


def _build_snapshot(
    *,
    version: int,
    vectors: np.ndarray,
    entries: list[dict[str, Any]],
    model_id: str,
    canvas_width: int,
    canvas_height: int,
    embedding_dim: int,
    existing_index: Any | None = None,
) -> GallerySnapshot:
    dim = int(vectors.shape[1]) if vectors.ndim == 2 and vectors.shape[1] > 0 else int(embedding_dim or 768)
    if existing_index is not None:
        index = existing_index
    else:
        index = faiss.IndexFlatIP(dim)
        if len(vectors) > 0:
            index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    prototypes = build_sku_prototypes(vectors, entries) if len(vectors) > 0 else {}
    proto_matrix, proto_keys = build_prototype_matrix(prototypes)
    catalog = _build_sku_catalog(entries)
    sku_match_paths = {key: item.image_path for key, item in catalog.items()}
    sku_attrs = {key: parse_sku_name(key[0], key[1]) for key in catalog.keys()}
    return GallerySnapshot(
        version=int(version),
        index=index,
        entries=tuple(dict(e) for e in entries),
        prototypes=prototypes,
        proto_matrix=proto_matrix,
        proto_keys=tuple(proto_keys),
        sku_match_paths=sku_match_paths,
        sku_attrs=sku_attrs,
        sku_catalog=catalog,
        model_id=model_id,
        canvas_width=int(canvas_width),
        canvas_height=int(canvas_height),
        embedding_dim=dim,
    )


def _probe_image_size(image_bytes: bytes) -> tuple[int, int]:
    """Validate image bytes and extract (width, height) honoring EXIF orientation."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            im.verify()
        with Image.open(io.BytesIO(image_bytes)) as im:
            exif = im.getexif()
            orientation = exif.get(274, 1) if exif else 1
            w, h = im.size
            if orientation in (5, 6, 7, 8):
                w, h = h, w
            return int(w), int(h)
    except Exception as exc:
        raise ValueError("Could not decode the uploaded file as an image.") from exc


class ShelfPipeline:
    """Lock-free remote inference coordinator + versioned immutable gallery snapshots."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        remote_client: RemoteGpuClient | None = None,
        db: AppDB | None = None,
        storage: StorageBackend | None = None,
    ):
        self.config = config
        self.db = db
        self.storage = storage
        self._swap_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._legacy_write_lock = threading.Lock()
        self.detector = None
        self.embedder = None
        self.remote_gpu: RemoteGpuClient | ServerlessGpuClient | None = None
        self.gpu_backend: str = "local"

        cfg = self.config
        if self.db is not None:
            self.db.ensure_initialized()
            self._snapshot = self._load_snapshot_from_db()
            meta = {
                "model": self._snapshot.model_id,
                "image_canvas": {
                    "width": self._snapshot.canvas_width,
                    "height": self._snapshot.canvas_height,
                },
            }
        else:
            index, entries = load_gallery(cfg.gallery_dir)
            meta = read_gallery_metadata(cfg.gallery_dir)
            canvas = meta.get("image_canvas") or {}
            vectors = (
                index.reconstruct_n(0, index.ntotal).astype(np.float32)
                if index.ntotal
                else np.zeros((0, index.d), dtype=np.float32)
            )
            self._snapshot = _build_snapshot(
                version=1,
                vectors=vectors,
                entries=entries,
                model_id=str(meta.get("model") or cfg.embedder_model),
                canvas_width=int(canvas.get("width") or 224),
                canvas_height=int(canvas.get("height") or 640),
                embedding_dim=int(index.d),
                existing_index=index,
            )

        chosen_remote = remote_client
        if chosen_remote is None:
            env_backend = os.environ.get("GPU_BACKEND", "").strip().lower()
            if env_backend in ("pod", "serverless"):
                chosen_remote = create_gpu_client_from_env()
            elif env_backend != "local":
                if cfg.gpu_worker_url:
                    chosen_remote = RemoteGpuClient(
                        base_url=cfg.gpu_worker_url,
                        api_key=cfg.gpu_api_key,
                        timeout_s=cfg.gpu_worker_timeout,
                    )
                else:
                    chosen_remote = create_gpu_client_from_env()

        if chosen_remote is not None:
            self.mode = "remote"
            self.remote_gpu = chosen_remote
            self.gpu_backend = getattr(chosen_remote, "backend_name", "pod")
            logger.info(
                "Remote GPU mode enabled (backend=%s, url=%s). Models stay off VPS; gallery=%s (%dx%d, v%d).",
                self.gpu_backend,
                self.remote_gpu.base_url,
                self._snapshot.model_id,
                self._snapshot.canvas_width,
                self._snapshot.canvas_height,
                self._snapshot.version,
            )
        else:
            import torch
            from ultralytics import YOLO

            from embed_gallery import DinoV3Embedder

            self.mode = "local"
            self.gpu_backend = "local"
            if cfg.device.startswith("cuda") and not torch.cuda.is_available():
                cfg.device = "cpu"
            if cfg.device == "cpu":
                torch.set_num_threads(os.cpu_count() or 4)

            self.detector = YOLO(str(cfg.yolo_weights))
            self.embedder = DinoV3Embedder(cfg.embedder_model, cfg.device)

            require_gallery_match(
                meta,
                self.embedder.model_id,
                self.embedder.canvas_width,
                self.embedder.canvas_height,
            )
            self._warmup()

    # ------------------------------------------------------------------ #
    # Immutable snapshot accessors (backwards-compatible properties)

    def _load_snapshot_from_db(self) -> GallerySnapshot:
        assert self.db is not None
        meta, entries, vectors = self.db.load_indexed_gallery()
        return _build_snapshot(
            version=int(meta["version"]),
            vectors=vectors,
            entries=entries,
            model_id=str(meta["model_id"]),
            canvas_width=int(meta["canvas_w"]),
            canvas_height=int(meta["canvas_h"]),
            embedding_dim=int(meta["embedding_dim"]),
        )

    def _get_snapshot(self) -> GallerySnapshot:
        snap = self._snapshot
        if self.db is None:
            return snap
        live_version = self.db.get_gallery_version()
        if live_version == snap.version:
            return snap
        with self._swap_lock:
            if self._snapshot.version == live_version:
                return self._snapshot
            fresh = self._load_snapshot_from_db()
            self._snapshot = fresh
            return fresh

    def refresh_snapshot(self) -> GallerySnapshot:
        if self.db is None:
            return self._snapshot
        with self._swap_lock:
            fresh = self._load_snapshot_from_db()
            self._snapshot = fresh
            return fresh

    @property
    def index(self):
        return self._get_snapshot().index

    @property
    def entries(self) -> list[dict[str, Any]]:
        return list(self._get_snapshot().entries)

    @property
    def prototypes(self) -> dict[tuple[str, str], np.ndarray]:
        return self._get_snapshot().prototypes

    @property
    def sku_catalog(self) -> dict[tuple[str, str], GalleryItem]:
        return self._get_snapshot().sku_catalog

    @property
    def embedder_model_id(self) -> str:
        return self._get_snapshot().model_id

    @property
    def canvas_width(self) -> int:
        return self._get_snapshot().canvas_width

    @property
    def canvas_height(self) -> int:
        return self._get_snapshot().canvas_height

    @property
    def gallery_version(self) -> int:
        return self._get_snapshot().version

    def close(self) -> None:
        if self.remote_gpu is not None:
            self.remote_gpu.close()

    def check_gpu_health(self) -> dict:
        snap = self._get_snapshot()
        if self.remote_gpu is None:
            return {
                "status": "ok",
                "mode": "local",
                "device": self.config.device,
                "model_id": snap.model_id,
                "canvas": {"width": snap.canvas_width, "height": snap.canvas_height},
            }
        info = self.remote_gpu.health()
        canvas = info.get("canvas") or {}
        meta = {
            "model": snap.model_id,
            "image_canvas": {"width": snap.canvas_width, "height": snap.canvas_height},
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
            snap = self._get_snapshot()
            # Lock-free: remote HTTP calls run concurrently across threads + drift-checked.
            return self.remote_gpu.embed_pils_with_timings(
                images,
                expected_model_id=snap.model_id,
                expected_canvas=(snap.canvas_width, snap.canvas_height),
            )
        t0 = time.perf_counter()
        with self._infer_lock:
            vectors = self.embedder.embed_pils(images, batch_size=self.config.batch_size)
        return vectors, {"embed": round((time.perf_counter() - t0) * 1000, 1)}

    def _embed_pils(self, images: list[Image.Image]) -> np.ndarray:
        vectors, _ = self._embed_pils_with_timings(images)
        return vectors

    # ------------------------------------------------------------------ #
    # Read-only similarity search (lock-free on immutable snapshot)

    def search_similar(self, image: Image.Image, k_search: int | None = None) -> dict:
        """Embed one photo and return SKU ranks plus matching gallery images."""
        t_start = time.perf_counter()
        vectors, embed_timings = self._embed_pils_with_timings([image])
        vector = vectors[0]

        snap = self._get_snapshot()
        t_faiss = time.perf_counter()
        k = k_search or max(self.config.k_search, 48)
        hits = search_index_hits(vector, snap.index, None, k)
        sku_ranks = rank_skus_from_hits(hits, list(snap.entries), vector, snap.prototypes)
        faiss_ms = (time.perf_counter() - t_faiss) * 1000
        total_ms = (time.perf_counter() - t_start) * 1000

        images = []
        for entry_id, score in hits:
            entry = snap.entries[entry_id]
            images.append(
                {
                    "sku_id": entry["sku_id"],
                    "packaging_type": entry["packaging_type"],
                    "external_id": entry.get("external_id"),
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
        snap = self._get_snapshot()
        ids = [
            i
            for i, entry in enumerate(snap.entries)
            if entry["sku_id"] == sku_id and entry["packaging_type"] == packaging_type
        ]
        if not ids or snap.index.ntotal == 0:
            return []
        vectors = snap.index.reconstruct_n(0, snap.index.ntotal)
        proto = vectors[ids].mean(axis=0)
        norm = float(np.linalg.norm(proto))
        if norm > 0:
            proto = proto / norm
        hits = search_index_hits(
            proto.astype(np.float32),
            snap.index,
            None,
            min(snap.index.ntotal, max(self.config.k_search, len(ids) + k * 8)),
        )
        ranks = rank_skus_from_hits(hits, list(snap.entries), proto, snap.prototypes)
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

    # ------------------------------------------------------------------ #
    # Gallery mutations (transactional DB + atomic snapshot swap)

    def _persist_legacy_snapshot(self, snap: GallerySnapshot) -> None:
        n_total = snap.index.ntotal
        dim = snap.index.d
        vectors = (
            snap.index.reconstruct_n(0, n_total)
            if n_total
            else np.zeros((0, dim), dtype=np.float32)
        )
        records = [
            {
                "sku_id": entry["sku_id"],
                "packaging_type": entry["packaging_type"],
                "image_path": entry["image_path"],
            }
            for entry in snap.entries
        ]
        write_outputs(
            self.config.gallery_dir,
            snap.index,
            records,
            vectors,
            snap.model_id,
            snap.canvas_width,
            snap.canvas_height,
        )

    def add_gallery_images(self, records: list[dict], images: list[Image.Image]) -> dict[str, float]:
        if not records:
            return {}
        if len(records) != len(images):
            raise ValueError("records and images must be the same length.")

        t_start = time.perf_counter()
        # Embed OUTSIDE any state lock so concurrent reads/analyzes never stall.
        vectors, embed_timings = self._embed_pils_with_timings(images)
        t_persist = time.perf_counter()

        if self.db is not None:
            snap = self._get_snapshot()
            self.db.upsert_gallery_images(
                records,
                vectors,
                model_id=snap.model_id,
                status="indexed",
            )
            self.refresh_snapshot()
        else:
            with self._legacy_write_lock:
                snap = self._snapshot
                old_vecs = (
                    snap.index.reconstruct_n(0, snap.index.ntotal).astype(np.float32)
                    if snap.index.ntotal
                    else np.zeros((0, vectors.shape[1]), dtype=np.float32)
                )
                merged_vecs = np.vstack([old_vecs, vectors]) if len(old_vecs) else vectors
                new_entries = list(snap.entries)
                for rec in records:
                    new_entries.append(
                        {
                            "id": len(new_entries),
                            "sku_id": rec["sku_id"],
                            "packaging_type": rec["packaging_type"],
                            "image_path": rec["image_path"],
                        }
                    )
                fresh = _build_snapshot(
                    version=snap.version + 1,
                    vectors=merged_vecs,
                    entries=new_entries,
                    model_id=snap.model_id,
                    canvas_width=snap.canvas_width,
                    canvas_height=snap.canvas_height,
                    embedding_dim=snap.embedding_dim,
                )
                self._persist_legacy_snapshot(fresh)
                self._snapshot = fresh

        persist_ms = (time.perf_counter() - t_persist) * 1000
        total_ms = (time.perf_counter() - t_start) * 1000
        return {
            **embed_timings,
            "persist_index": round(persist_ms, 1),
            "total": round(total_ms, 1),
        }

    def record_pending_gallery_images(self, records: list[dict]) -> None:
        """Record images as pending_embed in DB when the GPU worker is temporarily offline."""
        if not records or self.db is None:
            return
        self.db.upsert_gallery_images(records, None, status="pending_embed")

    def reconcile_pending_embeddings(self, batch_size: int = 16) -> dict[str, Any]:
        """Retry embedding any gallery_images marked `pending_embed`."""
        if self.db is None:
            return {"processed": 0, "indexed": 0, "failed": 0, "missing_files": 0}
        pending = self.db.list_pending_gallery_images()
        if not pending:
            return {"processed": 0, "indexed": 0, "failed": 0, "missing_files": 0}

        indexed = 0
        failed = 0
        missing_files = 0
        batch_recs: list[dict[str, Any]] = []
        batch_imgs: list[Image.Image] = []

        def _flush() -> None:
            nonlocal indexed, failed
            if not batch_recs:
                return
            try:
                self.add_gallery_images(batch_recs, batch_imgs)
                indexed += len(batch_recs)
            except Exception as exc:
                logger.warning("Reconcile batch failed (%d images): %s", len(batch_recs), exc)
                failed += len(batch_recs)
            finally:
                batch_recs.clear()
                batch_imgs.clear()

        for row in pending:
            path = Path(row["image_path"])
            if not path.is_file():
                missing_files += 1
                continue
            try:
                with Image.open(path) as im:
                    pil = ImageOps.exif_transpose(im).convert("RGB")
            except Exception:
                failed += 1
                continue
            batch_recs.append(
                {
                    "sku_id": row["sku_id"],
                    "packaging_type": row["packaging_type"],
                    "image_path": row["image_path"],
                    "filename": row["filename"],
                    "md5": row["md5"],
                }
            )
            batch_imgs.append(pil)
            if len(batch_recs) >= batch_size:
                _flush()
        _flush()
        return {
            "processed": len(pending),
            "indexed": indexed,
            "failed": failed,
            "missing_files": missing_files,
        }

    def remove_gallery_paths(self, image_paths: list[str]) -> None:
        drop = set(image_paths)
        if not drop:
            return
        if self.db is not None:
            self.db.remove_gallery_paths(list(drop))
            self.refresh_snapshot()
            return
        with self._legacy_write_lock:
            snap = self._snapshot
            keep = [i for i, entry in enumerate(snap.entries) if entry["image_path"] not in drop]
            if len(keep) == len(snap.entries):
                return
            if keep:
                vectors = snap.index.reconstruct_n(0, snap.index.ntotal)[keep].astype(np.float32)
            else:
                vectors = np.zeros((0, snap.embedding_dim), dtype=np.float32)
            new_entries = [
                {**snap.entries[i], "id": idx}
                for idx, i in enumerate(keep)
            ]
            fresh = _build_snapshot(
                version=snap.version + 1,
                vectors=vectors,
                entries=new_entries,
                model_id=snap.model_id,
                canvas_width=snap.canvas_width,
                canvas_height=snap.canvas_height,
                embedding_dim=snap.embedding_dim,
            )
            self._persist_legacy_snapshot(fresh)
            self._snapshot = fresh

    def rename_gallery_sku(
        self,
        sku_id: str,
        packaging_type: str,
        new_sku_id: str,
        new_packaging_type: str,
        path_map: dict[str, str],
        *,
        external_id: str | None = None,
        display_name: str | None = None,
    ) -> None:
        if self.db is not None:
            self.db.rename_sku(
                sku_id,
                packaging_type,
                new_sku_id,
                new_packaging_type,
                path_map,
                external_id=external_id,
                display_name=display_name,
            )
            self.refresh_snapshot()
            return
        with self._legacy_write_lock:
            snap = self._snapshot
            updated_entries = []
            for entry in snap.entries:
                item = dict(entry)
                if item["sku_id"] == sku_id and item["packaging_type"] == packaging_type:
                    item["sku_id"] = new_sku_id
                    item["packaging_type"] = new_packaging_type
                    mapped = path_map.get(item["image_path"])
                    if mapped:
                        item["image_path"] = mapped
                updated_entries.append(item)
            vectors = (
                snap.index.reconstruct_n(0, snap.index.ntotal).astype(np.float32)
                if snap.index.ntotal
                else np.zeros((0, snap.embedding_dim), dtype=np.float32)
            )
            fresh = _build_snapshot(
                version=snap.version + 1,
                vectors=vectors,
                entries=updated_entries,
                model_id=snap.model_id,
                canvas_width=snap.canvas_width,
                canvas_height=snap.canvas_height,
                embedding_dim=snap.embedding_dim,
            )
            self._persist_legacy_snapshot(fresh)
            self._snapshot = fresh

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
    # Shelf analysis (lock-free for remote GPU + persistent original-only storage)

    def analyze(
        self,
        image_bytes: bytes,
        *,
        client_key_id: int | None = None,
        client_name: str | None = None,
        source_filename: str | None = None,
        content_type: str = "image/jpeg",
    ) -> dict:
        cfg = self.config
        t_start = time.perf_counter()
        use_object_storage = self.storage is not None

        request_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        detections: list[dict] = []
        stage_timings: dict[str, float] = {}
        snap = self._get_snapshot()

        nested_dropped = 0
        ties_resolved = 0
        pre_stored_image_key: str | None = None

        if self.remote_gpu is not None:
            # --- Remote GPU mode: zero locks during RPC or object storage I/O ---
            t_decode = time.perf_counter()
            if use_object_storage:
                # Lightweight header check without decoding full RGB pixels on VPS!
                width, height = _probe_image_size(image_bytes)
                image = None
            else:
                data = np.frombuffer(image_bytes, dtype=np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Could not decode the uploaded file as an image.")
                height, width = image.shape[:2]
            decode_ms = (time.perf_counter() - t_decode) * 1000
            stage_timings["decode"] = round(decode_ms, 1)

            # For Serverless with presigned URLs enabled, store original first and pass URL.
            remote_image_url: str | None = None
            if use_object_storage and getattr(self.remote_gpu, "pass_image_url", False):
                assert self.storage is not None
                date_prefix = time.strftime("%Y/%m")
                ext = ".png" if content_type == "image/png" else (".webp" if content_type == "image/webp" else ".jpg")
                raw_key = f"scans/{date_prefix}/{request_id}{ext}"
                pre_stored_image_key = self.storage.put_bytes(raw_key, image_bytes, content_type=content_type)
                remote_image_url = self.storage.presigned_get_url(pre_stored_image_key, expires_s=300)

            remote_dets, remote_vectors, gpu_timings = self.remote_gpu.detect_and_embed(
                image_bytes,
                expected_model_id=snap.model_id,
                expected_canvas=(snap.canvas_width, snap.canvas_height),
                image_url=remote_image_url,
            )
            stage_timings.update(gpu_timings)
            detect_ms = float(gpu_timings.get("detect", 0.0))

            t_crop = time.perf_counter()
            kept_indices: list[int] = []
            crops_dir: Path | None = None
            out_dir: Path | None = None
            if not use_object_storage:
                out_dir = cfg.results_root / request_id
                crops_dir = out_dir / "crops"
                crops_dir.mkdir(parents=True, exist_ok=True)

            for idx, rdet in enumerate(remote_dets):
                x1, y1, x2, y2 = (int(v) for v in rdet["box"])
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(x1 + 1, min(x2, width))
                y2 = max(y1 + 1, min(y2, height))
                det_id = int(rdet.get("id", idx))
                conf = float(rdet.get("det_conf", 0.0))
                crop_name = f"{det_id:04d}_{conf:.2f}.jpg"

                if use_object_storage:
                    kept_indices.append(idx)
                    detections.append(
                        {
                            "id": det_id,
                            "packaging": None,
                            "det_conf": round(conf, 3),
                            "box": [x1, y1, x2, y2],
                            "crop_name": crop_name,
                            "crop_url": f"/api/scans/{request_id}/crops/{det_id}",
                        }
                    )
                else:
                    assert image is not None and crops_dir is not None
                    crop = image[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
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
                            "crop_name": crop_name,
                            "crop_url": f"/results/{request_id}/crops/{crop_name}",
                        }
                    )
            crop_write_ms = (time.perf_counter() - t_crop) * 1000

            # Refresh snapshot right before matching in case catalog changed during RPC.
            snap = self._get_snapshot()
            t_faiss = time.perf_counter()
            if detections:
                vectors = remote_vectors[kept_indices]
                detections, vectors, nested_dropped = deduplicate_nested_boxes(detections, vectors)
                if detections and vectors is not None:
                    self._match(detections, vectors, snap)
                    ties_resolved = resolve_size_sibling_ties(
                        detections, snap.sku_attrs, min_threshold=cfg.threshold
                    )
                    for d in detections:
                        d.pop("_top_packaging", None)
                        d.pop("_top_match_path", None)
            faiss_match_ms = (time.perf_counter() - t_faiss) * 1000

            stage_timings["crop_write"] = round(crop_write_ms, 1)
            stage_timings["faiss_match"] = round(faiss_match_ms, 1)
            recognize_ms = float(gpu_timings.get("embed", 0.0)) + faiss_match_ms
        else:
            # --- Local mode: Stage 1 detect -> crop -> Stage 2 embed + match ---
            t_decode = time.perf_counter()
            data = np.frombuffer(image_bytes, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Could not decode the uploaded file as an image.")
            height, width = image.shape[:2]
            decode_ms = (time.perf_counter() - t_decode) * 1000
            stage_timings["decode"] = round(decode_ms, 1)

            t0 = time.perf_counter()
            with self._infer_lock:
                results = self.detector.predict(source=image, **self._predict_kwargs())
            detect_ms = (time.perf_counter() - t0) * 1000

            t_crop = time.perf_counter()
            crop_pils: list[Image.Image] = []
            crop_paths: list[Path] = []
            out_dir = None if use_object_storage else (cfg.results_root / request_id)
            crops_dir = None if use_object_storage else (out_dir / "crops")
            if crops_dir is not None:
                crops_dir.mkdir(parents=True, exist_ok=True)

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

                    if use_object_storage:
                        ok, encoded = cv2.imencode(".jpg", crop)
                        if not ok:
                            continue
                        crop_pils.append(Image.open(io.BytesIO(encoded.tobytes())).convert("RGB"))
                        detections.append(
                            {
                                "id": i,
                                "packaging": None,
                                "det_conf": round(conf, 3),
                                "box": [x1, y1, x2, y2],
                                "crop_name": crop_name,
                                "crop_url": f"/api/scans/{request_id}/crops/{i}",
                            }
                        )
                    else:
                        assert crops_dir is not None
                        crop_path = crops_dir / crop_name
                        cv2.imwrite(str(crop_path), crop)
                        if not crop_path.is_file():
                            continue
                        crop_paths.append(crop_path)
                        detections.append(
                            {
                                "id": i,
                                "packaging": None,
                                "det_conf": round(conf, 3),
                                "box": [x1, y1, x2, y2],
                                "crop_name": crop_name,
                                "crop_url": f"/results/{request_id}/crops/{crop_name}",
                            }
                        )
            crop_write_ms = (time.perf_counter() - t_crop) * 1000

            t_embed = time.perf_counter()
            if use_object_storage:
                if crop_pils:
                    with self._infer_lock:
                        if str(cfg.device).startswith("cuda"):
                            import torch

                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        vectors = self.embedder.embed_pils(crop_pils, batch_size=cfg.batch_size)
                else:
                    vectors = np.zeros((0, snap.embedding_dim), dtype=np.float32)
            else:
                if crop_paths:
                    with self._infer_lock:
                        vectors = self.embedder.embed_paths(crop_paths, cfg.batch_size)
                else:
                    vectors = np.zeros((0, snap.embedding_dim), dtype=np.float32)
            embed_ms = (time.perf_counter() - t_embed) * 1000

            snap = self._get_snapshot()
            t_faiss = time.perf_counter()
            if detections:
                detections, vectors, nested_dropped = deduplicate_nested_boxes(detections, vectors)
                if detections and vectors is not None:
                    self._match(detections, vectors, snap)
                    ties_resolved = resolve_size_sibling_ties(
                        detections, snap.sku_attrs, min_threshold=cfg.threshold
                    )
                    for d in detections:
                        d.pop("_top_packaging", None)
                        d.pop("_top_match_path", None)
            faiss_match_ms = (time.perf_counter() - t_faiss) * 1000

            stage_timings["detect"] = round(detect_ms, 1)
            stage_timings["crop_write"] = round(crop_write_ms, 1)
            stage_timings["embed"] = round(embed_ms, 1)
            stage_timings["faiss_match"] = round(faiss_match_ms, 1)
            recognize_ms = embed_ms + faiss_match_ms

        # --- Aggregate counts --------------------------------------------
        gallery = {
            key: GalleryItem(
                g.sku_id,
                g.packaging_type,
                g.image_path,
                external_id=g.external_id,
                display_name=g.display_name,
            )
            for key, g in snap.sku_catalog.items()
        }
        by_sku_only = {g.sku_id: g for g in gallery.values()}
        recognized_total = 0
        unknown_total = 0
        low_margin_count = 0
        for det in detections:
            if det["status"] == "recognized":
                key = _catalog_key(det["sku_id"], det["packaging"])
                item = gallery.get(key)
                if item is not None:
                    item.count += 1
                    if det.get("similarity") is not None:
                        item.sim_sum += float(det["similarity"])
                    det["external_id"] = item.external_id
                    det["display_name"] = item.display_name
                recognized_total += 1
            else:
                unknown_total += 1
                if det.get("sku_id"):
                    best_item = (
                        gallery.get(_catalog_key(det["sku_id"], det["packaging"]))
                        if det.get("packaging")
                        else by_sku_only.get(det["sku_id"])
                    )
                    if best_item is not None:
                        det["best_display_name"] = best_item.display_name
                        det["best_external_id"] = best_item.external_id
                if det.get("reason") == "low_margin":
                    low_margin_count += 1
            ru = det.get("runner_up")
            if isinstance(ru, dict) and ru.get("sku_id"):
                ru_item = (
                    gallery.get(_catalog_key(ru["sku_id"], ru["packaging"]))
                    if ru.get("packaging")
                    else by_sku_only.get(ru["sku_id"])
                )
                if ru_item is not None:
                    ru["display_name"] = ru_item.display_name
                    ru["external_id"] = ru_item.external_id

        gallery_rows = [
            {
                "sku_id": g.sku_id,
                "external_id": g.external_id,
                "display_name": g.display_name,
                "packaging_type": g.packaging_type,
                "image_url": "/gallery-media/" + g.image_path,
                "count": g.count,
                "avg_confidence": round(g.sim_sum / g.count, 4) if g.count > 0 else None,
            }
            for g in sorted(
                gallery.values(),
                key=lambda g: (-g.count, (g.display_name or g.sku_id).lower(), g.packaging_type),
            )
        ]
        nonzero_counts = [
            {
                "sku_id": r["sku_id"],
                "external_id": r["external_id"],
                "display_name": r["display_name"],
                "packaging_type": r["packaging_type"],
                "count": r["count"],
                "avg_confidence": r["avg_confidence"],
            }
            for r in gallery_rows
            if r["count"] > 0
        ]
        summary = {
            "total_detections": len(detections),
            "recognized": recognized_total,
            "unknown": unknown_total,
        }

        unknown_ratio = round(unknown_total / len(detections), 4) if detections else 0.0
        quality_issues: list[str] = []
        if min(width, height) < 480:
            quality_issues.append("low_resolution")
        if len(detections) == 0:
            quality_issues.append("no_products_detected")
        elif unknown_ratio >= 0.30:
            quality_issues.append("high_unknown_ratio")
        if low_margin_count > 0:
            quality_issues.append("ambiguous_matches")
        needs_review = bool(quality_issues)
        quality = {
            "width": width,
            "height": height,
            "unknown_ratio": unknown_ratio,
            "low_margin_count": low_margin_count,
            "nested_boxes_dropped": nested_dropped,
            "size_ties_resolved": ties_resolved,
            "issues": quality_issues,
        }

        # --- Persist 1 original photo (object storage) OR legacy tmp/web --
        t_render = time.perf_counter()
        if use_object_storage:
            assert self.storage is not None
            if pre_stored_image_key is not None:
                image_key = pre_stored_image_key
            else:
                date_prefix = time.strftime("%Y/%m")
                ext = ".png" if content_type == "image/png" else (".webp" if content_type == "image/webp" else ".jpg")
                image_key = f"scans/{date_prefix}/{request_id}{ext}"
                image_key = self.storage.put_bytes(image_key, image_bytes, content_type=content_type)
            plain_url = f"/api/scans/{request_id}/image"
            annotated_url = f"/api/scans/{request_id}/image"
        else:
            assert out_dir is not None and image is not None
            plain_name = "plain.jpg"
            cv2.imwrite(str(out_dir / plain_name), image)
            annotated = _draw_annotated(image, detections)
            annotated_name = "annotated.jpg"
            cv2.imwrite(str(out_dir / annotated_name), annotated)
            self._prune_old_results(keep=request_id)
            plain_url = f"/results/{request_id}/{plain_name}"
            annotated_url = f"/results/{request_id}/{annotated_name}"
            image_key = f"{request_id}/{plain_name}"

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

        if self.db is not None and use_object_storage:
            assert self.storage is not None
            self.db.record_scan(
                scan_id=request_id,
                image_key=image_key,
                storage_backend=self.storage.backend_name,
                width=width,
                height=height,
                summary=summary,
                counts=nonzero_counts,
                detections=detections,
                timings_ms=timings_ms,
                needs_review=needs_review,
                quality=quality,
                client_key_id=client_key_id,
                client_name=client_name,
                source_filename=source_filename,
            )

        return {
            "request_id": request_id,
            "image": {
                "width": width,
                "height": height,
                "plain_url": plain_url,
                "annotated_url": annotated_url,
            },
            "summary": summary,
            "counts": nonzero_counts,
            "needs_review": needs_review,
            "quality": quality,
            "gallery": gallery_rows,
            "unknown_counts": {"unknown": unknown_total},
            "detections": detections,
            "timings_ms": timings_ms,
        }

    # ------------------------------------------------------------------ #

    def _match(self, detections: list[dict], vectors: np.ndarray, snap: GallerySnapshot) -> None:
        """Direct vectorized prototype matching across ALL catalog SKUs.

        Scores every crop against every SKU prototype in a single BLAS matrix multiply,
        eliminating the top-k image FAISS margin-bypass bug on imbalanced galleries.
        """
        cfg = self.config
        all_ranks = rank_skus_from_prototypes(
            vectors,
            snap.proto_matrix,
            list(snap.proto_keys),
            sku_match_paths=snap.sku_match_paths,
            top_n=10,
        )
        for det, sku_ranks in zip(detections, all_ranks):
            decision = decide_match(sku_ranks, cfg.threshold, cfg.margin)

            det["sku_id"] = decision["sku_id"]
            det["similarity"] = decision["similarity"]
            det["margin"] = decision["margin"]
            if decision["runner_up"] is not None:
                det["runner_up"] = decision["runner_up"]
            det["status"] = decision["status"]
            det["reason"] = decision["reason"]
            det["_top_packaging"] = decision.get("packaging_type")
            det["_top_match_path"] = decision.get("match_path")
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
            try:
                for f in old.rglob("*"):
                    if f.is_file():
                        f.unlink(missing_ok=True)
                for d in sorted(old.rglob("*"), reverse=True):
                    if d.is_dir():
                        d.rmdir()
                old.rmdir()
            except OSError:
                pass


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
