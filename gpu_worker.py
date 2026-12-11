"""Stateless GPU inference worker for RunPod (Stage 1 YOLO + Stage 2 DINOv3).

Designed to run on a RunPod GPU Pod (or any CUDA machine) while the FastAPI
web app, FAISS gallery, auth, catalog, dashboard, and reports stay on a CPU VPS.

Run on RunPod:
    uvicorn gpu_worker:app --host 0.0.0.0 --port 8000 --workers 1

Environment variables:
    GPU_API_KEY         Shared secret required in X-API-Key header (required)
    YOLO_WEIGHTS        Path to YOLO .pt weights (default: runs/sku110k_s/weights/best.pt)
    EMBEDDER_MODEL      Path or HF id for DINOv3 (default: runs/dinov3_ft)
    EMBEDDER_MODEL_ID   Logical model id matching gallery/metadata.json (default: runs/dinov3_ft)
    GPU_DEVICE          Optional device override, e.g. cuda or cpu (auto-detected)
    YOLO_IMGSZ          Detector image size (default: 1024)
    YOLO_CONF           Detector confidence threshold (default: 0.45)
    YOLO_IOU            Detector NMS IoU threshold (default: 0.5)
    YOLO_MAX_DET        Max detections per shelf image (default: 700)
    CROP_PAD            Fractional box expansion before cropping (default: 0.05)
    EMBED_BATCH_SIZE    DINOv3 batch size (default: 32)
    GPU_SKIP_WARMUP     Set to "1" to skip startup warmup pass
"""

from __future__ import annotations

import base64
import hmac
import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from PIL import Image, ImageOps

logger = logging.getLogger("gpu-worker")

CANVAS_W_TARGET = 224
CANVAS_H_TARGET = 644
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_BATCH_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_EMBED_FILES = 64
UPLOAD_CHUNK_BYTES = 1024 * 1024

# Prevent Pillow decompression bombs while permitting high-resolution phone photos (~40 MP).
Image.MAX_IMAGE_PIXELS = 40_000_000


async def _read_upload_bounded(
    upload: UploadFile,
    max_bytes: int = MAX_UPLOAD_BYTES,
    label: str | None = None,
) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            suffix = f": {label}" if label else ""
            raise HTTPException(413, f"File too large (max {max_bytes // (1024 * 1024)} MB){suffix}")
        chunks.append(chunk)
    return b"".join(chunks)


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default).strip() or default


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


def _letterbox_rect(image: Image.Image, width: int, height: int) -> Image.Image:
    image = image.convert("RGB")
    scale = min(width / image.width, height / image.height)
    new_w = max(1, int(round(image.width * scale)))
    new_h = max(1, int(round(image.height * scale)))
    resized = image.resize((new_w, new_h), Image.BICUBIC)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(resized, ((width - new_w) // 2, (height - new_h) // 2))
    return canvas


def encode_vectors_b64(vectors: np.ndarray) -> str:
    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    return base64.b64encode(arr.tobytes()).decode("ascii")


class GpuEngine:
    """Loads YOLO + DINOv3 once onto GPU and serves thread-safe inference."""

    def __init__(
        self,
        *,
        yolo_weights: str | None = None,
        embedder_model: str | None = None,
        embedder_model_id: str | None = None,
        device: str | None = None,
        imgsz: int | None = None,
        det_conf: float | None = None,
        det_iou: float | None = None,
        max_det: int | None = None,
        pad: float | None = None,
        batch_size: int | None = None,
        skip_warmup: bool | None = None,
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel
        from ultralytics import YOLO

        self._torch = torch
        self._lock = threading.Lock()

        self.yolo_weights = yolo_weights or _env_str("YOLO_WEIGHTS", "runs/sku110k_s/weights/best.pt")
        self.embedder_model = embedder_model or _env_str("EMBEDDER_MODEL", "runs/dinov3_sampler")
        self.model_id = embedder_model_id or _env_str("EMBEDDER_MODEL_ID", "runs/dinov3_sampler")
        self.imgsz = imgsz if imgsz is not None else int(os.environ.get("YOLO_IMGSZ", "1024"))
        self.det_conf = det_conf if det_conf is not None else float(os.environ.get("YOLO_CONF", "0.45"))
        self.det_iou = det_iou if det_iou is not None else float(os.environ.get("YOLO_IOU", "0.5"))
        self.max_det = max_det if max_det is not None else int(os.environ.get("YOLO_MAX_DET", "700"))
        self.pad = pad if pad is not None else float(os.environ.get("CROP_PAD", "0.05"))
        self.batch_size = batch_size if batch_size is not None else int(os.environ.get("EMBED_BATCH_SIZE", "32"))

        requested_device = (device or os.environ.get("GPU_DEVICE", "")).strip()
        if requested_device:
            self.device = requested_device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested (%s) but unavailable; falling back to cpu", self.device)
            self.device = "cpu"

        if not Path(self.yolo_weights).is_file():
            raise FileNotFoundError(f"Missing YOLO weights: {self.yolo_weights}")

        logger.info("Loading YOLO from %s on %s", self.yolo_weights, self.device)
        self.detector = YOLO(self.yolo_weights)

        logger.info("Loading DINOv3 from %s on %s", self.embedder_model, self.device)
        self.processor = AutoImageProcessor.from_pretrained(self.embedder_model)
        self.embedder = AutoModel.from_pretrained(self.embedder_model).to(self.device).eval()

        patch = getattr(self.embedder.config, "patch_size", 14)
        if isinstance(patch, (list, tuple)):
            patch = patch[0]
        self.patch_size = int(patch)
        self.canvas_w = CANVAS_W_TARGET - (CANVAS_W_TARGET % self.patch_size)
        self.canvas_h = CANVAS_H_TARGET - (CANVAS_H_TARGET % self.patch_size)
        self.embedding_dim = int(getattr(self.embedder.config, "hidden_size", 768))

        do_skip = skip_warmup if skip_warmup is not None else os.environ.get("GPU_SKIP_WARMUP", "") == "1"
        if not do_skip:
            self._warmup()

    def _sync_cuda(self) -> None:
        if self.device.startswith("cuda") and self._torch.cuda.is_available():
            self._torch.cuda.synchronize()

    @property
    def gpu_name(self) -> str | None:
        if self.device.startswith("cuda") and self._torch.cuda.is_available():
            return str(self._torch.cuda.get_device_name(0))
        return None

    def _warmup(self) -> None:
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.detector.predict(
            source=dummy,
            imgsz=self.imgsz,
            conf=self.det_conf,
            iou=self.det_iou,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        self.embed_pils([Image.fromarray(dummy)])
        self._sync_cuda()
        logger.info(
            "Warmup complete: device=%s gpu=%s canvas=%dx%d dim=%d",
            self.device,
            self.gpu_name or "cpu",
            self.canvas_w,
            self.canvas_h,
            self.embedding_dim,
        )

    def embed_pils(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        out: list[np.ndarray] = []
        with self._torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                batch = images[start : start + self.batch_size]
                canvases = [_letterbox_rect(im, self.canvas_w, self.canvas_h) for im in batch]
                inputs = self.processor(
                    images=canvases,
                    return_tensors="pt",
                    do_resize=False,
                    do_center_crop=False,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                cls = self.embedder(**inputs).last_hidden_state[:, 0].float()
                cls = cls / cls.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                out.append(cls.cpu().numpy().astype(np.float32))
        return np.vstack(out)

    def detect_and_embed(self, image_bytes: bytes) -> dict:
        with self._lock:
            t_decode = time.perf_counter()
            data = np.frombuffer(image_bytes, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Could not decode the uploaded file as an image.")
            height, width = image.shape[:2]
            decode_ms = (time.perf_counter() - t_decode) * 1000

            t0 = time.perf_counter()
            results = self.detector.predict(
                source=image,
                imgsz=self.imgsz,
                conf=self.det_conf,
                iou=self.det_iou,
                max_det=self.max_det,
                device=self.device,
                verbose=False,
            )
            self._sync_cuda()
            detect_ms = (time.perf_counter() - t0) * 1000

            t_crop = time.perf_counter()
            detections: list[dict] = []
            crop_pils: list[Image.Image] = []
            boxes = results[0].boxes
            if boxes is not None:
                for i, box in enumerate(boxes):
                    x1f, y1f, x2f, y2f = box.xyxy[0].tolist()
                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = _expand_box(x1f, y1f, x2f, y2f, self.pad, width, height)
                    crop = image[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    # Match pipeline.py JPEG round-trip so embeddings match local mode.
                    ok, encoded = cv2.imencode(".jpg", crop)
                    if not ok:
                        continue
                    crop_pils.append(Image.open(io.BytesIO(encoded.tobytes())).convert("RGB"))
                    detections.append(
                        {
                            "id": i,
                            "det_conf": round(conf, 3),
                            "box": [x1, y1, x2, y2],
                        }
                    )
            crop_ms = (time.perf_counter() - t_crop) * 1000

            t1 = time.perf_counter()
            vectors = self.embed_pils(crop_pils)
            self._sync_cuda()
            embed_ms = (time.perf_counter() - t1) * 1000

            dim = int(vectors.shape[1]) if vectors.ndim == 2 else self.embedding_dim
            return {
                "width": width,
                "height": height,
                "model_id": self.model_id,
                "canvas": {"width": self.canvas_w, "height": self.canvas_h},
                "embedding_dim": dim,
                "detections": detections,
                "embeddings_b64": encode_vectors_b64(vectors),
                "timings_ms": {
                    "decode": round(decode_ms, 1),
                    "detect": round(detect_ms, 1),
                    "crop": round(crop_ms, 1),
                    "embed": round(embed_ms, 1),
                },
            }

    def embed_bytes_list(self, payloads: list[bytes]) -> dict:
        with self._lock:
            t_decode = time.perf_counter()
            pils: list[Image.Image] = []
            for raw in payloads:
                im = Image.open(io.BytesIO(raw))
                im = ImageOps.exif_transpose(im)
                im.load()
                pils.append(im.convert("RGB"))
            decode_ms = (time.perf_counter() - t_decode) * 1000

            t0 = time.perf_counter()
            vectors = self.embed_pils(pils)
            self._sync_cuda()
            embed_ms = (time.perf_counter() - t0) * 1000
            dim = int(vectors.shape[1]) if vectors.ndim == 2 else self.embedding_dim
            return {
                "model_id": self.model_id,
                "canvas": {"width": self.canvas_w, "height": self.canvas_h},
                "count": int(vectors.shape[0]),
                "embedding_dim": dim,
                "embeddings_b64": encode_vectors_b64(vectors),
                "embed_ms": round(embed_ms, 1),
                "timings_ms": {
                    "decode": round(decode_ms, 1),
                    "embed": round(embed_ms, 1),
                },
            }


engine: GpuEngine | None = None


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("GPU_API_KEY", "").strip()
    if not expected:
        raise HTTPException(500, "GPU_API_KEY is not configured on the GPU worker.")
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(401, "Invalid or missing X-API-Key.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if engine is None:
        engine = GpuEngine()
    app.state.engine = engine
    yield
    engine = None
    app.state.engine = None


app = FastAPI(title="Shelf GPU Inference Worker", lifespan=lifespan)


def _require_engine() -> GpuEngine:
    if engine is None:
        raise HTTPException(503, "GPU engine is still loading.")
    return engine


@app.get("/health")
def health():
    eng = engine
    return {
        "status": "ok" if eng is not None else "loading",
        "device": eng.device if eng is not None else None,
        "gpu": eng.gpu_name if eng is not None else None,
        "yolo_weights": eng.yolo_weights if eng is not None else None,
        "model_id": eng.model_id if eng is not None else None,
        "canvas": {"width": eng.canvas_w, "height": eng.canvas_h} if eng is not None else None,
    }


@app.post("/detect-and-embed", dependencies=[Depends(verify_api_key)])
async def detect_and_embed(file: UploadFile = File(...)):
    t_req = time.perf_counter()
    eng = _require_engine()
    raw = await _read_upload_bounded(file, MAX_UPLOAD_BYTES)
    upload_read_ms = (time.perf_counter() - t_req) * 1000
    if not raw:
        raise HTTPException(400, "Empty image.")
    try:
        result = await anyio.to_thread.run_sync(eng.detect_and_embed, raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    total_ms = (time.perf_counter() - t_req) * 1000
    timings = result.setdefault("timings_ms", {})
    timings["upload_read"] = round(upload_read_ms, 1)
    timings["total"] = round(total_ms, 1)
    logger.info(
        "GPU detect-and-embed size=%dB %dx%d dets=%d | total=%.0fms [read=%.0fms decode=%.0fms detect=%.0fms crop=%.0fms embed=%.0fms]",
        len(raw),
        result.get("width", 0),
        result.get("height", 0),
        len(result.get("detections") or []),
        total_ms,
        upload_read_ms,
        timings.get("decode", 0.0),
        timings.get("detect", 0.0),
        timings.get("crop", 0.0),
        timings.get("embed", 0.0),
    )
    return result


@app.post("/embed", dependencies=[Depends(verify_api_key)])
async def embed(files: list[UploadFile] = File(...)):
    t_req = time.perf_counter()
    eng = _require_engine()
    if not files:
        raise HTTPException(400, "No files provided.")
    if len(files) > MAX_EMBED_FILES:
        raise HTTPException(400, f"Too many files (max {MAX_EMBED_FILES}).")
    payloads: list[bytes] = []
    total_bytes = 0
    for upload in files:
        remaining = MAX_BATCH_UPLOAD_BYTES - total_bytes
        if remaining <= 0:
            raise HTTPException(413, "Batch upload too large (max 100 MB total).")
        raw = await _read_upload_bounded(
            upload,
            min(MAX_UPLOAD_BYTES, remaining),
            label=upload.filename,
        )
        if not raw:
            raise HTTPException(400, f"Empty file: {upload.filename}")
        payloads.append(raw)
        total_bytes += len(raw)
    upload_read_ms = (time.perf_counter() - t_req) * 1000
    try:
        result = await anyio.to_thread.run_sync(eng.embed_bytes_list, payloads)
    except Exception as exc:
        raise HTTPException(400, f"Invalid image: {exc}")
    total_ms = (time.perf_counter() - t_req) * 1000
    timings = result.setdefault("timings_ms", {})
    timings["upload_read"] = round(upload_read_ms, 1)
    timings["total"] = round(total_ms, 1)
    logger.info(
        "GPU embed imgs=%d size=%dB | total=%.0fms [read=%.0fms decode=%.0fms embed=%.0fms]",
        len(payloads),
        total_bytes,
        total_ms,
        upload_read_ms,
        timings.get("decode", 0.0),
        timings.get("embed", 0.0),
    )
    return result
