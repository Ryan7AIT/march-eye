"""Stateless GPU inference worker for RunPod (Stage 1 YOLO + Stage 2 DINOv3).

Designed to run on a RunPod GPU Pod (or any CUDA machine) while the FastAPI
web app, SQLite/FAISS gallery, auth, catalog, dashboard, and reports stay on a CPU VPS.

Run on RunPod:
    uvicorn gpu_worker:app --host 0.0.0.0 --port 8000 --workers 1

Environment variables:
    GPU_API_KEY          Shared secret required in X-API-Key header (required)
    YOLO_WEIGHTS         Path to YOLO .pt weights (default: runs/sku110k_s/weights/best.pt)
    EMBEDDER_MODEL       Path or HF id for DINOv3 (default: runs/dinov3_sampler)
    EMBEDDER_MODEL_ID    Logical model id matching VPS gallery (default: runs/dinov3_sampler)
    GPU_DEVICE           Optional device override, e.g. cuda or cpu (auto-detected)
    GPU_USE_AMP          Mixed precision mode: auto | bf16 | fp16 | 0 (default: auto)
                         - auto: bf16 on Ampere/Ada+ GPUs (>=8.0), fp16 on Turing (7.x), off on CPU
                         - bf16 / fp16: force 16-bit Tensor Core inference for DINOv3 + half=True YOLO
                         - 0 / off: force pure FP32 inference (safe fallback / A-B baseline)
    GPU_ATTN_IMPL        DINOv3 attention kernel: sdpa | eager | auto (default: sdpa)
                         - sdpa: PyTorch FlashAttention / cuDNN fused attention (fastest)
                         - eager: standard unfused attention (fallback)
    GPU_FAST_PREPROCESS  Fast C++ OpenCV letterbox + GPU-side normalization: 1 | 0 (default: 1)
                         - 1: skips 128x JPEG round-trip + Python PIL + CPU float32 processor
                         - 0: legacy PIL + AutoImageProcessor + JPEG round-trip path
    GPU_WIRE_DTYPE       Default embedding wire precision if client omits X-Embedding-Dtype:
                         float32 | float16 (default: float32 for backwards compatibility;
                         modern remote_gpu.py requests float16 per-call to halve response size)
    EMBED_BATCH_SIZE     DINOv3 batch size (auto: 64 on >=12 GB CUDA GPUs, 32 otherwise)
    YOLO_IMGSZ           Detector image size (default: 1024)
    YOLO_CONF            Detector confidence threshold (default: 0.45)
    YOLO_IOU             Detector NMS IoU threshold (default: 0.5)
    YOLO_MAX_DET         Max detections per shelf image (default: 700)
    CROP_PAD             Fractional box expansion before cropping (default: 0.05)
    GPU_SKIP_WARMUP      Set to "1" to skip startup warmup pass
"""

from __future__ import annotations

import base64
import hmac
import io
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager, nullcontext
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


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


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


def _letterbox_rgb_into(rgb: np.ndarray, dst: np.ndarray, width: int, height: int) -> None:
    """Fast C++ OpenCV letterbox writing an RGB crop into a pre-allocated (H, W, 3) uint8 slice."""
    h, w = rgb.shape[:2]
    scale = min(width / float(w), height / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    y0 = (height - new_h) // 2
    x0 = (width - new_w) // 2
    dst[y0 : y0 + new_h, x0 : x0 + new_w] = resized


def _resolve_wire_dtype(requested: str | None) -> str:
    raw = (requested or os.environ.get("GPU_WIRE_DTYPE", "float32")).strip().lower()
    if raw in ("float16", "fp16", "f16"):
        return "float16"
    return "float32"


def encode_vectors_b64(vectors: np.ndarray, *, dtype: str = "float32") -> str:
    np_dtype = np.float16 if dtype in ("float16", "fp16", "f16") else np.float32
    arr = np.ascontiguousarray(vectors, dtype=np_dtype)
    return base64.b64encode(arr.tobytes()).decode("ascii")


class GpuEngine:
    """Loads YOLO + DINOv3 once onto GPU and serves fast, thread-safe inference."""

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
        use_amp: str | None = None,
        attn_impl: str | None = None,
        fast_preprocess: bool | None = None,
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
        self.fast_preprocess = (
            fast_preprocess if fast_preprocess is not None else _env_bool("GPU_FAST_PREPROCESS", True)
        )

        requested_device = (device or os.environ.get("GPU_DEVICE", "")).strip()
        if requested_device:
            self.device = requested_device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested (%s) but unavailable; falling back to cpu", self.device)
            self.device = "cpu"

        self._is_cuda = self.device.startswith("cuda") and torch.cuda.is_available()

        # Resolve mixed-precision (AMP) dtype for Tensor Core speedup (L1).
        amp_mode = (use_amp if use_amp is not None else _env_str("GPU_USE_AMP", "auto")).strip().lower()
        self.amp_dtype = self._resolve_amp_dtype(amp_mode)
        self.amp_name = (
            "bf16"
            if self.amp_dtype == torch.bfloat16
            else ("fp16" if self.amp_dtype == torch.float16 else "fp32")
        )
        self.yolo_half = bool(self._is_cuda and self.amp_dtype is not None)

        # Auto-pick batch_size=64 on >=12 GB CUDA GPUs unless EMBED_BATCH_SIZE is explicitly set.
        env_batch = os.environ.get("EMBED_BATCH_SIZE", "").strip()
        if batch_size is not None:
            self.batch_size = max(1, int(batch_size))
        elif env_batch:
            self.batch_size = max(1, int(env_batch))
        else:
            self.batch_size = self._auto_batch_size()

        if not Path(self.yolo_weights).is_file():
            raise FileNotFoundError(f"Missing YOLO weights: {self.yolo_weights}")

        logger.info("Loading YOLO from %s on %s (half=%s)", self.yolo_weights, self.device, self.yolo_half)
        self.detector = YOLO(self.yolo_weights)

        # Load DINOv3 with SDPA fused attention when supported (L1).
        requested_attn = (attn_impl if attn_impl is not None else _env_str("GPU_ATTN_IMPL", "sdpa")).strip().lower()
        logger.info(
            "Loading DINOv3 from %s on %s (amp=%s, attn=%s, fast_preprocess=%s, batch=%d)",
            self.embedder_model,
            self.device,
            self.amp_name,
            requested_attn,
            self.fast_preprocess,
            self.batch_size,
        )
        embed_path = Path(self.embedder_model)
        if embed_path.is_dir() and not (embed_path / "config.json").is_file():
            found = sorted(p.name for p in embed_path.iterdir())[:10]
            raise FileNotFoundError(
                f"Missing config.json in embedder dir {self.embedder_model} (found: {found})"
            )
        if self.embedder_model.startswith("/") and not embed_path.exists():
            raise FileNotFoundError(f"Missing embedder directory: {self.embedder_model}")

        self.processor, mean, std, self._rescale_factor = self._load_processor(AutoImageProcessor)
        self.embedder, self.attn_impl = self._load_embedder(AutoModel, requested_attn)

        # Cache exact processor normalization constants on GPU for fast tensor preprocessing (L2).
        self._mean_t = torch.tensor(mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std_t = torch.tensor(std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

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

    def _resolve_amp_dtype(self, mode: str):
        torch = self._torch
        if not self._is_cuda or mode in ("0", "off", "false", "no", "fp32", "none"):
            return None
        if mode in ("bf16", "bfloat16"):
            return torch.bfloat16
        if mode in ("fp16", "float16", "half"):
            return torch.float16
        # auto / 1 / true: prefer bfloat16 on Ampere+ (compute capability >= 8.0), else float16.
        try:
            major, _minor = torch.cuda.get_device_capability(0)
            if major >= 8 and torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
        return torch.float16

    def _auto_batch_size(self) -> int:
        if self._is_cuda:
            try:
                total_gb = self._torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                if total_gb >= 12.0:
                    return 64
                if total_gb <= 4.0:
                    return 8
            except Exception:
                pass
        return 32

    def _load_processor(self, auto_proc_cls):
        """Load image processor across transformers 4.x/5.x (handles DINOv3ViTImageProcessor rename)."""
        processor = None
        try:
            processor = auto_proc_cls.from_pretrained(self.embedder_model)
        except ValueError as exc:
            # Checkpoints saved by transformers 5.x store "DINOv3ViTImageProcessor", whereas
            # transformers 4.56/4.57 only registers "DINOv3ViTImageProcessorFast".
            try:
                from transformers import DINOv3ViTImageProcessorFast

                processor = DINOv3ViTImageProcessorFast.from_pretrained(self.embedder_model)
                logger.info("Loaded DINOv3ViTImageProcessorFast fallback for %s", self.embedder_model)
            except Exception:
                if not self.fast_preprocess:
                    raise exc
                logger.warning(
                    "AutoImageProcessor unavailable (%s); reading preprocessor_config.json directly for fast GPU preprocessing.",
                    exc,
                )

        if processor is not None:
            mean = list(getattr(processor, "image_mean", (0.485, 0.456, 0.406)))
            std = list(getattr(processor, "image_std", (0.229, 0.224, 0.225)))
            rescale = float(getattr(processor, "rescale_factor", 1.0 / 255.0))
            return processor, mean, std, rescale

        cfg_path = Path(self.embedder_model) / "preprocessor_config.json"
        cfg: dict = {}
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        mean = list(cfg.get("image_mean", (0.485, 0.456, 0.406)))
        std = list(cfg.get("image_std", (0.229, 0.224, 0.225)))
        rescale = float(cfg.get("rescale_factor", 1.0 / 255.0))
        return None, mean, std, rescale

    def _load_embedder(self, auto_model_cls, requested_attn: str):
        if requested_attn and requested_attn != "auto":
            try:
                model = (
                    auto_model_cls.from_pretrained(
                        self.embedder_model,
                        attn_implementation=requested_attn,
                    )
                    .to(self.device)
                    .eval()
                )
                return model, requested_attn
            except Exception as exc:
                logger.warning(
                    "attn_implementation=%r unavailable (%s); falling back to model default.",
                    requested_attn,
                    exc,
                )
        model = auto_model_cls.from_pretrained(self.embedder_model).to(self.device).eval()
        return model, str(getattr(model.config, "_attn_implementation", "default"))

    def _sync_cuda(self) -> None:
        if self._is_cuda:
            self._torch.cuda.synchronize()

    def _autocast_ctx(self):
        if self._is_cuda and self.amp_dtype is not None:
            return self._torch.autocast(device_type="cuda", dtype=self.amp_dtype)
        return nullcontext()

    @property
    def gpu_name(self) -> str | None:
        if self._is_cuda:
            return str(self._torch.cuda.get_device_name(0))
        return None

    def _warmup(self) -> None:
        # Warm up square (1:1), portrait (3:4), and landscape (4:3) shapes so cuDNN
        # pre-compiles FP16 kernels at startup instead of stalling the first real phone photo.
        short = max(64, int(round(self.imgsz * 0.75)))
        for h, w in ((self.imgsz, self.imgsz), (self.imgsz, short), (short, self.imgsz)):
            dummy = np.zeros((h, w, 3), dtype=np.uint8)
            self.detector.predict(
                source=dummy,
                imgsz=self.imgsz,
                conf=self.det_conf,
                iou=self.det_iou,
                max_det=self.max_det,
                device=self.device,
                half=self.yolo_half,
                verbose=False,
            )
        self.embed_rgb_arrays([np.zeros((128, 128, 3), dtype=np.uint8)])
        self._sync_cuda()
        logger.info(
            "Warmup complete: device=%s gpu=%s amp=%s attn=%s fast_prep=%s batch=%d canvas=%dx%d dim=%d",
            self.device,
            self.gpu_name or "cpu",
            self.amp_name,
            self.attn_impl,
            self.fast_preprocess,
            self.batch_size,
            self.canvas_w,
            self.canvas_h,
            self.embedding_dim,
        )

    def embed_rgb_arrays(self, rgb_arrays: list[np.ndarray]) -> tuple[np.ndarray, float, float]:
        """Fast path (L1 + L2): C++ OpenCV letterbox -> uint8 PCIe copy -> GPU normalize + AMP DINOv3.

        Returns (vectors_float32, prep_ms, gpu_ms).
        """
        if not rgb_arrays:
            return np.zeros((0, self.embedding_dim), dtype=np.float32), 0.0, 0.0

        torch = self._torch
        out: list[np.ndarray] = []
        prep_ms = 0.0
        gpu_ms = 0.0

        with torch.inference_mode():
            for start in range(0, len(rgb_arrays), self.batch_size):
                batch = rgb_arrays[start : start + self.batch_size]
                t_prep = time.perf_counter()
                buf = np.zeros((len(batch), self.canvas_h, self.canvas_w, 3), dtype=np.uint8)
                for idx, rgb in enumerate(batch):
                    _letterbox_rgb_into(rgb, buf[idx], self.canvas_w, self.canvas_h)
                prep_ms += (time.perf_counter() - t_prep) * 1000

                t_gpu = time.perf_counter()
                # Copy uint8 (4x smaller than float32!) to GPU, then normalize on GPU.
                tensor = torch.from_numpy(buf).to(self.device, non_blocking=self._is_cuda)
                pixel_values = tensor.permute(0, 3, 1, 2).contiguous().to(dtype=torch.float32)
                pixel_values.mul_(self._rescale_factor)
                pixel_values.sub_(self._mean_t).div_(self._std_t)

                with self._autocast_ctx():
                    cls = self.embedder(pixel_values=pixel_values).last_hidden_state[:, 0]
                cls = cls.float()
                cls = cls / cls.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                out.append(cls.cpu().numpy().astype(np.float32))
                self._sync_cuda()
                gpu_ms += (time.perf_counter() - t_gpu) * 1000

        return np.vstack(out), prep_ms, gpu_ms

    def _embed_pils_legacy(self, images: list[Image.Image]) -> tuple[np.ndarray, float, float]:
        """Legacy path (GPU_FAST_PREPROCESS=0): PIL letterbox + AutoImageProcessor."""
        if not images:
            return np.zeros((0, self.embedding_dim), dtype=np.float32), 0.0, 0.0
        torch = self._torch
        out: list[np.ndarray] = []
        prep_ms = 0.0
        gpu_ms = 0.0

        with torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                batch = images[start : start + self.batch_size]
                t_prep = time.perf_counter()
                canvases = [_letterbox_rect(im, self.canvas_w, self.canvas_h) for im in batch]
                inputs = self.processor(
                    images=canvases,
                    return_tensors="pt",
                    do_resize=False,
                    do_center_crop=False,
                )
                prep_ms += (time.perf_counter() - t_prep) * 1000

                t_gpu = time.perf_counter()
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with self._autocast_ctx():
                    cls = self.embedder(**inputs).last_hidden_state[:, 0]
                cls = cls.float()
                cls = cls / cls.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                out.append(cls.cpu().numpy().astype(np.float32))
                self._sync_cuda()
                gpu_ms += (time.perf_counter() - t_gpu) * 1000

        return np.vstack(out), prep_ms, gpu_ms

    def embed_pils(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        if self.fast_preprocess:
            arrays = [np.asarray(im.convert("RGB"), dtype=np.uint8) for im in images]
            vecs, _, _ = self.embed_rgb_arrays(arrays)
            return vecs
        vecs, _, _ = self._embed_pils_legacy(images)
        return vecs

    def detect_and_embed(self, image_bytes: bytes, *, wire_dtype: str = "float32") -> dict:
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
                half=self.yolo_half,
                verbose=False,
            )
            self._sync_cuda()
            detect_ms = (time.perf_counter() - t0) * 1000

            t_crop = time.perf_counter()
            detections: list[dict] = []
            crop_rgbs: list[np.ndarray] = []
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
                    if self.fast_preprocess:
                        # Direct BGR->RGB slice: eliminates 128x JPEG encode/decode round-trip (L2).
                        crop_rgbs.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    else:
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
            if self.fast_preprocess:
                vectors, embed_prep_ms, embed_gpu_ms = self.embed_rgb_arrays(crop_rgbs)
            else:
                vectors, embed_prep_ms, embed_gpu_ms = self._embed_pils_legacy(crop_pils)
            self._sync_cuda()
            embed_ms = (time.perf_counter() - t1) * 1000

            dim = int(vectors.shape[1]) if vectors.ndim == 2 else self.embedding_dim
            effective_dtype = _resolve_wire_dtype(wire_dtype)
            return {
                "width": width,
                "height": height,
                "model_id": self.model_id,
                "canvas": {"width": self.canvas_w, "height": self.canvas_h},
                "embedding_dim": dim,
                "embedding_dtype": effective_dtype,
                "detections": detections,
                "embeddings_b64": encode_vectors_b64(vectors, dtype=effective_dtype),
                "timings_ms": {
                    "decode": round(decode_ms, 1),
                    "detect": round(detect_ms, 1),
                    "crop": round(crop_ms, 1),
                    "embed_prep": round(embed_prep_ms, 1),
                    "embed_gpu": round(embed_gpu_ms, 1),
                    "embed": round(embed_ms, 1),
                },
            }

    def embed_bytes_list(self, payloads: list[bytes], *, wire_dtype: str = "float32") -> dict:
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
            if self.fast_preprocess:
                arrays = [np.asarray(im, dtype=np.uint8) for im in pils]
                vectors, embed_prep_ms, embed_gpu_ms = self.embed_rgb_arrays(arrays)
            else:
                vectors, embed_prep_ms, embed_gpu_ms = self._embed_pils_legacy(pils)
            self._sync_cuda()
            embed_ms = (time.perf_counter() - t0) * 1000
            dim = int(vectors.shape[1]) if vectors.ndim == 2 else self.embedding_dim
            effective_dtype = _resolve_wire_dtype(wire_dtype)
            return {
                "model_id": self.model_id,
                "canvas": {"width": self.canvas_w, "height": self.canvas_h},
                "count": int(vectors.shape[0]),
                "embedding_dim": dim,
                "embedding_dtype": effective_dtype,
                "embeddings_b64": encode_vectors_b64(vectors, dtype=effective_dtype),
                "embed_ms": round(embed_ms, 1),
                "timings_ms": {
                    "decode": round(decode_ms, 1),
                    "embed_prep": round(embed_prep_ms, 1),
                    "embed_gpu": round(embed_gpu_ms, 1),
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
        "amp": getattr(eng, "amp_name", None) if eng is not None else None,
        "attn_impl": getattr(eng, "attn_impl", None) if eng is not None else None,
        "fast_preprocess": getattr(eng, "fast_preprocess", None) if eng is not None else None,
        "batch_size": getattr(eng, "batch_size", None) if eng is not None else None,
        "yolo_weights": eng.yolo_weights if eng is not None else None,
        "model_id": eng.model_id if eng is not None else None,
        "canvas": {"width": eng.canvas_w, "height": eng.canvas_h} if eng is not None else None,
    }


def _call_detect_and_embed(eng: GpuEngine, raw: bytes, wire_dtype: str) -> dict:
    try:
        return eng.detect_and_embed(raw, wire_dtype=wire_dtype)
    except TypeError:
        # Backwards compatibility with test doubles implementing detect_and_embed(raw)
        return eng.detect_and_embed(raw)


def _call_embed_bytes(eng: GpuEngine, payloads: list[bytes], wire_dtype: str) -> dict:
    try:
        return eng.embed_bytes_list(payloads, wire_dtype=wire_dtype)
    except TypeError:
        return eng.embed_bytes_list(payloads)


@app.post("/detect-and-embed", dependencies=[Depends(verify_api_key)])
async def detect_and_embed(
    file: UploadFile = File(...),
    x_embedding_dtype: str | None = Header(default=None),
):
    t_req = time.perf_counter()
    eng = _require_engine()
    raw = await _read_upload_bounded(file, MAX_UPLOAD_BYTES)
    upload_read_ms = (time.perf_counter() - t_req) * 1000
    if not raw:
        raise HTTPException(400, "Empty image.")
    wire_dtype = _resolve_wire_dtype(x_embedding_dtype)
    try:
        result = await anyio.to_thread.run_sync(_call_detect_and_embed, eng, raw, wire_dtype)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    total_ms = (time.perf_counter() - t_req) * 1000
    timings = result.setdefault("timings_ms", {})
    timings["upload_read"] = round(upload_read_ms, 1)
    timings["total"] = round(total_ms, 1)
    logger.info(
        "GPU detect-and-embed size=%dB %dx%d dets=%d dtype=%s | total=%.0fms "
        "[read=%.0fms decode=%.0fms detect=%.0fms crop=%.0fms prep=%.0fms gpu=%.0fms embed=%.0fms]",
        len(raw),
        result.get("width", 0),
        result.get("height", 0),
        len(result.get("detections") or []),
        result.get("embedding_dtype", wire_dtype),
        total_ms,
        upload_read_ms,
        timings.get("decode", 0.0),
        timings.get("detect", 0.0),
        timings.get("crop", 0.0),
        timings.get("embed_prep", 0.0),
        timings.get("embed_gpu", 0.0),
        timings.get("embed", 0.0),
    )
    return result


@app.post("/embed", dependencies=[Depends(verify_api_key)])
async def embed(
    files: list[UploadFile] = File(...),
    x_embedding_dtype: str | None = Header(default=None),
):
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
    wire_dtype = _resolve_wire_dtype(x_embedding_dtype)
    try:
        result = await anyio.to_thread.run_sync(_call_embed_bytes, eng, payloads, wire_dtype)
    except Exception as exc:
        raise HTTPException(400, f"Invalid image: {exc}")
    total_ms = (time.perf_counter() - t_req) * 1000
    timings = result.setdefault("timings_ms", {})
    timings["upload_read"] = round(upload_read_ms, 1)
    timings["total"] = round(total_ms, 1)
    logger.info(
        "GPU embed imgs=%d size=%dB dtype=%s | total=%.0fms [read=%.0fms decode=%.0fms prep=%.0fms gpu=%.0fms embed=%.0fms]",
        len(payloads),
        total_bytes,
        result.get("embedding_dtype", wire_dtype),
        total_ms,
        upload_read_ms,
        timings.get("decode", 0.0),
        timings.get("embed_prep", 0.0),
        timings.get("embed_gpu", 0.0),
        timings.get("embed", 0.0),
    )
    return result
