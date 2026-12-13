"""RunPod Serverless handler wrapping `GpuEngine` (Stage 1 YOLO + Stage 2 DINOv3).

Loads models ONCE at container startup so warm workers answer in <1s.
Supports three tasks in `job["input"]["task"]`:
  - `detect_and_embed`: accepts `image_b64` or `image_url`
  - `embed`:            accepts `images_b64` (list of base64 images, max 64)
  - `health`:           returns model_id, canvas, device, GPU name

Environment variables (same as `gpu_worker.py`):
    YOLO_WEIGHTS        Path to YOLO .pt weights (e.g. /runpod-volume/models/best.pt)
    EMBEDDER_MODEL      Path to DINOv3 folder (e.g. /runpod-volume/models/dinov3_sampler)
    EMBEDDER_MODEL_ID   Logical id matching VPS gallery (default: runs/dinov3_sampler)
"""

from __future__ import annotations

import base64
import logging
import time
from typing import Any

import httpx

from gpu_worker import MAX_EMBED_FILES, MAX_UPLOAD_BYTES, GpuEngine

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("rp-handler")

_engine: GpuEngine | None = None


def _get_engine() -> GpuEngine:
    global _engine
    if _engine is None:
        _engine = GpuEngine()
    return _engine


def _download_image_bounded(url: str, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    if not url.startswith(("http://", "https://")):
        raise ValueError("image_url must use http:// or https://")
    chunks: list[bytes] = []
    total = 0
    with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0), follow_redirects=True) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_bytes(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Remote image exceeds max size ({max_bytes // (1024 * 1024)} MB).")
                chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw:
        raise ValueError("Downloaded image is empty.")
    return raw


def handler(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    inp = job.get("input") or {}
    task = str(inp.get("task") or "detect_and_embed").strip().lower()
    eng = _get_engine()

    try:
        if task == "health":
            return {
                "status": "ok",
                "device": eng.device,
                "gpu": eng.gpu_name,
                "yolo_weights": eng.yolo_weights,
                "model_id": eng.model_id,
                "canvas": {"width": eng.canvas_w, "height": eng.canvas_h},
            }

        if task == "detect_and_embed":
            image_b64 = inp.get("image_b64")
            image_url = inp.get("image_url")
            if image_b64:
                raw = base64.b64decode(image_b64)
            elif image_url:
                raw = _download_image_bounded(str(image_url))
            else:
                return {"error": "Provide 'image_b64' or 'image_url' for detect_and_embed."}
            if not raw:
                return {"error": "Empty image payload."}
            if len(raw) > MAX_UPLOAD_BYTES:
                return {"error": "Image too large (max 25 MB)."}
            wire_dtype = str(inp.get("wire_dtype") or "float32")
            try:
                result = eng.detect_and_embed(raw, wire_dtype=wire_dtype)
            except TypeError:
                result = eng.detect_and_embed(raw)
            timings = result.setdefault("timings_ms", {})
            timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
            return result

        if task == "embed":
            items = inp.get("images_b64") or []
            if not isinstance(items, list) or not items:
                return {"error": "Provide a non-empty 'images_b64' list for embed."}
            if len(items) > MAX_EMBED_FILES:
                return {"error": f"Too many images (max {MAX_EMBED_FILES})."}
            payloads = [base64.b64decode(b64) for b64 in items]
            wire_dtype = str(inp.get("wire_dtype") or "float32")
            try:
                result = eng.embed_bytes_list(payloads, wire_dtype=wire_dtype)
            except TypeError:
                result = eng.embed_bytes_list(payloads)
            timings = result.setdefault("timings_ms", {})
            timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
            return result

        return {"error": f"Unknown task: {task!r}"}
    except Exception as exc:
        logger.exception("RunPod handler error on task=%s", task)
        return {"error": str(exc)}


if __name__ == "__main__":
    import runpod

    # Pre-load YOLO + DINOv3 onto GPU before accepting the first serverless job.
    _get_engine()
    runpod.serverless.start({"handler": handler})
