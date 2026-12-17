"""HTTP clients used by the VPS web app to call RunPod GPU inference.

Supports two remote GPU backends selected via `GPU_BACKEND`:
  1. `pod`        — Always-on RunPod GPU Pod running `gpu_worker.py` (`GPU_WORKER_URL` + `GPU_API_KEY`)
  2. `serverless` — Auto-scaling RunPod Serverless endpoint running `rp_handler.py`
                    (`RUNPOD_ENDPOINT_ID` + `RUNPOD_API_KEY`, with configurable `min_workers` on RunPod)

Features:
  - Bounded exponential-backoff retries on transient 502/503/504 and connection resets.
  - Hard `model_id` + `canvas` drift guard on every inference response (HTTP 503 fail-fast).
  - Automatic payload protection for RunPod Serverless's 10 MB JSON limit (either passes a
    presigned HTTPS URL when enabled, or resizes oversized photos to max 2048px JPEG Q90
    and rescales returned bounding boxes back to the original image dimensions).
  - Zero PyTorch / Ultralytics / Transformers dependencies.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageOps

from upload_utils import configure_image_safety

configure_image_safety()

logger = logging.getLogger("shelf-remote-gpu")

RETRYABLE_STATUS_CODES = {502, 503, 504}
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_S = 0.4
DEFAULT_SEND_MAX_SIDE = 2048
DEFAULT_SEND_QUALITY = 88
DEFAULT_WIRE_DTYPE = "float16"
SERVERLESS_INLINE_MAX_BYTES = 4_500_000  # ~6 MB base64, safely under RunPod's 10 MB cap
SERVERLESS_RESIZE_MAX_SIDE = 2048
SERVERLESS_EMBED_CHUNK = 16


def _default_http_limits() -> httpx.Limits:
    return httpx.Limits(
        max_keepalive_connections=10,
        max_connections=20,
        keepalive_expiry=60.0,
    )


def _normalize_wire_dtype(raw: str | None) -> str:
    clean = (raw or DEFAULT_WIRE_DTYPE).strip().lower()
    if clean in ("float16", "fp16", "f16"):
        return "float16"
    return "float32"


class RemoteGpuError(RuntimeError):
    """Raised when the remote GPU worker is unreachable, unauthorized, mismatched, or fails."""

    def __init__(self, message: str, *, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


def _decode_vectors_b64(
    encoded: str,
    count: int,
    dim: int,
    *,
    dtype: str = "float32",
) -> np.ndarray:
    if count <= 0:
        return np.zeros((0, dim), dtype=np.float32)
    raw = base64.b64decode(encoded)
    is_f16 = dtype.strip().lower() in ("float16", "fp16", "f16")
    elem_bytes = 2 if is_f16 else 4
    expected_bytes = count * dim * elem_bytes
    if len(raw) != expected_bytes:
        raise RemoteGpuError(
            f"Malformed embedding payload from GPU worker (got {len(raw)} bytes, expected {expected_bytes} for {dtype})."
        )
    if is_f16:
        return np.frombuffer(raw, dtype=np.float16).reshape(count, dim).astype(np.float32)
    return np.frombuffer(raw, dtype=np.float32).reshape(count, dim).copy()


def verify_worker_compatibility(
    data: dict[str, Any],
    *,
    expected_model_id: str | None = None,
    expected_canvas: tuple[int, int] | None = None,
) -> None:
    """Fail fast with HTTP 503 if GPU worker model_id or canvas drifts from the VPS gallery."""
    if expected_model_id:
        got_model = data.get("model_id")
        if got_model and str(got_model) != str(expected_model_id):
            raise RemoteGpuError(
                f"GPU worker model mismatch: worker uses {got_model!r} but VPS gallery uses "
                f"{expected_model_id!r}. Align EMBEDDER_MODEL_ID or rebuild the gallery.",
                status_code=503,
            )
    if expected_canvas is not None:
        canvas = data.get("canvas") or {}
        got_w = canvas.get("width")
        got_h = canvas.get("height")
        if got_w is not None and got_h is not None:
            if (int(got_w), int(got_h)) != (int(expected_canvas[0]), int(expected_canvas[1])):
                raise RemoteGpuError(
                    f"GPU worker canvas mismatch: worker uses {got_w}x{got_h} but VPS gallery uses "
                    f"{expected_canvas[0]}x{expected_canvas[1]}.",
                    status_code=503,
                )


def _prepare_rpc_image(
    image_bytes: bytes,
    *,
    max_side: int = DEFAULT_SEND_MAX_SIDE,
    quality: int = DEFAULT_SEND_QUALITY,
    max_bytes: int | None = None,
) -> tuple[bytes, float, float]:
    """Optionally downscale oversized shelf photos on the VPS before uploading to RunPod.

    Uses fast multi-threaded C++ OpenCV (cv2.imdecode + INTER_AREA + libjpeg-turbo)
    instead of single-threaded PIL BICUBIC + two-pass optimize=True (~4-5x faster on VPS CPU).
    Returns (payload_bytes, scale_x_to_orig, scale_y_to_orig).
    """
    if max_side <= 0 and (max_bytes is None or len(image_bytes) <= max_bytes):
        return image_bytes, 1.0, 1.0

    try:
        # Fast header-only probe (<1 ms): skip decoding pixels if already small enough.
        with Image.open(io.BytesIO(image_bytes)) as raw_im:
            exif = raw_im.getexif()
            orientation = exif.get(274, 1) if exif else 1
            orig_w, orig_h = raw_im.size
            if orientation in (5, 6, 7, 8):
                orig_w, orig_h = orig_h, orig_w

        long_side = max(orig_w, orig_h)
        needs_resize = max_side > 0 and long_side > max_side
        needs_recompress = max_bytes is not None and len(image_bytes) > max_bytes
        if not needs_resize and not needs_recompress:
            return image_bytes, 1.0, 1.0

        q = max(50, min(95, int(quality)))

        try:
            import cv2

            arr = np.frombuffer(image_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                h, w = img.shape[:2]
                if needs_resize and max(w, h) > max_side:
                    ratio = max_side / float(max(w, h))
                    new_w = max(1, int(round(w * ratio)))
                    new_h = max(1, int(round(h * ratio)))
                    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                else:
                    new_w, new_h = w, h

                ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    payload = enc.tobytes()
                    if max_bytes is not None and len(payload) > max_bytes:
                        ok2, enc2 = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                        if ok2:
                            payload = enc2.tobytes()
                    if not needs_resize and len(payload) >= len(image_bytes):
                        return image_bytes, 1.0, 1.0
                    return payload, w / float(new_w), h / float(new_h)
        except Exception:
            pass

        # Safe fallback to Pillow if OpenCV decode/encode fails on an exotic format.
        with Image.open(io.BytesIO(image_bytes)) as raw_im:
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
            orig_w, orig_h = im.size
            if needs_resize:
                ratio = max_side / float(max(orig_w, orig_h))
                new_w = max(1, int(round(orig_w * ratio)))
                new_h = max(1, int(round(orig_h * ratio)))
                im = im.resize((new_w, new_h), Image.BILINEAR)
            else:
                new_w, new_h = orig_w, orig_h

            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=q)
            payload = buf.getvalue()
            if max_bytes is not None and len(payload) > max_bytes:
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=78)
                payload = buf.getvalue()

            if not needs_resize and len(payload) >= len(image_bytes):
                return image_bytes, 1.0, 1.0
            return payload, orig_w / float(new_w), orig_h / float(new_h)
    except Exception:
        return image_bytes, 1.0, 1.0


def _prepare_serverless_image(
    image_bytes: bytes,
    *,
    max_bytes: int = SERVERLESS_INLINE_MAX_BYTES,
    max_side: int = SERVERLESS_RESIZE_MAX_SIDE,
) -> tuple[bytes, float, float]:
    """Ensure image bytes fit safely under RunPod Serverless's 10 MB JSON limit."""
    return _prepare_rpc_image(
        image_bytes,
        max_side=max_side,
        quality=90,
        max_bytes=max_bytes,
    )


def _rescale_detections(detections: list[dict], scale_x: float, scale_y: float) -> list[dict]:
    if scale_x == 1.0 and scale_y == 1.0:
        return detections
    out: list[dict] = []
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        out.append(
            {
                **det,
                "box": [
                    int(round(x1 * scale_x)),
                    int(round(y1 * scale_y)),
                    int(round(x2 * scale_x)),
                    int(round(y2 * scale_y)),
                ],
            }
        )
    return out


class RemoteGpuClient:
    """Synchronous httpx client for `gpu_worker.py` running on a RunPod GPU Pod."""

    backend_name: str = "pod"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float | None = None,
        transport: httpx.BaseTransport | None = None,
        max_retries: int | None = None,
        retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
        send_max_side: int | None = None,
        send_quality: int | None = None,
        wire_dtype: str | None = None,
    ) -> None:
        url = (base_url if base_url is not None else os.environ.get("GPU_WORKER_URL", "")).strip()
        if not url:
            raise ValueError("GPU_WORKER_URL is required for remote Pod GPU mode.")
        self.base_url = url.rstrip("/")
        self.api_key = (
            api_key if api_key is not None else os.environ.get("GPU_API_KEY", "")
        ).strip()
        read_timeout = (
            timeout_s
            if timeout_s is not None
            else float(os.environ.get("GPU_WORKER_TIMEOUT", "90"))
        )
        self.max_retries = (
            max_retries
            if max_retries is not None
            else int(os.environ.get("GPU_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)))
        )
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self.send_max_side = (
            int(send_max_side)
            if send_max_side is not None
            else int(os.environ.get("GPU_SEND_MAX_SIDE", str(DEFAULT_SEND_MAX_SIDE)))
        )
        self.send_quality = (
            int(send_quality)
            if send_quality is not None
            else int(os.environ.get("GPU_SEND_QUALITY", str(DEFAULT_SEND_QUALITY)))
        )
        self.wire_dtype = _normalize_wire_dtype(
            wire_dtype if wire_dtype is not None else os.environ.get("GPU_WIRE_DTYPE", DEFAULT_WIRE_DTYPE)
        )
        headers: dict[str, str] = {"X-Embedding-Dtype": self.wire_dtype}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(read_timeout, connect=15.0),
            limits=_default_http_limits(),
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _request_with_retry(self, method: str, path: str, **kwargs) -> httpx.Response:
        attempts = max(1, self.max_retries + 1)
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                response = self._client.request(method, path, **kwargs)
            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                    continue
                raise RemoteGpuError(
                    "GPU worker timed out while processing the request."
                ) from exc
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                    continue
                raise RemoteGpuError(
                    "GPU worker unavailable (is the RunPod Pod running?)."
                ) from exc

            if response.status_code in RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                logger.warning(
                    "GPU Pod returned HTTP %d on %s (attempt %d/%d); retrying...",
                    response.status_code,
                    path,
                    attempt + 1,
                    attempts,
                )
                time.sleep(self.retry_backoff_s * (2 ** attempt))
                continue
            return response
        raise RemoteGpuError(f"GPU worker failed after {attempts} attempts: {last_exc}")

    def _raise_for_response(self, response: httpx.Response) -> None:
        if response.is_success:
            return
        if response.status_code in (401, 403):
            raise RemoteGpuError(
                "GPU worker rejected the request (check GPU_API_KEY).",
                status_code=503,
            )
        detail = ""
        try:
            body = response.json()
            if isinstance(body, dict) and body.get("detail"):
                detail = f": {body['detail']}"
        except Exception:
            text = response.text.strip()
            if text:
                detail = f": {text[:200]}"
        raise RemoteGpuError(
            f"GPU worker returned HTTP {response.status_code}{detail}",
            status_code=503 if response.status_code >= 500 else response.status_code,
        )

    def health(self) -> dict:
        try:
            response = self._client.get("/health", timeout=10.0)
        except httpx.HTTPError as exc:
            raise RemoteGpuError(
                f"GPU worker unreachable ({exc.__class__.__name__}). Is the RunPod Pod running?"
            ) from exc
        self._raise_for_response(response)
        return {**response.json(), "backend": self.backend_name}

    def detect_and_embed(
        self,
        image_bytes: bytes,
        *,
        expected_model_id: str | None = None,
        expected_canvas: tuple[int, int] | None = None,
        image_url: str | None = None,
    ) -> tuple[list[dict], np.ndarray, dict]:
        t_resize = time.perf_counter()
        send_bytes, scale_x, scale_y = _prepare_rpc_image(
            image_bytes,
            max_side=self.send_max_side,
            quality=self.send_quality,
        )
        client_resize_ms = (time.perf_counter() - t_resize) * 1000

        t_rpc = time.perf_counter()
        response = self._request_with_retry(
            "POST",
            "/detect-and-embed",
            files={"file": ("shelf.jpg", send_bytes, "image/jpeg")},
        )
        rpc_total_ms = (time.perf_counter() - t_rpc) * 1000

        self._raise_for_response(response)
        data = response.json()
        verify_worker_compatibility(
            data,
            expected_model_id=expected_model_id,
            expected_canvas=expected_canvas,
        )
        detections = _rescale_detections(data.get("detections") or [], scale_x, scale_y)
        dim = int(data.get("embedding_dim") or 768)
        resp_dtype = str(data.get("embedding_dtype") or "float32")
        vectors = _decode_vectors_b64(
            data.get("embeddings_b64", ""),
            len(detections),
            dim,
            dtype=resp_dtype,
        )

        raw_t = data.get("timings_ms") or {}
        gpu_detect = float(raw_t.get("detect", 0.0))
        gpu_embed = float(raw_t.get("embed", 0.0))
        gpu_embed_prep = float(raw_t.get("embed_prep", 0.0))
        gpu_embed_gpu = float(raw_t.get("embed_gpu", 0.0))
        gpu_crop = float(raw_t.get("crop", 0.0))
        gpu_decode = float(raw_t.get("decode", 0.0))
        gpu_upload_read = float(raw_t.get("upload_read", 0.0))
        gpu_total = float(
            raw_t.get("total", gpu_upload_read + gpu_decode + gpu_detect + gpu_crop + gpu_embed)
        )
        network_ms = max(0.0, rpc_total_ms - gpu_total)

        timings: dict[str, float] = {
            "gpu_rpc_total": round(rpc_total_ms, 1),
            "network": round(network_ms, 1),
            "gpu_total": round(gpu_total, 1),
            "gpu_upload_read": round(gpu_upload_read, 1),
            "gpu_decode": round(gpu_decode, 1),
            "detect": round(gpu_detect, 1),
            "gpu_crop": round(gpu_crop, 1),
            "embed": round(gpu_embed, 1),
        }
        if scale_x != 1.0 or scale_y != 1.0:
            timings["client_resize"] = round(client_resize_ms, 1)
        if "embed_prep" in raw_t:
            timings["embed_prep"] = round(gpu_embed_prep, 1)
        if "embed_gpu" in raw_t:
            timings["embed_gpu"] = round(gpu_embed_gpu, 1)
        return detections, vectors, timings

    def embed_pils_with_timings(
        self,
        images: list[Image.Image],
        *,
        expected_model_id: str | None = None,
        expected_canvas: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        if not images:
            return np.zeros((0, 768), dtype=np.float32), {}

        t_enc = time.perf_counter()
        files = []
        for idx, image in enumerate(images):
            buf = io.BytesIO()
            image.convert("RGB").save(buf, format="JPEG", quality=95)
            files.append(("files", (f"img_{idx}.jpg", buf.getvalue(), "image/jpeg")))
        encode_ms = (time.perf_counter() - t_enc) * 1000

        t_rpc = time.perf_counter()
        response = self._request_with_retry("POST", "/embed", files=files)
        rpc_total_ms = (time.perf_counter() - t_rpc) * 1000

        self._raise_for_response(response)
        data = response.json()
        verify_worker_compatibility(
            data,
            expected_model_id=expected_model_id,
            expected_canvas=expected_canvas,
        )
        count = int(data.get("count", len(images)))
        dim = int(data.get("embedding_dim") or 768)
        resp_dtype = str(data.get("embedding_dtype") or "float32")
        vectors = _decode_vectors_b64(
            data.get("embeddings_b64", ""),
            count,
            dim,
            dtype=resp_dtype,
        )

        raw_t = data.get("timings_ms") or {}
        gpu_embed = float(raw_t.get("embed", data.get("embed_ms", 0.0)))
        gpu_decode = float(raw_t.get("decode", 0.0))
        gpu_upload_read = float(raw_t.get("upload_read", 0.0))
        gpu_total = float(raw_t.get("total", gpu_upload_read + gpu_decode + gpu_embed))
        network_ms = max(0.0, rpc_total_ms - gpu_total)

        timings = {
            "client_encode": round(encode_ms, 1),
            "gpu_rpc_total": round(rpc_total_ms, 1),
            "network": round(network_ms, 1),
            "gpu_total": round(gpu_total, 1),
            "embed": round(gpu_embed, 1),
        }
        return vectors, timings

    def embed_pils(
        self,
        images: list[Image.Image],
        *,
        expected_model_id: str | None = None,
        expected_canvas: tuple[int, int] | None = None,
    ) -> np.ndarray:
        vectors, _ = self.embed_pils_with_timings(
            images,
            expected_model_id=expected_model_id,
            expected_canvas=expected_canvas,
        )
        return vectors


PodGpuClient = RemoteGpuClient


class ServerlessGpuClient:
    """RunPod Serverless client calling `/v2/{endpoint_id}/runsync` with cold-start polling."""

    backend_name: str = "serverless"

    def __init__(
        self,
        endpoint_id: str | None = None,
        api_key: str | None = None,
        *,
        api_base: str | None = None,
        timeout_s: float | None = None,
        poll_interval_s: float = 0.5,
        pass_image_url: bool | None = None,
        max_retries: int | None = None,
        retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        ep = (endpoint_id if endpoint_id is not None else os.environ.get("RUNPOD_ENDPOINT_ID", "")).strip()
        if not ep:
            raise ValueError("RUNPOD_ENDPOINT_ID is required for RunPod Serverless mode.")
        key = (api_key if api_key is not None else os.environ.get("RUNPOD_API_KEY", "")).strip()
        if not key:
            raise ValueError("RUNPOD_API_KEY is required for RunPod Serverless mode.")

        base = (api_base or os.environ.get("RUNPOD_API_BASE", "https://api.runpod.ai/v2")).strip().rstrip("/")
        self.endpoint_id = ep
        self.base_url = f"{base}/{ep}"
        self.timeout_s = (
            float(timeout_s)
            if timeout_s is not None
            else float(os.environ.get("RUNPOD_TIMEOUT", os.environ.get("GPU_WORKER_TIMEOUT", "120")))
        )
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        if pass_image_url is None:
            raw_pass = os.environ.get("RUNPOD_PASS_IMAGE_URL", "0").strip().lower()
            self.pass_image_url = raw_pass in ("1", "true", "yes", "on")
        else:
            self.pass_image_url = bool(pass_image_url)
        self.max_retries = (
            max_retries
            if max_retries is not None
            else int(os.environ.get("GPU_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)))
        )
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self.send_max_side = int(os.environ.get("GPU_SEND_MAX_SIDE", str(SERVERLESS_RESIZE_MAX_SIDE)))
        self.wire_dtype = _normalize_wire_dtype(os.environ.get("GPU_WIRE_DTYPE", DEFAULT_WIRE_DTYPE))
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(min(self.timeout_s, 95.0), connect=15.0),
            limits=_default_http_limits(),
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _run_job(self, job_input: dict[str, Any]) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout_s
        attempts = max(1, self.max_retries + 1)
        response: httpx.Response | None = None

        for attempt in range(attempts):
            try:
                response = self._client.post("/runsync", json={"input": job_input})
            except httpx.TimeoutException as exc:
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                    continue
                raise RemoteGpuError("RunPod Serverless request timed out.") from exc
            except httpx.HTTPError as exc:
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                    continue
                raise RemoteGpuError(f"RunPod Serverless unreachable ({exc.__class__.__name__}).") from exc

            if response.status_code in RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                time.sleep(self.retry_backoff_s * (2 ** attempt))
                continue
            break

        assert response is not None
        if response.status_code in (401, 403):
            raise RemoteGpuError("RunPod Serverless rejected the request (check RUNPOD_API_KEY).", status_code=503)
        if not response.is_success:
            raise RemoteGpuError(
                f"RunPod Serverless returned HTTP {response.status_code}: {response.text[:200]}",
                status_code=503 if response.status_code >= 500 else response.status_code,
            )

        body = response.json()
        status = str(body.get("status") or "").upper()
        job_id = body.get("id")

        # Poll /status/{job_id} if a cold start pushed the job past /runsync's sync window.
        while status in ("IN_QUEUE", "IN_PROGRESS"):
            if time.monotonic() >= deadline:
                raise RemoteGpuError(
                    f"RunPod Serverless job {job_id} timed out after {self.timeout_s:.0f}s (status={status})."
                )
            if not job_id:
                raise RemoteGpuError("RunPod Serverless returned queued status without a job id.")
            time.sleep(self.poll_interval_s)
            try:
                poll_resp = self._client.get(f"/status/{job_id}", timeout=15.0)
            except httpx.HTTPError as exc:
                raise RemoteGpuError(f"Failed polling RunPod Serverless job {job_id}: {exc}") from exc
            if not poll_resp.is_success:
                raise RemoteGpuError(
                    f"RunPod Serverless status poll returned HTTP {poll_resp.status_code}."
                )
            body = poll_resp.json()
            status = str(body.get("status") or "").upper()

        if status != "COMPLETED":
            err = body.get("error") or status or "unknown error"
            raise RemoteGpuError(f"RunPod Serverless job failed: {err}")

        output = body.get("output")
        if not isinstance(output, dict):
            raise RemoteGpuError("Malformed RunPod Serverless output payload.")
        if output.get("error"):
            raise RemoteGpuError(f"GPU worker error: {output['error']}")
        return output

    def health(self) -> dict:
        try:
            resp = self._client.get("/health", timeout=10.0)
        except httpx.HTTPError as exc:
            raise RemoteGpuError(f"RunPod Serverless health check failed: {exc}") from exc
        if resp.status_code in (401, 403):
            raise RemoteGpuError("Invalid RUNPOD_API_KEY.", status_code=503)
        if not resp.is_success:
            raise RemoteGpuError(f"RunPod Serverless /health returned HTTP {resp.status_code}.")
        data = resp.json()
        workers = data.get("workers") or {}
        return {
            "status": "ok",
            "backend": self.backend_name,
            "endpoint_id": self.endpoint_id,
            "workers": workers,
            "jobs": data.get("jobs") or {},
        }

    def detect_and_embed(
        self,
        image_bytes: bytes,
        *,
        expected_model_id: str | None = None,
        expected_canvas: tuple[int, int] | None = None,
        image_url: str | None = None,
    ) -> tuple[list[dict], np.ndarray, dict]:
        t_rpc = time.perf_counter()
        scale_x = scale_y = 1.0

        if self.pass_image_url and image_url and image_url.startswith(("http://", "https://")):
            payload: dict[str, Any] = {
                "task": "detect_and_embed",
                "image_url": image_url,
                "wire_dtype": self.wire_dtype,
            }
        else:
            resized_bytes, scale_x, scale_y = _prepare_serverless_image(
                image_bytes,
                max_side=self.send_max_side,
            )
            payload = {
                "task": "detect_and_embed",
                "image_b64": base64.b64encode(resized_bytes).decode("ascii"),
                "wire_dtype": self.wire_dtype,
            }

        data = self._run_job(payload)
        rpc_total_ms = (time.perf_counter() - t_rpc) * 1000

        verify_worker_compatibility(
            data,
            expected_model_id=expected_model_id,
            expected_canvas=expected_canvas,
        )
        detections = _rescale_detections(data.get("detections") or [], scale_x, scale_y)
        dim = int(data.get("embedding_dim") or 768)
        resp_dtype = str(data.get("embedding_dtype") or "float32")
        vectors = _decode_vectors_b64(
            data.get("embeddings_b64", ""),
            len(detections),
            dim,
            dtype=resp_dtype,
        )

        raw_t = data.get("timings_ms") or {}
        gpu_detect = float(raw_t.get("detect", 0.0))
        gpu_embed = float(raw_t.get("embed", 0.0))
        gpu_crop = float(raw_t.get("crop", 0.0))
        gpu_decode = float(raw_t.get("decode", 0.0))
        gpu_total = float(raw_t.get("total", gpu_decode + gpu_detect + gpu_crop + gpu_embed))
        network_ms = max(0.0, rpc_total_ms - gpu_total)

        timings = {
            "gpu_rpc_total": round(rpc_total_ms, 1),
            "network": round(network_ms, 1),
            "gpu_total": round(gpu_total, 1),
            "gpu_upload_read": 0.0,
            "gpu_decode": round(gpu_decode, 1),
            "detect": round(gpu_detect, 1),
            "gpu_crop": round(gpu_crop, 1),
            "embed": round(gpu_embed, 1),
        }
        return detections, vectors, timings

    def embed_pils_with_timings(
        self,
        images: list[Image.Image],
        *,
        expected_model_id: str | None = None,
        expected_canvas: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        if not images:
            return np.zeros((0, 768), dtype=np.float32), {}

        t_enc = time.perf_counter()
        encoded_all: list[str] = []
        for image in images:
            buf = io.BytesIO()
            image.convert("RGB").save(buf, format="JPEG", quality=92)
            encoded_all.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        encode_ms = (time.perf_counter() - t_enc) * 1000

        t_rpc = time.perf_counter()
        vec_chunks: list[np.ndarray] = []
        gpu_embed_total = 0.0
        for start in range(0, len(encoded_all), SERVERLESS_EMBED_CHUNK):
            chunk = encoded_all[start : start + SERVERLESS_EMBED_CHUNK]
            data = self._run_job(
                {"task": "embed", "images_b64": chunk, "wire_dtype": self.wire_dtype}
            )
            verify_worker_compatibility(
                data,
                expected_model_id=expected_model_id,
                expected_canvas=expected_canvas,
            )
            dim = int(data.get("embedding_dim") or 768)
            count = int(data.get("count", len(chunk)))
            resp_dtype = str(data.get("embedding_dtype") or "float32")
            vec_chunks.append(
                _decode_vectors_b64(data.get("embeddings_b64", ""), count, dim, dtype=resp_dtype)
            )
            raw_t = data.get("timings_ms") or {}
            gpu_embed_total += float(raw_t.get("embed", data.get("embed_ms", 0.0)))

        rpc_total_ms = (time.perf_counter() - t_rpc) * 1000
        vectors = np.vstack(vec_chunks) if vec_chunks else np.zeros((0, 768), dtype=np.float32)
        timings = {
            "client_encode": round(encode_ms, 1),
            "gpu_rpc_total": round(rpc_total_ms, 1),
            "network": round(max(0.0, rpc_total_ms - gpu_embed_total), 1),
            "gpu_total": round(gpu_embed_total, 1),
            "embed": round(gpu_embed_total, 1),
        }
        return vectors, timings

    def embed_pils(
        self,
        images: list[Image.Image],
        *,
        expected_model_id: str | None = None,
        expected_canvas: tuple[int, int] | None = None,
    ) -> np.ndarray:
        vectors, _ = self.embed_pils_with_timings(
            images,
            expected_model_id=expected_model_id,
            expected_canvas=expected_canvas,
        )
        return vectors


def create_gpu_client_from_env() -> RemoteGpuClient | ServerlessGpuClient | None:
    """Create the configured remote GPU client based on GPU_BACKEND (`pod` | `serverless` | `local`)."""
    backend = os.environ.get("GPU_BACKEND", "").strip().lower()
    if backend == "local":
        return None
    if backend == "serverless":
        return ServerlessGpuClient()
    if backend == "pod":
        return RemoteGpuClient()

    # Auto-detect when GPU_BACKEND is unset: prefer Pod if GPU_WORKER_URL is set,
    # otherwise Serverless if RUNPOD_ENDPOINT_ID is set, otherwise local mode.
    if os.environ.get("GPU_WORKER_URL", "").strip():
        return RemoteGpuClient()
    if os.environ.get("RUNPOD_ENDPOINT_ID", "").strip():
        return ServerlessGpuClient()
    return None
