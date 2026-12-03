"""HTTP client used by the VPS web app to call the RunPod GPU inference worker.

Zero PyTorch / Ultralytics / Transformers dependencies — safe to run on a
lightweight CPU-only VPS with `requirements-vps.txt`.
"""

from __future__ import annotations

import base64
import io
import os

import httpx
import numpy as np
from PIL import Image


class RemoteGpuError(RuntimeError):
    """Raised when the remote GPU worker is unreachable, unauthorized, or fails."""

    def __init__(self, message: str, *, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


def _decode_vectors_b64(encoded: str, count: int, dim: int) -> np.ndarray:
    if count <= 0:
        return np.zeros((0, dim), dtype=np.float32)
    raw = base64.b64decode(encoded)
    expected_bytes = count * dim * 4
    if len(raw) != expected_bytes:
        raise RemoteGpuError(
            f"Malformed embedding payload from GPU worker (got {len(raw)} bytes, expected {expected_bytes})."
        )
    return np.frombuffer(raw, dtype=np.float32).reshape(count, dim).copy()


class RemoteGpuClient:
    """Thin synchronous httpx client for `gpu_worker.py` running on RunPod."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        url = (base_url if base_url is not None else os.environ.get("GPU_WORKER_URL", "")).strip()
        if not url:
            raise ValueError("GPU_WORKER_URL is required for remote GPU mode.")
        self.base_url = url.rstrip("/")
        self.api_key = (
            api_key if api_key is not None else os.environ.get("GPU_API_KEY", "")
        ).strip()
        read_timeout = (
            timeout_s
            if timeout_s is not None
            else float(os.environ.get("GPU_WORKER_TIMEOUT", "90"))
        )
        headers = {"X-API-Key": self.api_key} if self.api_key else {}
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(read_timeout, connect=15.0),
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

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
        return response.json()

    def detect_and_embed(self, image_bytes: bytes) -> tuple[list[dict], np.ndarray, dict]:
        try:
            response = self._client.post(
                "/detect-and-embed",
                files={"file": ("shelf.jpg", image_bytes, "image/jpeg")},
            )
        except httpx.TimeoutException as exc:
            raise RemoteGpuError(
                "GPU worker timed out while analyzing the shelf image."
            ) from exc
        except httpx.HTTPError as exc:
            raise RemoteGpuError(
                "GPU worker unavailable (is the RunPod Pod running?)."
            ) from exc

        self._raise_for_response(response)
        data = response.json()
        detections = data.get("detections") or []
        dim = int(data.get("embedding_dim") or 768)
        vectors = _decode_vectors_b64(data.get("embeddings_b64", ""), len(detections), dim)
        return detections, vectors, data.get("timings_ms") or {}

    def embed_pils(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, 768), dtype=np.float32)

        files = []
        for idx, image in enumerate(images):
            buf = io.BytesIO()
            image.convert("RGB").save(buf, format="JPEG", quality=95)
            files.append(("files", (f"img_{idx}.jpg", buf.getvalue(), "image/jpeg")))

        try:
            response = self._client.post("/embed", files=files)
        except httpx.TimeoutException as exc:
            raise RemoteGpuError("GPU worker timed out while embedding images.") from exc
        except httpx.HTTPError as exc:
            raise RemoteGpuError(
                "GPU worker unavailable (is the RunPod Pod running?)."
            ) from exc

        self._raise_for_response(response)
        data = response.json()
        count = int(data.get("count", len(images)))
        dim = int(data.get("embedding_dim") or 768)
        return _decode_vectors_b64(data.get("embeddings_b64", ""), count, dim)
