"""Shared upload bounds, CORS parsing, and image-bomb safety helpers.

Zero GPU/ML dependencies — safe to import on both the CPU VPS and GPU worker.
"""

from __future__ import annotations

import os
from typing import Iterable

from fastapi import HTTPException, UploadFile
from PIL import Image

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_BATCH_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB chunks

# Guard Pillow against decompression bombs while permitting high-res phone photos (~40 MP).
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def configure_image_safety(max_pixels: int = MAX_IMAGE_PIXELS) -> None:
    """Apply Pillow decompression-bomb protection."""
    Image.MAX_IMAGE_PIXELS = max_pixels


async def read_upload_bounded(
    upload: UploadFile,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    chunk_size: int = UPLOAD_CHUNK_BYTES,
    allow_empty: bool = False,
) -> bytes:
    """Read a FastAPI UploadFile in chunks and abort immediately if it exceeds max_bytes."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            mb = max_bytes // (1024 * 1024)
            raise HTTPException(413, f"File too large (max {mb} MB)")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data and not allow_empty:
        raise HTTPException(400, "Empty file")
    return data


def parse_csv_env(name: str, default: Iterable[str] = ()) -> list[str]:
    """Parse a comma-separated environment variable into trimmed non-empty entries."""
    raw = os.environ.get(name, "")
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items if items else list(default)


def get_cors_origins() -> list[str]:
    """Return allowed CORS origins from CORS_ALLOWED_ORIGINS (empty = same-origin only)."""
    return parse_csv_env("CORS_ALLOWED_ORIGINS")
