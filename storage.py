"""Parametrable binary object storage for shelf scan photos.

Supports three configurable backends selected via `STORAGE_BACKEND`:
  1. `local`        (default) Bounded local directory (`STORAGE_LOCAL_DIR`, default `data/scans`)
  2. `s3`           S3-compatible object store (Cloudflare R2 / AWS S3 / MinIO)
  3. `cold-storage` Company storage server (`cold-storage`), supporting 4 transport protocols
                    via `COLD_STORAGE_PROTOCOL`:
                      - `mount` (default if `COLD_STORAGE_PATH` is set): mounted NFS/SMB share
                      - `s3`    (MinIO / Ceph / S3 API on `cold-storage`)
                      - `http`  (HTTP / WebDAV PUT/GET/HEAD/DELETE endpoint on `cold-storage`)
                      - `sftp`  (SSH/SFTP transfer to `cold-storage` using optional `paramiko`)

Also provides `OnDemandCropper`, a bounded LRU cache of decoded original scan
images so serving 150 crop thumbnails on an audit page fetches the original
photo from storage only once.
"""

from __future__ import annotations

import io
import os
import posixpath
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageOps

from upload_utils import configure_image_safety

configure_image_safety()


class StorageError(RuntimeError):
    """Raised when reading, writing, or configuring scan object storage fails."""


def sanitize_storage_key(key: str) -> str:
    """Normalize a relative POSIX storage key and block path traversal."""
    cleaned = (key or "").replace("\\", "/").strip().lstrip("/")
    if not cleaned or "\x00" in cleaned:
        raise StorageError("Invalid storage key.")
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise StorageError(f"Unsafe storage key: {key!r}")
    return "/".join(parts)


class StorageBackend(ABC):
    """Unified object storage interface for scan shelf images."""

    backend_name: str = "unknown"

    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str = "image/jpeg") -> str:
        """Store raw bytes at `key` and return the normalized key."""

    @abstractmethod
    def get_bytes(self, key: str) -> bytes:
        """Retrieve raw bytes for `key`, raising FileNotFoundError if missing."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return True if `key` exists."""

    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete `key` if present; return True if deleted."""

    def presigned_get_url(self, key: str, expires_s: int = 300) -> str | None:
        """Optional short-lived HTTPS download URL (supported on S3/R2)."""
        return None

    def health(self) -> dict[str, Any]:
        return {"backend": self.backend_name, "status": "ok"}

    def close(self) -> None:
        return None


class LocalStorage(StorageBackend):
    """Atomic local filesystem storage with optional retention/size limits."""

    def __init__(
        self,
        root: Path | str = Path("data/scans"),
        *,
        backend_name: str = "local",
        max_mb: float | None = None,
        retention_days: float | None = None,
    ) -> None:
        self.backend_name = backend_name
        self.root = Path(root).resolve()
        self.max_bytes = int(max_mb * 1024 * 1024) if max_mb and max_mb > 0 else None
        self.retention_seconds = (
            float(retention_days) * 86400.0 if retention_days and retention_days > 0 else None
        )
        self._prune_lock = threading.Lock()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        safe_key = sanitize_storage_key(key)
        target = (self.root / safe_key).resolve()
        if not target.is_relative_to(self.root):
            raise StorageError(f"Storage key escapes root: {key!r}")
        return target

    def put_bytes(self, key: str, data: bytes, content_type: str = "image/jpeg") -> str:
        safe_key = sanitize_storage_key(key)
        target = self._resolve(safe_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp.write_bytes(data)
            os.replace(tmp, target)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            raise StorageError(f"Failed writing {safe_key} to {self.backend_name}: {exc}") from exc
        if self.max_bytes is not None or self.retention_seconds is not None:
            self._prune_if_needed(keep_path=target)
        return safe_key

    def get_bytes(self, key: str) -> bytes:
        target = self._resolve(key)
        if not target.is_file():
            raise FileNotFoundError(f"Object not found: {key}")
        return target.read_bytes()

    def exists(self, key: str) -> bool:
        try:
            return self._resolve(key).is_file()
        except StorageError:
            return False

    def delete(self, key: str) -> bool:
        target = self._resolve(key)
        if not target.is_file():
            return False
        target.unlink(missing_ok=True)
        return True

    def _prune_if_needed(self, *, keep_path: Path | None = None) -> None:
        if not self._prune_lock.acquire(blocking=False):
            return
        try:
            files: list[tuple[float, int, Path]] = []
            now = time.time()
            total_size = 0
            for p in self.root.rglob("*"):
                if not p.is_file() or p.name.startswith("."):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                files.append((st.st_mtime, st.st_size, p))
                total_size += st.st_size

            # Delete oldest first for retention TTL and max-size cap.
            files.sort(key=lambda item: item[0])
            for mtime, size, path in files:
                if keep_path is not None and path == keep_path:
                    continue
                expired = self.retention_seconds is not None and (now - mtime) > self.retention_seconds
                over_cap = self.max_bytes is not None and total_size > self.max_bytes
                if expired or over_cap:
                    try:
                        path.unlink(missing_ok=True)
                        total_size -= size
                    except OSError:
                        pass
        finally:
            self._prune_lock.release()

    def health(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "status": "ok" if self.root.is_dir() else "error",
            "root": str(self.root),
            "max_mb": round(self.max_bytes / (1024 * 1024), 1) if self.max_bytes else None,
            "retention_days": round(self.retention_seconds / 86400.0, 1) if self.retention_seconds else None,
        }


class S3Storage(StorageBackend):
    """S3-compatible object storage (Cloudflare R2, AWS S3, MinIO)."""

    def __init__(
        self,
        *,
        bucket: str,
        endpoint_url: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        region_name: str = "auto",
        prefix: str = "",
        backend_name: str = "s3",
        client: Any = None,
    ) -> None:
        if not bucket:
            raise StorageError("S3_BUCKET (or COLD_STORAGE_BUCKET) is required for S3 storage.")
        self.backend_name = backend_name
        self.bucket = bucket.strip()
        self.endpoint_url = (endpoint_url or "").strip() or None
        self.prefix = prefix.strip().strip("/")
        if client is not None:
            self._client = client
        else:
            try:
                import boto3
                from botocore.config import Config
            except ImportError as exc:
                raise StorageError(
                    "boto3 is required for S3 / R2 storage. Install with: pip install boto3"
                ) from exc
            self._client = boto3.client(
                "s3",
                endpoint_url=self.endpoint_url,
                aws_access_key_id=access_key_id,
                aws_secret_access_key=secret_access_key,
                region_name=region_name or "auto",
                config=Config(signature_version="s3v4", retries={"max_attempts": 3}),
            )

    def _full_key(self, key: str) -> str:
        safe = sanitize_storage_key(key)
        return f"{self.prefix}/{safe}" if self.prefix else safe

    def put_bytes(self, key: str, data: bytes, content_type: str = "image/jpeg") -> str:
        safe = sanitize_storage_key(key)
        try:
            self._client.put_object(
                Bucket=self.bucket,
                Key=self._full_key(safe),
                Body=data,
                ContentType=content_type,
            )
        except Exception as exc:
            raise StorageError(f"Failed uploading {safe} to {self.backend_name}: {exc}") from exc
        return safe

    def get_bytes(self, key: str) -> bytes:
        full_key = self._full_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=full_key)
            return resp["Body"].read()
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code in ("NoSuchKey", "404", "NotFound"):
                raise FileNotFoundError(f"Object not found: {key}") from exc
            raise StorageError(f"Failed reading {key} from {self.backend_name}: {exc}") from exc

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=self._full_key(key))
            return True
        except Exception:
            return False

    def delete(self, key: str) -> bool:
        try:
            self._client.delete_object(Bucket=self.bucket, Key=self._full_key(key))
            return True
        except Exception:
            return False

    def presigned_get_url(self, key: str, expires_s: int = 300) -> str | None:
        try:
            return str(
                self._client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self.bucket, "Key": self._full_key(key)},
                    ExpiresIn=int(expires_s),
                )
            )
        except Exception:
            return None

    def health(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "status": "ok",
            "bucket": self.bucket,
            "endpoint_url": self.endpoint_url,
            "prefix": self.prefix or None,
        }


class HttpColdStorage(StorageBackend):
    """HTTPS storage adapter for the company `cold-storage` server.

    Supports both:
      - `upload_method="PUT"` (REST/WebDAV): `PUT /{prefix}/{key}` and `GET /{prefix}/{key}`.
      - `upload_method="POST"` (simple HTTPS upload API returning a photo URL):
        `POST {upload_path}` with multipart `{file_field: (filename, data, content_type)}`,
        extracting the returned photo URL from JSON (`url`/`photo_url`/`file_url`/`data.url`)
        or plain text, and retrieving photos directly from that URL.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        bearer_token: str | None = None,
        prefix: str = "",
        upload_method: str = "PUT",
        upload_path: str = "/upload",
        file_field: str = "file",
        url_field: str = "url",
        verify_tls: bool = True,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        url = (base_url or "").strip().rstrip("/")
        if not url:
            raise StorageError("COLD_STORAGE_URL is required for HTTP/HTTPS cold-storage mode.")
        self.backend_name = "cold-storage"
        self.base_url = url
        self.prefix = prefix.strip().strip("/")
        self.upload_method = (upload_method or "PUT").strip().upper()
        if self.upload_method not in ("PUT", "POST"):
            raise StorageError("COLD_STORAGE_UPLOAD_METHOD must be PUT or POST.")
        self.upload_path = "/" + (upload_path or "/upload").strip().lstrip("/")
        self.file_field = (file_field or "file").strip() or "file"
        self.url_field = (url_field or "url").strip() or "url"
        headers: dict[str, str] = {}
        if api_key:
            headers["X-API-Key"] = api_key.strip()
        if bearer_token:
            headers["Authorization"] = f"Bearer {bearer_token.strip()}"
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            verify=verify_tls,
            transport=transport,
        )

    def _is_absolute_url(self, key: str) -> bool:
        lower = (key or "").strip().lower()
        return lower.startswith("http://") or lower.startswith("https://")

    def _target_for(self, key: str) -> str:
        if self._is_absolute_url(key):
            return key.strip()
        safe = sanitize_storage_key(key)
        full = f"{self.prefix}/{safe}" if self.prefix else safe
        return "/" + full

    def _extract_returned_url(self, resp: httpx.Response, fallback_key: str) -> str:
        ctype = (resp.headers.get("content-type") or "").lower()
        if "json" in ctype:
            try:
                body = resp.json()
            except Exception:
                body = None
            if isinstance(body, dict):
                candidates = [
                    body.get(self.url_field),
                    body.get("url"),
                    body.get("photo_url"),
                    body.get("file_url"),
                    body.get("download_url"),
                    body.get("location"),
                ]
                nested = body.get("data")
                if isinstance(nested, dict):
                    candidates.extend(
                        [nested.get(self.url_field), nested.get("url"), nested.get("photo_url")]
                    )
                for cand in candidates:
                    if isinstance(cand, str) and cand.strip():
                        val = cand.strip()
                        if self._is_absolute_url(val):
                            return val
                        return f"{self.base_url}/{val.lstrip('/')}"
        text = resp.text.strip()
        if self._is_absolute_url(text):
            return text
        loc = resp.headers.get("location", "").strip()
        if loc:
            return loc if self._is_absolute_url(loc) else f"{self.base_url}/{loc.lstrip('/')}"
        return fallback_key

    def put_bytes(self, key: str, data: bytes, content_type: str = "image/jpeg") -> str:
        safe = sanitize_storage_key(key)
        try:
            if self.upload_method == "POST":
                filename = posixpath.basename(safe) or "shelf.jpg"
                resp = self._client.post(
                    self.upload_path,
                    files={self.file_field: (filename, data, content_type)},
                    data={"key": safe} if not self.prefix else {"key": f"{self.prefix}/{safe}"},
                )
            else:
                resp = self._client.put(
                    self._target_for(safe),
                    content=data,
                    headers={"Content-Type": content_type},
                )
        except httpx.HTTPError as exc:
            raise StorageError(f"cold-storage upload failed: {exc}") from exc
        if not resp.is_success:
            raise StorageError(
                f"cold-storage returned HTTP {resp.status_code} on {self.upload_method} {safe}"
            )
        return self._extract_returned_url(resp, safe)

    def get_bytes(self, key: str) -> bytes:
        try:
            resp = self._client.get(self._target_for(key))
        except httpx.HTTPError as exc:
            raise StorageError(f"cold-storage read failed: {exc}") from exc
        if resp.status_code == 404:
            raise FileNotFoundError(f"Object not found on cold-storage: {key}")
        if not resp.is_success:
            raise StorageError(f"cold-storage returned HTTP {resp.status_code} on GET {key}")
        return resp.content

    def exists(self, key: str) -> bool:
        try:
            resp = self._client.head(self._target_for(key))
            return resp.is_success
        except httpx.HTTPError:
            return False

    def delete(self, key: str) -> bool:
        try:
            resp = self._client.delete(self._target_for(key))
            return resp.is_success
        except httpx.HTTPError:
            return False

    def presigned_get_url(self, key: str, expires_s: int = 300) -> str | None:
        if self._is_absolute_url(key):
            return key.strip()
        return f"{self.base_url}{self._target_for(key)}"

    def close(self) -> None:
        self._client.close()

    def health(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "protocol": "https" if self.base_url.startswith("https://") else "http",
            "upload_method": self.upload_method,
            "status": "ok",
            "base_url": self.base_url,
            "prefix": self.prefix or None,
        }


class SftpColdStorage(StorageBackend):
    """SSH/SFTP adapter for the company `cold-storage` server (requires `paramiko`)."""

    def __init__(
        self,
        *,
        host: str = "cold-storage",
        port: int = 22,
        username: str,
        remote_dir: str = "/data/shelf-scans",
        key_path: str | None = None,
        password: str | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        if not username:
            raise StorageError("COLD_STORAGE_USER is required for SFTP cold-storage mode.")
        self.backend_name = "cold-storage"
        self.host = host
        self.port = int(port)
        self.username = username
        self.remote_dir = "/" + remote_dir.strip("/")
        self.key_path = key_path
        self.password = password
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()

    def _connect(self):
        try:
            import paramiko
        except ImportError as exc:
            raise StorageError(
                "paramiko is required for SFTP cold-storage. Install with: pip install paramiko"
            ) from exc
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(
            hostname=self.host,
            port=self.port,
            username=self.username,
            password=self.password or None,
            key_filename=self.key_path or None,
            timeout=self.timeout_s,
        )
        return ssh, ssh.open_sftp()

    def _remote_path(self, key: str) -> str:
        safe = sanitize_storage_key(key)
        return posixpath.join(self.remote_dir, safe)

    def _mkdirs(self, sftp, directory: str) -> None:
        parts = [p for p in directory.split("/") if p]
        curr = ""
        for part in parts:
            curr += "/" + part
            try:
                sftp.stat(curr)
            except OSError:
                try:
                    sftp.mkdir(curr)
                except OSError:
                    pass

    def put_bytes(self, key: str, data: bytes, content_type: str = "image/jpeg") -> str:
        safe = sanitize_storage_key(key)
        remote_path = self._remote_path(safe)
        remote_parent = posixpath.dirname(remote_path)
        tmp_path = f"{remote_path}.{uuid.uuid4().hex[:8]}.tmp"
        with self._lock:
            ssh, sftp = self._connect()
            try:
                self._mkdirs(sftp, remote_parent)
                with sftp.open(tmp_path, "wb") as fh:
                    fh.write(data)
                try:
                    sftp.posix_rename(tmp_path, remote_path)
                except Exception:
                    try:
                        sftp.remove(remote_path)
                    except OSError:
                        pass
                    sftp.rename(tmp_path, remote_path)
            except Exception as exc:
                raise StorageError(f"cold-storage SFTP upload failed: {exc}") from exc
            finally:
                sftp.close()
                ssh.close()
        return safe

    def get_bytes(self, key: str) -> bytes:
        remote_path = self._remote_path(key)
        with self._lock:
            ssh, sftp = self._connect()
            try:
                with sftp.open(remote_path, "rb") as fh:
                    return fh.read()
            except FileNotFoundError:
                raise
            except OSError as exc:
                if getattr(exc, "errno", None) == 2:
                    raise FileNotFoundError(f"Object not found on cold-storage: {key}") from exc
                raise StorageError(f"cold-storage SFTP read failed: {exc}") from exc
            finally:
                sftp.close()
                ssh.close()

    def exists(self, key: str) -> bool:
        remote_path = self._remote_path(key)
        with self._lock:
            ssh, sftp = self._connect()
            try:
                sftp.stat(remote_path)
                return True
            except OSError:
                return False
            finally:
                sftp.close()
                ssh.close()

    def delete(self, key: str) -> bool:
        remote_path = self._remote_path(key)
        with self._lock:
            ssh, sftp = self._connect()
            try:
                sftp.remove(remote_path)
                return True
            except OSError:
                return False
            finally:
                sftp.close()
                ssh.close()

    def health(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "protocol": "sftp",
            "status": "ok",
            "host": self.host,
            "port": self.port,
            "remote_dir": self.remote_dir,
        }


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def create_storage_from_env() -> StorageBackend:
    """Instantiate the configured storage backend (`local`, `s3`, or `cold-storage`)."""
    backend = os.environ.get("STORAGE_BACKEND", "local").strip().lower()

    if backend == "local":
        root = Path(os.environ.get("STORAGE_LOCAL_DIR", "data/scans").strip() or "data/scans")
        return LocalStorage(
            root=root,
            backend_name="local",
            max_mb=_env_float("STORAGE_LOCAL_MAX_MB"),
            retention_days=_env_float("STORAGE_LOCAL_RETENTION_DAYS"),
        )

    if backend == "s3":
        return S3Storage(
            bucket=os.environ.get("S3_BUCKET", "").strip(),
            endpoint_url=os.environ.get("S3_ENDPOINT_URL", "").strip() or None,
            access_key_id=os.environ.get("S3_ACCESS_KEY_ID", "").strip() or None,
            secret_access_key=os.environ.get("S3_SECRET_ACCESS_KEY", "").strip() or None,
            region_name=os.environ.get("S3_REGION", "auto").strip() or "auto",
            prefix=os.environ.get("S3_PREFIX", "").strip(),
            backend_name="s3",
        )

    if backend in ("cold-storage", "cold_storage"):
        proto = os.environ.get("COLD_STORAGE_PROTOCOL", "").strip().lower()
        if not proto:
            if os.environ.get("COLD_STORAGE_BUCKET", "").strip():
                proto = "s3"
            elif os.environ.get("COLD_STORAGE_URL", "").strip():
                proto = "http"
            elif os.environ.get("COLD_STORAGE_USER", "").strip():
                proto = "sftp"
            else:
                proto = "mount"

        if proto == "mount":
            mount_path = os.environ.get("COLD_STORAGE_PATH", "").strip() or "/mnt/cold-storage"
            return LocalStorage(
                root=Path(mount_path),
                backend_name="cold-storage",
                max_mb=_env_float("COLD_STORAGE_MAX_MB"),
                retention_days=_env_float("COLD_STORAGE_RETENTION_DAYS"),
            )
        if proto == "s3":
            return S3Storage(
                bucket=os.environ.get("COLD_STORAGE_BUCKET", "").strip(),
                endpoint_url=os.environ.get("COLD_STORAGE_URL", "").strip() or None,
                access_key_id=os.environ.get("COLD_STORAGE_ACCESS_KEY", "").strip() or None,
                secret_access_key=os.environ.get("COLD_STORAGE_SECRET_KEY", "").strip() or None,
                region_name=os.environ.get("COLD_STORAGE_REGION", "us-east-1").strip() or "us-east-1",
                prefix=os.environ.get("COLD_STORAGE_PREFIX", "").strip(),
                backend_name="cold-storage",
            )
        if proto in ("http", "https"):
            verify_raw = os.environ.get("COLD_STORAGE_VERIFY_TLS", "true").strip().lower()
            verify_tls = verify_raw not in ("0", "false", "no", "off")
            return HttpColdStorage(
                base_url=os.environ.get("COLD_STORAGE_URL", "").strip(),
                api_key=os.environ.get("COLD_STORAGE_API_KEY", "").strip() or None,
                bearer_token=os.environ.get("COLD_STORAGE_TOKEN", "").strip() or None,
                prefix=os.environ.get("COLD_STORAGE_PREFIX", "").strip(),
                upload_method=os.environ.get("COLD_STORAGE_UPLOAD_METHOD", "POST").strip() or "POST",
                upload_path=os.environ.get("COLD_STORAGE_UPLOAD_PATH", "/upload").strip() or "/upload",
                file_field=os.environ.get("COLD_STORAGE_FILE_FIELD", "file").strip() or "file",
                url_field=os.environ.get("COLD_STORAGE_URL_FIELD", "url").strip() or "url",
                verify_tls=verify_tls,
            )
        if proto == "sftp":
            return SftpColdStorage(
                host=os.environ.get("COLD_STORAGE_HOST", "cold-storage").strip() or "cold-storage",
                port=int(os.environ.get("COLD_STORAGE_PORT", "22").strip() or "22"),
                username=os.environ.get("COLD_STORAGE_USER", "").strip(),
                remote_dir=os.environ.get("COLD_STORAGE_REMOTE_DIR", "/data/shelf-scans").strip()
                or "/data/shelf-scans",
                key_path=os.environ.get("COLD_STORAGE_KEY_PATH", "").strip() or None,
                password=os.environ.get("COLD_STORAGE_PASSWORD", "").strip() or None,
            )
        raise StorageError(
            f"Unsupported COLD_STORAGE_PROTOCOL: {proto!r} (expected mount, s3, http, or sftp)."
        )

    raise StorageError(
        f"Unsupported STORAGE_BACKEND: {backend!r} (expected local, s3, or cold-storage)."
    )


class OnDemandCropper:
    """Slice product crops on demand from stored original shelf images with a small LRU cache."""

    def __init__(self, max_cached_images: int = 6) -> None:
        self._max = max(1, int(max_cached_images))
        self._cache: OrderedDict[str, Image.Image] = OrderedDict()
        self._lock = threading.Lock()

    def _get_image(self, storage: StorageBackend, image_key: str) -> Image.Image:
        with self._lock:
            cached = self._cache.get(image_key)
            if cached is not None:
                self._cache.move_to_end(image_key)
                return cached

        raw = storage.get_bytes(image_key)
        im = Image.open(io.BytesIO(raw))
        im = ImageOps.exif_transpose(im).convert("RGB")

        with self._lock:
            self._cache[image_key] = im
            self._cache.move_to_end(image_key)
            while len(self._cache) > self._max:
                self._cache.popitem(last=False)
            return im

    def slice_crop_jpeg(
        self,
        storage: StorageBackend,
        image_key: str,
        box: list[int] | tuple[int, int, int, int],
        *,
        quality: int = 92,
    ) -> bytes:
        im = self._get_image(storage, image_key)
        w, h = im.size
        x1, y1, x2, y2 = (int(v) for v in box)
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))
        crop = im.crop((x1, y1, x2, y2))
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
