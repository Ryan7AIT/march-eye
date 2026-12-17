"""FastAPI server for shelf product detection & SKU recognition.

Supports:
  - Browser admin UI (session cookie auth) + Server-to-server API callers (scoped API keys)
  - Unified SQLite WAL database (`data/app.db`) for SKUs, embeddings, scan history, users & keys
  - Parametrable original-only scan storage (`STORAGE_BACKEND=local|s3|cold-storage`) + on-demand cropping
  - Lock-free remote GPU inference & multi-worker immutable gallery snapshots (`--workers 2..4`)

Run:
    uvicorn app:app --host 127.0.0.1 --port 8000 --workers 2
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from env_loader import load_dotenv

load_dotenv()

from auth import AuthStore, configure_auth
from catalog import router as catalog_router
from dashboard import router as dashboard_router
from db import AppDB, default_app_db_path
from enroll import EnrollError, add_image_bytes, list_skus, save_crop
from eval_runs import router as eval_router
from migrate_to_db import migrate_auth, migrate_gallery
from perf_log import get_perf_logger, summarize_perf
from pipeline import PipelineConfig, ShelfPipeline
from remote_gpu import RemoteGpuError
from reports import router as reports_router
from storage import OnDemandCropper, StorageBackend, StorageError, create_storage_from_env
from upload_utils import (
    MAX_UPLOAD_BYTES,
    configure_image_safety,
    get_cors_origins,
    read_upload_bounded,
)

configure_image_safety()

logger = logging.getLogger("shelf-app")

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

WEB_DIR = Path("web")
DOCS_DIR = Path("docs")
GALLERY_MEDIA_ROOT = Path("data/single_products").resolve()

pipeline: ShelfPipeline | None = None


class SaveCropRequest(BaseModel):
    request_id: str = Field(..., min_length=1)
    crop_name: str | None = Field(None)
    det_id: int | None = Field(None)
    sku_id: str = Field(..., min_length=1)
    packaging_type: str = Field(..., min_length=1)
    display_name: str | None = Field(None, max_length=160)
    external_id: str | None = Field(None, max_length=120)


def _content_type_for_key(image_key: str) -> str:
    lower = image_key.lower()
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".webp"):
        return "image/webp"
    if lower.endswith(".bmp"):
        return "image/bmp"
    return "image/jpeg"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    config = PipelineConfig()
    app_db = AppDB(default_app_db_path())
    app_db.ensure_initialized()

    # Auto-migrate legacy auth.db + FAISS gallery once if app.db has no indexed gallery yet.
    stats = app_db.gallery_index_stats()
    if not stats["exists"] and (config.gallery_dir / "faiss.index").is_file():
        logger.info("Bootstrapping %s from legacy gallery/ and auth.db...", app_db.db_path)
        migrate_auth(app_db, Path("data/auth.db"))
        migrate_gallery(app_db, gallery_dir=config.gallery_dir, products_root=GALLERY_MEDIA_ROOT)

    # Share app.db with AuthStore unless SHELF_AUTH_DB explicitly points elsewhere.
    if not os.environ.get("SHELF_AUTH_DB", "").strip():
        old_store = getattr(app.state, "auth_store", None)
        if old_store is not None and old_store.db_path.resolve() != app_db.db_path.resolve():
            old_store.close()
            shared_auth = AuthStore(app_db.db_path)
            shared_auth.ensure_initialized()
            app.state.auth_store = shared_auth

    storage: StorageBackend = create_storage_from_env()
    cropper = OnDemandCropper()

    app.state.db = app_db
    app.state.storage = storage
    app.state.cropper = cropper

    env_gpu_backend = os.environ.get("GPU_BACKEND", "").strip().lower()
    if env_gpu_backend == "serverless" or (not env_gpu_backend and not config.gpu_worker_url and os.environ.get("RUNPOD_ENDPOINT_ID", "").strip()):
        logger.info(
            "Starting in remote GPU mode (backend=serverless, endpoint=%s, storage=%s)...",
            os.environ.get("RUNPOD_ENDPOINT_ID", "").strip(),
            storage.backend_name,
        )
    elif env_gpu_backend == "pod" or config.gpu_worker_url:
        logger.info(
            "Starting in remote GPU mode (backend=pod, worker=%s, storage=%s)...",
            config.gpu_worker_url,
            storage.backend_name,
        )
    else:
        logger.info("Loading local models (YOLO + DINOv3 + DB gallery, storage=%s)...", storage.backend_name)

    pipeline = ShelfPipeline(config, db=app_db, storage=storage)
    app.state.pipeline = pipeline

    if pipeline.mode == "remote":
        remote_target = getattr(pipeline.remote_gpu, "base_url", None) or config.gpu_worker_url
        logger.info(
            "Ready (remote GPU): backend=%s, target=%s, gallery=%s (v%d), %d vectors, %d catalog products, storage=%s",
            pipeline.gpu_backend,
            remote_target,
            pipeline.embedder_model_id,
            pipeline.gallery_version,
            pipeline.index.ntotal,
            len(pipeline.sku_catalog),
            storage.backend_name,
        )
    else:
        logger.info(
            "Ready (local): detector=%s, embedder=%s (v%d), %d vectors, %d catalog products, storage=%s",
            config.yolo_weights,
            config.embedder_model,
            pipeline.gallery_version,
            pipeline.index.ntotal,
            len(pipeline.sku_catalog),
            storage.backend_name,
        )
    yield
    if pipeline is not None:
        pipeline.close()
    storage.close()
    app_db.close()
    auth_store = getattr(app.state, "auth_store", None)
    if auth_store is not None:
        auth_store.close()
    app.state.pipeline = None
    app.state.db = None
    app.state.storage = None
    app.state.cropper = None


app = FastAPI(
    title="Shelf Product Recognition",
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

configure_auth(app)

_cors_origins = get_cors_origins()
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

# Data dashboard: http://127.0.0.1:8000/dashboard.html (API under /api/dashboard)
# Catalog manager: http://127.0.0.1:8000/catalog.html (API under /api/catalog)
# Eval comparison: http://127.0.0.1:8000/eval.html (API under /api/eval)
# Mistake reports: API under /api/reports
app.include_router(dashboard_router)
app.include_router(catalog_router)
app.include_router(eval_router)
app.include_router(reports_router)


def _active_pipeline(request: Request) -> ShelfPipeline:
    pipe = getattr(request.app.state, "pipeline", None) or pipeline
    if pipe is None:
        raise HTTPException(503, "Pipeline is still loading.")
    return pipe


@app.get("/api/health")
async def health(request: Request, check_gpu: bool = Query(False)):
    pipe = getattr(request.app.state, "pipeline", None) or pipeline
    if pipe is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    app_db = getattr(request.app.state, "db", None)
    storage = getattr(request.app.state, "storage", None)
    payload: dict = {
        "status": "ok",
        "mode": pipe.mode,
        "gpu_backend": pipe.gpu_backend,
        "gallery_version": pipe.gallery_version,
        "gallery_vectors": pipe.index.ntotal,
        "catalog_products": len(pipe.sku_catalog),
        "embedder_model": pipe.embedder_model_id,
    }
    if app_db is not None:
        payload["pending_embed"] = app_db.gallery_index_stats().get("pending_embed", 0)
    if storage is not None:
        payload["storage"] = storage.health()
    if check_gpu:
        try:
            payload["gpu"] = await anyio.to_thread.run_sync(pipe.check_gpu_health)
        except RemoteGpuError as exc:
            payload["gpu"] = {"status": "offline", "detail": str(exc)}
    return payload


@app.get("/api/perf")
async def perf_stats(
    limit: int = Query(50, ge=1, le=500),
    endpoint: str | None = Query(None),
):
    perf = get_perf_logger()
    recent = perf.read_recent(limit=limit, endpoint=endpoint)
    return {
        "log_path": str(perf.path) if perf.path is not None else None,
        "summary": summarize_perf(recent),
        "recent": list(reversed(recent)),
    }


@app.post("/api/analyze")
async def analyze(request: Request, file: UploadFile = File(...)):
    t_req = time.perf_counter()
    perf = get_perf_logger()
    pipe = _active_pipeline(request)
    mode = pipe.mode

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(415, f"Unsupported file type: {file.content_type}")

    contents = await read_upload_bounded(file, max_bytes=MAX_UPLOAD_BYTES)
    upload_read_ms = (time.perf_counter() - t_req) * 1000

    api_client = getattr(request.state, "api_client", None)
    user = getattr(request.state, "user", None)
    client_key_id = api_client["id"] if api_client else None
    client_name = api_client["name"] if api_client else (user["username"] if user else None)

    try:
        # Inference is CPU- or network-bound; run in a worker thread to keep the loop free.
        result = await anyio.to_thread.run_sync(
            lambda: pipe.analyze(
                contents,
                client_key_id=client_key_id,
                client_name=client_name,
                source_filename=file.filename,
                content_type=file.content_type or "image/jpeg",
            )
        )
    except RemoteGpuError as exc:
        perf.record(
            {
                "endpoint": "analyze",
                "mode": mode,
                "status": "error",
                "http_status": exc.status_code,
                "error": str(exc),
                "filename": file.filename,
                "upload_bytes": len(contents),
                "timings_ms": {
                    "upload_read": round(upload_read_ms, 1),
                    "request_total": round((time.perf_counter() - t_req) * 1000, 1),
                },
            }
        )
        raise HTTPException(exc.status_code, str(exc))
    except (ValueError, StorageError) as exc:
        status_code = 500 if isinstance(exc, StorageError) else 400
        perf.record(
            {
                "endpoint": "analyze",
                "mode": mode,
                "status": "error",
                "http_status": status_code,
                "error": str(exc),
                "filename": file.filename,
                "upload_bytes": len(contents),
                "timings_ms": {
                    "upload_read": round(upload_read_ms, 1),
                    "request_total": round((time.perf_counter() - t_req) * 1000, 1),
                },
            }
        )
        raise HTTPException(status_code, str(exc))

    request_total_ms = (time.perf_counter() - t_req) * 1000
    timings = result.setdefault("timings_ms", {})
    timings["upload_read"] = round(upload_read_ms, 1)
    timings["request_total"] = round(request_total_ms, 1)

    summary = result.get("summary") or {}
    img_info = result.get("image") or {}
    perf.record(
        {
            "endpoint": "analyze",
            "request_id": result.get("request_id"),
            "mode": mode,
            "client": client_name,
            "status": "ok",
            "http_status": 200,
            "filename": file.filename,
            "upload_bytes": len(contents),
            "image_size": [img_info.get("width"), img_info.get("height")],
            "n_detections": summary.get("total_detections"),
            "recognized": summary.get("recognized"),
            "unknown": summary.get("unknown"),
            "timings_ms": timings,
        }
    )

    return JSONResponse(result)


@app.get("/api/scans")
@app.get("/api/admin/scans")
async def list_scans_api(
    request: Request,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    needs_review: bool | None = Query(None),
):
    app_db = getattr(request.app.state, "db", None)
    if app_db is None:
        raise HTTPException(503, "Scan database is not initialized.")
    return {
        "scans": app_db.list_scans(limit=limit, offset=offset, needs_review=needs_review),
        "stats": app_db.scan_stats(),
    }


@app.get("/api/admin/stats")
async def admin_stats_api(request: Request):
    app_db = getattr(request.app.state, "db", None)
    if app_db is None:
        raise HTTPException(503, "Scan database is not initialized.")
    return {
        "scans": app_db.scan_stats(),
        "gallery": app_db.gallery_index_stats(),
    }


@app.get("/api/scans/{scan_id}")
async def get_scan_api(request: Request, scan_id: str):
    app_db = getattr(request.app.state, "db", None)
    if app_db is None:
        raise HTTPException(503, "Scan database is not initialized.")
    scan = app_db.get_scan(scan_id, include_detections=True)
    if scan is None:
        raise HTTPException(404, "Scan not found.")
    return scan


@app.get("/api/scans/{scan_id}/image")
async def get_scan_image_api(request: Request, scan_id: str):
    app_db = getattr(request.app.state, "db", None)
    storage = getattr(request.app.state, "storage", None)
    if app_db is None or storage is None:
        raise HTTPException(503, "Scan storage is not initialized.")
    scan = app_db.get_scan(scan_id, include_detections=False)
    if scan is None:
        raise HTTPException(404, "Scan not found.")
    try:
        raw = await anyio.to_thread.run_sync(storage.get_bytes, scan["image_key"])
    except FileNotFoundError:
        raise HTTPException(404, "Scan image not found in storage.")
    except StorageError as exc:
        raise HTTPException(503, str(exc))
    return Response(
        content=raw,
        media_type=_content_type_for_key(scan["image_key"]),
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/api/scans/{scan_id}/crops/{det_id}")
async def get_scan_crop_api(request: Request, scan_id: str, det_id: int):
    app_db = getattr(request.app.state, "db", None)
    storage = getattr(request.app.state, "storage", None)
    cropper = getattr(request.app.state, "cropper", None)
    if app_db is None or storage is None or cropper is None:
        raise HTTPException(503, "Scan storage is not initialized.")
    det = app_db.get_scan_detection(scan_id, det_id)
    if det is None:
        raise HTTPException(404, "Crop detection not found.")
    try:
        jpeg = await anyio.to_thread.run_sync(
            cropper.slice_crop_jpeg,
            storage,
            det["image_key"],
            det["box"],
        )
    except FileNotFoundError:
        raise HTTPException(404, "Original scan photo not found in storage.")
    except StorageError as exc:
        raise HTTPException(503, str(exc))
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=86400"},
    )


@app.get("/api/gallery")
async def gallery(request: Request):
    pipe = _active_pipeline(request)
    items = [
        {
            "sku_id": g.sku_id,
            "external_id": g.external_id,
            "display_name": g.display_name,
            "packaging_type": g.packaging_type,
            "image_url": "/gallery-media/" + g.image_path,
        }
        for g in pipe.sku_catalog.values()
    ]
    return {"skus": items}


@app.get("/api/skus")
async def skus(request: Request):
    app_db = getattr(request.app.state, "db", None)
    db_map: dict[tuple[str, str], dict] = {}
    if app_db is not None:
        for row in app_db.list_skus():
            db_map[(row["packaging_type"], row["sku_id"])] = row
    items = []
    for row in list_skus(GALLERY_MEDIA_ROOT):
        info = db_map.get((row["packaging_type"], row["sku_id"]))
        items.append(
            {
                "sku_id": row["sku_id"],
                "packaging_type": row["packaging_type"],
                "external_id": info["external_id"] if info else None,
                "display_name": info["display_name"] if info else None,
                "metadata_reviewed": bool(info.get("metadata_reviewed", False)) if info else False,
            }
        )
    items.sort(key=lambda r: ((r["display_name"] or r["sku_id"]).lower(), r["packaging_type"]))
    return {"skus": items}


@app.post("/api/save-crop")
async def save_crop_api(request: Request, body: SaveCropRequest):
    pipe = getattr(request.app.state, "pipeline", None) or pipeline
    app_db = getattr(request.app.state, "db", None)
    storage = getattr(request.app.state, "storage", None)
    cropper = getattr(request.app.state, "cropper", None)

    result: dict | None = None
    det_id = body.det_id
    if det_id is None and body.crop_name:
        stem = Path(body.crop_name).stem
        if stem.isdigit():
            det_id = int(stem)
        elif "_" in stem and stem.split("_", 1)[0].isdigit():
            det_id = int(stem.split("_", 1)[0])

    # 1) Preferred path: slice on demand from persisted scan in DB + object storage.
    if app_db is not None and storage is not None and cropper is not None and det_id is not None:
        det = app_db.get_scan_detection(body.request_id, int(det_id))
        if det is not None:
            try:
                crop_bytes = await anyio.to_thread.run_sync(
                    cropper.slice_crop_jpeg,
                    storage,
                    det["image_key"],
                    det["box"],
                )
                filename = f"{body.request_id}_{int(det_id):04d}_{det['det_conf']:.2f}.jpg"
                result = add_image_bytes(
                    GALLERY_MEDIA_ROOT,
                    body.sku_id,
                    body.packaging_type,
                    filename,
                    crop_bytes,
                )
            except (EnrollError, FileNotFoundError, StorageError) as exc:
                raise HTTPException(400, str(exc))

    # 2) Fallback: legacy tmp/web crops folder.
    if result is None:
        if not body.crop_name:
            raise HTTPException(400, "Crop not found (provide det_id or crop_name).")
        results_root = pipe.config.results_root if pipe else Path("tmp/web")
        try:
            result = save_crop(
                results_root=results_root,
                gallery_root=GALLERY_MEDIA_ROOT,
                request_id=body.request_id,
                crop_name=body.crop_name,
                sku_id=body.sku_id,
                packaging_type=body.packaging_type,
            )
        except EnrollError as exc:
            raise HTTPException(400, str(exc))

    # 3) Ensure SKU metadata (custom designation / external_id for newly created SKUs)
    if app_db is not None:
        try:
            db_sku = app_db.ensure_sku(
                result["sku_id"],
                result["packaging_type"],
                external_id=body.external_id,
                display_name=body.display_name,
            )
            result["external_id"] = db_sku["external_id"]
            result["display_name"] = db_sku["display_name"]
            result["metadata_reviewed"] = bool(db_sku.get("metadata_reviewed", False))
        except Exception as exc:
            raise HTTPException(400, str(exc))

    # 4) Unified live gallery embedding + DB sync (never split-brain).
    indexed = False
    index_warning = None
    if not result.get("already_existed"):
        record = {
            "sku_id": result["sku_id"],
            "packaging_type": result["packaging_type"],
            "image_path": result["image_path"],
            "filename": result.get("filename"),
        }
        if pipe is not None:
            saved_path = GALLERY_MEDIA_ROOT / result["path"]
            with Image.open(saved_path) as im:
                pil = ImageOps.exif_transpose(im).convert("RGB")
            try:
                await anyio.to_thread.run_sync(pipe.add_gallery_images, [record], [pil])
                indexed = True
            except RemoteGpuError as exc:
                pipe.record_pending_gallery_images([record])
                index_warning = f"Saved to disk & queued as pending_embed: {exc}"
        elif app_db is not None:
            app_db.upsert_gallery_images([record], None, status="pending_embed")
    else:
        indexed = pipe is not None

    result["indexed"] = indexed
    if index_warning:
        result["warning"] = index_warning
    return result


@app.get("/gallery-media/{path:path}")
async def gallery_media(path: str):
    resolved = (Path(".") / path).resolve()
    if not resolved.is_relative_to(GALLERY_MEDIA_ROOT):
        raise HTTPException(404)
    if not resolved.is_file():
        raise HTTPException(404)
    return FileResponse(resolved)


app.mount("/results", StaticFiles(directory="tmp/web", check_dir=False), name="results")
app.mount("/docs", StaticFiles(directory=DOCS_DIR, html=True, check_dir=False), name="docs")
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
