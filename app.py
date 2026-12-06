"""FastAPI server for shelf product detection & SKU recognition.

All models (YOLO detector, DINOv3 encoder, FAISS gallery) are loaded
once at startup so every upload is answered fast.

Run:
    uvicorn app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from auth import configure_auth
from catalog import router as catalog_router
from dashboard import router as dashboard_router
from enroll import EnrollError, list_skus, save_crop
from eval_runs import router as eval_router
from perf_log import get_perf_logger, summarize_perf
from pipeline import PipelineConfig, ShelfPipeline
from remote_gpu import RemoteGpuError
from reports import router as reports_router

logger = logging.getLogger("shelf-app")

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

WEB_DIR = Path("web")
GALLERY_MEDIA_ROOT = Path("data/single_products").resolve()

pipeline: ShelfPipeline | None = None


class SaveCropRequest(BaseModel):
    request_id: str = Field(..., min_length=1)
    crop_name: str = Field(..., min_length=1)
    sku_id: str = Field(..., min_length=1)
    packaging_type: str = Field(..., min_length=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = PipelineConfig()
    config.results_root.mkdir(parents=True, exist_ok=True)
    if config.gpu_worker_url:
        logger.info("Starting in remote GPU mode (worker=%s)...", config.gpu_worker_url)
    else:
        logger.info("Loading local models (YOLO + DINOv3 + FAISS gallery)...")
    pipeline = ShelfPipeline(config)
    app.state.pipeline = pipeline
    if pipeline.mode == "remote":
        logger.info(
            "Ready (remote GPU): worker=%s, gallery=%s, %d gallery vectors, %d catalog products",
            config.gpu_worker_url,
            pipeline.embedder_model_id,
            pipeline.index.ntotal,
            len(pipeline.sku_catalog),
        )
    else:
        logger.info(
            "Ready (local): detector=%s, embedder=%s, %d gallery vectors, %d catalog products",
            config.yolo_weights,
            config.embedder_model,
            pipeline.index.ntotal,
            len(pipeline.sku_catalog),
        )
    yield
    if pipeline is not None:
        pipeline.close()
    app.state.pipeline = None


app = FastAPI(title="Shelf Product Recognition", lifespan=lifespan)

configure_auth(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Data dashboard: http://127.0.0.1:8000/dashboard.html (API under /api/dashboard)
# Catalog manager: http://127.0.0.1:8000/catalog.html (API under /api/catalog)
# Eval comparison: http://127.0.0.1:8000/eval.html (API under /api/eval)
# Mistake reports: API under /api/reports
app.include_router(dashboard_router)
app.include_router(catalog_router)
app.include_router(eval_router)
app.include_router(reports_router)


@app.get("/api/health")
async def health(check_gpu: bool = Query(False)):
    if pipeline is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    payload: dict = {
        "status": "ok",
        "mode": pipeline.mode,
        "gallery_vectors": pipeline.index.ntotal,
        "catalog_products": len(pipeline.sku_catalog),
        "embedder_model": pipeline.embedder_model_id,
    }
    if check_gpu:
        try:
            payload["gpu"] = await anyio.to_thread.run_sync(pipeline.check_gpu_health)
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
async def analyze(file: UploadFile = File(...)):
    t_req = time.perf_counter()
    perf = get_perf_logger()
    mode = pipeline.mode if pipeline is not None else "unknown"

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(415, f"Unsupported file type: {file.content_type}")

    contents = await file.read()
    upload_read_ms = (time.perf_counter() - t_req) * 1000
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 25 MB)")
    if not contents:
        raise HTTPException(400, "Empty file")

    try:
        # Inference is CPU- or network-bound; run in a worker thread to keep the loop free.
        result = await anyio.to_thread.run_sync(pipeline.analyze, contents)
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
    except ValueError as exc:
        perf.record(
            {
                "endpoint": "analyze",
                "mode": mode,
                "status": "error",
                "http_status": 400,
                "error": str(exc),
                "filename": file.filename,
                "upload_bytes": len(contents),
                "timings_ms": {
                    "upload_read": round(upload_read_ms, 1),
                    "request_total": round((time.perf_counter() - t_req) * 1000, 1),
                },
            }
        )
        raise HTTPException(400, str(exc))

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


@app.get("/api/gallery")
async def gallery():
    items = [
        {
            "sku_id": g.sku_id,
            "packaging_type": g.packaging_type,
            "image_url": "/gallery-media/" + g.image_path,
        }
        for g in pipeline.sku_catalog.values()
    ]
    return {"skus": items}


@app.get("/api/skus")
async def skus():
    return {"skus": list_skus(GALLERY_MEDIA_ROOT)}


@app.post("/api/save-crop")
async def save_crop_api(body: SaveCropRequest):
    results_root = pipeline.config.results_root if pipeline else Path("tmp/web")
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
    return result


@app.get("/gallery-media/{path:path}")
async def gallery_media(path: str):
    resolved = (Path(".") / path).resolve()
    if not str(resolved).startswith(str(GALLERY_MEDIA_ROOT)):
        raise HTTPException(404)
    if not resolved.is_file():
        raise HTTPException(404)
    return FileResponse(resolved)


app.mount("/results", StaticFiles(directory="tmp/web", check_dir=False), name="results")
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")