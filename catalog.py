"""SKU catalog manager: list, create, rename, edit external_id/display_name, add/delete images, visual search.

Mounted in the main app (DB + models/remote GPU) and the standalone dashboard (disk/DB).
Visual search and live gallery updates run when a ShelfPipeline is on app.state.
"""

from __future__ import annotations

import csv
import io
import time
from pathlib import Path
from urllib.parse import quote

import anyio
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from db import DbError
from enroll import (
    IMAGE_EXTENSIONS,
    PACKAGING_CLASSES,
    EnrollError,
    add_image_bytes,
    create_sku,
    decode_image,
    delete_image,
    delete_sku,
    list_sku_images,
    move_sku,
    posix_from_cwd,
    sanitize_packaging,
    sanitize_sku_id,
    sku_dir_of,
)
from perf_log import get_perf_logger
from remote_gpu import RemoteGpuError
from upload_utils import (
    MAX_BATCH_UPLOAD_BYTES,
    MAX_UPLOAD_BYTES,
    configure_image_safety,
    read_upload_bounded,
)

configure_image_safety()

GALLERY_ROOT = Path("data/single_products")
GALLERY_DIR = Path("gallery")
MIN_GOOD_IMAGES = 3
MAX_FILES_PER_REQUEST = 30

router = APIRouter(prefix="/api/catalog", tags=["catalog"])


class CreateSkuBody(BaseModel):
    sku_id: str | None = Field(None)
    packaging_type: str = Field(..., min_length=1)
    external_id: str | None = Field(None, max_length=120)
    display_name: str | None = Field(None, max_length=160)


class PatchSkuBody(BaseModel):
    sku_id: str | None = None
    packaging_type: str | None = None
    external_id: str | None = Field(None, max_length=120)
    display_name: str | None = Field(None, max_length=160)


def pipeline_of(request: Request):
    return getattr(request.app.state, "pipeline", None)


def db_of(request: Request):
    return getattr(request.app.state, "db", None)


def media_url(packaging: str, sku_id: str, filename: str) -> str:
    return f"/api/catalog/media/{quote(packaging)}/{quote(sku_id)}/{quote(filename)}"


def url_from_entry_path(image_path: str | None) -> str | None:
    if not image_path:
        return None
    parts = Path(image_path).as_posix().split("/")
    for i, part in enumerate(parts):
        if part in PACKAGING_CLASSES and i + 2 < len(parts):
            return media_url(part, parts[i + 1], parts[i + 2])
    return None


def image_info(path: Path, packaging: str, sku_id: str) -> dict:
    width = height = 0
    try:
        with Image.open(path) as image:
            width, height = image.size
    except Exception:
        pass
    st = path.stat()
    return {
        "name": path.name,
        "url": media_url(packaging, sku_id, path.name),
        "w": width,
        "h": height,
        "bytes": st.st_size,
    }


def flags_for(n_images: int) -> list[str]:
    if n_images <= 0:
        return ["empty"]
    if n_images == 1:
        return ["single"]
    if n_images < MIN_GOOD_IMAGES:
        return ["few"]
    return []


def index_status(gallery_root: Path, app_db=None) -> dict:
    if app_db is not None:
        return app_db.gallery_index_stats()
    meta_path = GALLERY_DIR / "metadata.json"
    index_path = GALLERY_DIR / "faiss.index"
    if not meta_path.is_file() or not index_path.is_file():
        return {"exists": False, "stale": True}
    import json

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    entry_paths = {entry["image_path"] for entry in meta.get("entries", [])}
    disk_paths: set[str] = set()
    for packaging in PACKAGING_CLASSES:
        class_dir = gallery_root / packaging
        if not class_dir.is_dir():
            continue
        for sku_dir in class_dir.iterdir():
            if not sku_dir.is_dir():
                continue
            for image in list_sku_images(sku_dir):
                disk_paths.add(posix_from_cwd(image))
    new_on_disk = disk_paths - entry_paths
    gone = entry_paths - disk_paths
    return {
        "exists": True,
        "model": meta.get("model"),
        "num_vectors": meta.get("num_vectors"),
        "stale": bool(new_on_disk or gone),
        "new_on_disk": len(new_on_disk),
        "missing_on_disk": len(gone),
    }


def list_catalog_skus(gallery_root: Path, app_db=None) -> list[dict]:
    db_map: dict[tuple[str, str], dict] = {}
    if app_db is not None:
        for row in app_db.list_skus():
            db_map[(row["packaging_type"], row["sku_id"])] = row

    rows: list[dict] = []
    for packaging in PACKAGING_CLASSES:
        class_dir = gallery_root / packaging
        if not class_dir.is_dir():
            continue
        for sku_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            images = list_sku_images(sku_dir)
            thumb = images[0] if images else None
            db_info = db_map.get((packaging, sku_dir.name))
            rows.append(
                {
                    "sku_id": sku_dir.name,
                    "packaging_type": packaging,
                    "external_id": db_info.get("external_id") if db_info else None,
                    "display_name": db_info.get("display_name") if db_info else None,
                    "metadata_reviewed": bool(db_info.get("metadata_reviewed", False)) if db_info else False,
                    "pending_embed": db_info.get("pending_images", 0) if db_info else 0,
                    "n_images": len(images),
                    "thumb_url": media_url(packaging, sku_dir.name, thumb.name) if thumb else None,
                    "flags": flags_for(len(images)),
                }
            )
    return rows


def http_enroll(exc: Exception) -> HTTPException:
    return HTTPException(400, str(exc))


async def sync_add(request: Request, saved: list[dict]) -> tuple[bool, dict[str, float]]:
    pipeline = pipeline_of(request)
    app_db = db_of(request)
    fresh = [row for row in saved if not row.get("already_existed")]
    if not fresh:
        return (pipeline is not None), {}

    records = [
        {
            "sku_id": row["sku_id"],
            "packaging_type": row["packaging_type"],
            "image_path": row["image_path"],
            "filename": row.get("filename"),
        }
        for row in fresh
    ]
    if pipeline is None:
        if app_db is not None:
            app_db.upsert_gallery_images(records, None, status="pending_embed")
        return False, {}

    images = []
    for row in fresh:
        path = GALLERY_ROOT / row["path"]
        with Image.open(path) as im:
            images.append(ImageOps.exif_transpose(im).convert("RGB"))
    try:
        timings = await anyio.to_thread.run_sync(pipeline.add_gallery_images, records, images)
        return True, timings or {}
    except RemoteGpuError:
        pipeline.record_pending_gallery_images(records)
        raise


async def sync_remove(request: Request, image_paths: list[str]) -> bool:
    pipeline = pipeline_of(request)
    app_db = db_of(request)
    if not image_paths:
        return pipeline is not None or app_db is not None
    if pipeline is not None:
        await anyio.to_thread.run_sync(pipeline.remove_gallery_paths, image_paths)
        return True
    if app_db is not None:
        await anyio.to_thread.run_sync(app_db.remove_gallery_paths, image_paths)
        return True
    return False


async def sync_rename(
    request: Request,
    result: dict,
    *,
    external_id: str | None = None,
    display_name: str | None = None,
) -> bool:
    pipeline = pipeline_of(request)
    app_db = db_of(request)
    if not result.get("moved"):
        return pipeline is not None or app_db is not None
    if pipeline is not None:
        await anyio.to_thread.run_sync(
            lambda: pipeline.rename_gallery_sku(
                result["from_sku_id"],
                result["from_packaging_type"],
                result["sku_id"],
                result["packaging_type"],
                result["path_map"],
                external_id=external_id,
                display_name=display_name,
            )
        )
        return True
    if app_db is not None:
        await anyio.to_thread.run_sync(
            lambda: app_db.rename_sku(
                result["from_sku_id"],
                result["from_packaging_type"],
                result["sku_id"],
                result["packaging_type"],
                result["path_map"],
                external_id=external_id,
                display_name=display_name,
            )
        )
        return True
    return False


@router.get("/skus")
def list_skus_api(request: Request) -> dict:
    app_db = db_of(request)
    rows = list_catalog_skus(GALLERY_ROOT, app_db=app_db)
    n_images = sum(row["n_images"] for row in rows)
    return {
        "skus": rows,
        "min_good_images": MIN_GOOD_IMAGES,
        "summary": {
            "n_skus": len(rows),
            "n_images": n_images,
            "n_need_photos": sum(1 for row in rows if row["n_images"] < MIN_GOOD_IMAGES),
            "n_empty": sum(1 for row in rows if row["n_images"] == 0),
            "by_packaging": {
                pack: {
                    "skus": sum(1 for row in rows if row["packaging_type"] == pack),
                    "images": sum(row["n_images"] for row in rows if row["packaging_type"] == pack),
                }
                for pack in PACKAGING_CLASSES
            },
        },
        "index": index_status(GALLERY_ROOT, app_db=app_db),
        "visual_search": pipeline_of(request) is not None,
    }


@router.post("/skus")
def create_sku_api(request: Request, body: CreateSkuBody) -> dict:
    raw_sku_id = (body.sku_id or "").strip()
    if not raw_sku_id and body.display_name and body.display_name.strip():
        raw_sku_id = body.display_name.strip().lower()
    if not raw_sku_id:
        raise HTTPException(400, "Provide a designation or folder SKU id.")
    try:
        created = create_sku(GALLERY_ROOT, raw_sku_id, body.packaging_type)
    except EnrollError as exc:
        raise http_enroll(exc)
    app_db = db_of(request)
    if app_db is not None:
        try:
            row = app_db.ensure_sku(
                created["sku_id"],
                created["packaging_type"],
                external_id=body.external_id,
                display_name=body.display_name,
            )
            created["external_id"] = row["external_id"]
            created["display_name"] = row["display_name"]
            created["metadata_reviewed"] = bool(row.get("metadata_reviewed", False))
        except DbError as exc:
            raise http_enroll(exc)
    return created


@router.get("/metadata/export-csv")
def export_metadata_csv(request: Request) -> Response:
    """Export all SKUs (folder key, packaging, external_id, designation) as UTF-8 CSV."""
    app_db = db_of(request)
    if app_db is None:
        raise HTTPException(503, "Database is not initialized.")
    rows = list_catalog_skus(GALLERY_ROOT, app_db=app_db)
    # Ensure every disk SKU has an initialized DB row so external_id & display_name are populated.
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["sku_id", "packaging_type", "external_id", "display_name", "metadata_reviewed"])
    for row in rows:
        sku_row = app_db.ensure_sku(row["sku_id"], row["packaging_type"])
        writer.writerow(
            [
                sku_row["sku_id"],
                sku_row["packaging_type"],
                sku_row["external_id"],
                sku_row["display_name"],
                1 if sku_row.get("metadata_reviewed") else 0,
            ]
        )
    csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="sku_metadata.csv"'},
    )


@router.post("/metadata/import-csv")
async def import_metadata_csv(
    request: Request,
    file: UploadFile = File(...),
    dry_run: bool = Query(True),
) -> dict:
    """Validate and optionally apply bulk external_id / designation CSV updates."""
    app_db = db_of(request)
    if app_db is None:
        raise HTTPException(503, "Database is not initialized.")

    raw_bytes = await read_upload_bounded(file, max_bytes=5 * 1024 * 1024)
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise HTTPException(400, f"Could not decode CSV file: {exc}") from exc

    text = text.strip()
    if not text:
        raise HTTPException(400, "CSV file is empty.")

    sample = text[:4096]
    delimiter = ";" if sample.count(";") > sample.count(",") else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        raise HTTPException(400, "CSV file has no header row.")

    norm_headers = {(h or "").strip().lower(): h for h in reader.fieldnames if h}
    if "sku_id" not in norm_headers or "packaging_type" not in norm_headers:
        raise HTTPException(
            400,
            "CSV must include 'sku_id' and 'packaging_type' columns (export the template CSV first).",
        )

    parsed_rows: list[dict] = []
    for raw_row in reader:
        lowered = {(k or "").strip().lower(): (v if v is not None else "") for k, v in raw_row.items()}
        if not any(v.strip() for v in lowered.values()):
            continue
        parsed_rows.append(
            {
                "sku_id": lowered.get("sku_id", ""),
                "packaging_type": lowered.get("packaging_type", ""),
                "external_id": lowered.get("external_id"),
                "display_name": lowered.get("display_name") or lowered.get("designation"),
                "metadata_reviewed": lowered.get("metadata_reviewed"),
            }
        )

    if not parsed_rows:
        raise HTTPException(400, "CSV contains no data rows.")

    # Ensure every existing disk SKU is present in DB before matching.
    for disk_row in list_catalog_skus(GALLERY_ROOT, app_db=app_db):
        if not disk_row.get("external_id"):
            app_db.ensure_sku(disk_row["sku_id"], disk_row["packaging_type"])

    try:
        result = await anyio.to_thread.run_sync(
            lambda: app_db.bulk_update_sku_metadata(parsed_rows, dry_run=dry_run)
        )
    except DbError as exc:
        raise HTTPException(400, str(exc))

    if not dry_run and result.get("ok") and result.get("updated", 0) > 0:
        pipeline = pipeline_of(request)
        if pipeline is not None:
            await anyio.to_thread.run_sync(pipeline.refresh_snapshot)
    return result


@router.get("/skus/{packaging}/{sku_id}")
def sku_detail(request: Request, packaging: str, sku_id: str) -> dict:
    try:
        packaging = sanitize_packaging(packaging)
        sku_id = sanitize_sku_id(sku_id)
        sku_dir = sku_dir_of(GALLERY_ROOT, packaging, sku_id)
    except EnrollError as exc:
        raise http_enroll(exc)
    if not sku_dir.is_dir():
        raise HTTPException(404, "SKU not found.")
    images = [image_info(path, packaging, sku_id) for path in list_sku_images(sku_dir)]
    app_db = db_of(request)
    db_map: dict[tuple[str, str], dict] = {}
    if app_db is not None:
        for r in app_db.list_skus():
            db_map[(r["packaging_type"], r["sku_id"])] = r
    neighbors: list[dict] = []
    pipeline = pipeline_of(request)
    if pipeline is not None:
        for row in pipeline.neighbors_of(sku_id, packaging):
            n_info = db_map.get((row["packaging_type"], row["sku_id"]))
            neighbors.append(
                {
                    **row,
                    "display_name": n_info["display_name"] if n_info else None,
                    "external_id": n_info["external_id"] if n_info else None,
                    "image_url": url_from_entry_path(row.get("match_path")),
                }
            )
    db_sku = app_db.ensure_sku(sku_id, packaging) if app_db is not None else None
    return {
        "sku_id": sku_id,
        "packaging_type": packaging,
        "external_id": db_sku["external_id"] if db_sku else None,
        "display_name": db_sku["display_name"] if db_sku else None,
        "metadata_reviewed": bool(db_sku.get("metadata_reviewed", False)) if db_sku else False,
        "n_images": len(images),
        "flags": flags_for(len(images)),
        "images": images,
        "neighbors": neighbors,
        "min_good_images": MIN_GOOD_IMAGES,
    }


@router.patch("/skus/{packaging}/{sku_id}")
async def patch_sku(request: Request, packaging: str, sku_id: str, body: PatchSkuBody) -> dict:
    try:
        result = move_sku(
            GALLERY_ROOT,
            sku_id,
            packaging,
            new_sku_id=body.sku_id,
            new_packaging_type=body.packaging_type,
        )
    except EnrollError as exc:
        raise http_enroll(exc)

    app_db = db_of(request)
    pipeline = pipeline_of(request)
    try:
        if result.get("moved"):
            indexed = await sync_rename(
                request,
                result,
                external_id=body.external_id,
                display_name=body.display_name,
            )
            if app_db is not None:
                updated = app_db.get_sku(result["sku_id"], result["packaging_type"])
                if updated is not None:
                    result["external_id"] = updated["external_id"]
                    result["display_name"] = updated["display_name"]
        else:
            indexed = pipeline is not None or app_db is not None
            if app_db is not None and (body.external_id is not None or body.display_name is not None):
                app_db.ensure_sku(result["sku_id"], result["packaging_type"])
                updated = await anyio.to_thread.run_sync(
                    lambda: app_db.update_sku_metadata(
                        result["sku_id"],
                        result["packaging_type"],
                        external_id=body.external_id,
                        display_name=body.display_name,
                    )
                )
                result["external_id"] = updated["external_id"]
                result["display_name"] = updated["display_name"]
                if pipeline is not None:
                    await anyio.to_thread.run_sync(pipeline.refresh_snapshot)
    except DbError as exc:
        raise http_enroll(exc)

    result["indexed"] = indexed
    return result


@router.delete("/skus/{packaging}/{sku_id}")
async def delete_sku_api(
    request: Request,
    packaging: str,
    sku_id: str,
    force: bool = Query(False),
) -> dict:
    try:
        result = delete_sku(GALLERY_ROOT, sku_id, packaging, force=force)
    except EnrollError as exc:
        raise http_enroll(exc)
    indexed = await sync_remove(request, result["removed_images"])
    app_db = db_of(request)
    if app_db is not None:
        await anyio.to_thread.run_sync(app_db.delete_sku, result["sku_id"], result["packaging_type"])
        pipeline = pipeline_of(request)
        if pipeline is not None:
            await anyio.to_thread.run_sync(pipeline.refresh_snapshot)
    result["indexed"] = indexed
    return result


@router.post("/skus/{packaging}/{sku_id}/images")
async def add_images_api(
    request: Request,
    packaging: str,
    sku_id: str,
    files: list[UploadFile] = File(...),
) -> dict:
    t_req = time.perf_counter()
    if not files:
        raise HTTPException(400, "No files uploaded.")
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(400, f"Too many files (max {MAX_FILES_PER_REQUEST}).")
    saved: list[dict] = []
    errors: list[str] = []
    total_bytes = 0
    for upload in files:
        remaining = MAX_BATCH_UPLOAD_BYTES - total_bytes
        if remaining <= 0:
            raise HTTPException(413, "Total batch upload exceeds 100 MB limit.")
        try:
            data = await read_upload_bounded(
                upload,
                max_bytes=min(MAX_UPLOAD_BYTES, remaining),
                allow_empty=True,
            )
        except HTTPException as exc:
            if exc.status_code == 413:
                errors.append(f"{upload.filename}: file too large (max 25 MB)")
                continue
            raise
        total_bytes += len(data)
        try:
            saved.append(
                add_image_bytes(
                    GALLERY_ROOT,
                    sku_id,
                    packaging,
                    upload.filename or "image.jpg",
                    data,
                )
            )
        except EnrollError as exc:
            errors.append(f"{upload.filename}: {exc}")
    if not saved and errors:
        raise HTTPException(400, "; ".join(errors))
    add_timings: dict[str, float] = {}
    try:
        indexed, add_timings = await sync_add(request, saved)
    except RemoteGpuError as exc:
        indexed = False
        errors.append(f"Saved to disk & queued as pending_embed (GPU worker unavailable): {exc}")

    pipeline = pipeline_of(request)
    get_perf_logger().record(
        {
            "endpoint": "catalog_add_images",
            "mode": getattr(pipeline, "mode", "none") if pipeline else "none",
            "status": "ok" if indexed or pipeline is None else "partial",
            "http_status": 200,
            "upload_bytes": total_bytes,
            "n_images": len(saved),
            "timings_ms": {
                **add_timings,
                "request_total": round((time.perf_counter() - t_req) * 1000, 1),
            },
        }
    )
    return {
        "saved": saved,
        "errors": errors,
        "indexed": indexed,
        "sku_id": saved[0]["sku_id"] if saved else sanitize_sku_id(sku_id),
        "packaging_type": saved[0]["packaging_type"] if saved else packaging,
    }


@router.post("/reconcile")
async def reconcile_pending_api(request: Request) -> dict:
    """Retry embedding any gallery images queued with status='pending_embed'."""
    pipeline = pipeline_of(request)
    if pipeline is None:
        raise HTTPException(503, "Pipeline is not loaded.")
    try:
        return await anyio.to_thread.run_sync(pipeline.reconcile_pending_embeddings)
    except RemoteGpuError as exc:
        raise HTTPException(exc.status_code, str(exc))


@router.delete("/skus/{packaging}/{sku_id}/images/{filename}")
async def delete_image_api(
    request: Request,
    packaging: str,
    sku_id: str,
    filename: str,
) -> dict:
    try:
        result = delete_image(GALLERY_ROOT, sku_id, packaging, filename)
    except EnrollError as exc:
        raise http_enroll(exc)
    indexed = await sync_remove(request, [result["image_path"]])
    result["indexed"] = indexed
    return result


@router.post("/search-image")
async def search_image_api(request: Request, file: UploadFile = File(...)):
    t_req = time.perf_counter()
    perf = get_perf_logger()
    pipeline = pipeline_of(request)
    if pipeline is None:
        raise HTTPException(
            503,
            "Visual search needs the main app (models loaded). Run: python -m uvicorn app:app",
        )
    data = await read_upload_bounded(file, max_bytes=MAX_UPLOAD_BYTES)
    upload_read_ms = (time.perf_counter() - t_req) * 1000
    t_dec = time.perf_counter()
    try:
        image = decode_image(data)
    except EnrollError as exc:
        raise http_enroll(exc)
    decode_ms = (time.perf_counter() - t_dec) * 1000

    try:
        result = await anyio.to_thread.run_sync(pipeline.search_similar, image)
    except RemoteGpuError as exc:
        perf.record(
            {
                "endpoint": "catalog_search",
                "mode": getattr(pipeline, "mode", "unknown"),
                "status": "error",
                "http_status": exc.status_code,
                "error": str(exc),
                "upload_bytes": len(data),
                "timings_ms": {
                    "upload_read": round(upload_read_ms, 1),
                    "decode": round(decode_ms, 1),
                    "request_total": round((time.perf_counter() - t_req) * 1000, 1),
                },
            }
        )
        raise HTTPException(exc.status_code, str(exc))

    timings = {
        "upload_read": round(upload_read_ms, 1),
        "decode": round(decode_ms, 1),
        **(result.get("timings_ms") or {}),
        "request_total": round((time.perf_counter() - t_req) * 1000, 1),
    }
    perf.record(
        {
            "endpoint": "catalog_search",
            "mode": getattr(pipeline, "mode", "unknown"),
            "status": "ok",
            "http_status": 200,
            "upload_bytes": len(data),
            "n_images": 1,
            "timings_ms": timings,
        }
    )

    app_db = db_of(request)
    catalog = {(row["packaging_type"], row["sku_id"]): row for row in list_catalog_skus(GALLERY_ROOT, app_db=app_db)}
    skus = []
    for row in result["skus"]:
        info = catalog.get((row["packaging_type"], row["sku_id"]), {})
        skus.append(
            {
                **row,
                "external_id": info.get("external_id"),
                "display_name": info.get("display_name"),
                "n_images": info.get("n_images"),
                "thumb_url": info.get("thumb_url") or url_from_entry_path(row.get("match_path")),
                "image_url": url_from_entry_path(row.get("match_path")),
                "flags": info.get("flags", []),
            }
        )
    images = [
        {
            **row,
            "url": url_from_entry_path(row.get("image_path")),
        }
        for row in result["images"]
    ]
    return {"skus": skus, "images": images, "timings_ms": timings}


@router.get("/media/{packaging}/{sku_id}/{filename}")
def catalog_media(packaging: str, sku_id: str, filename: str):
    try:
        packaging = sanitize_packaging(packaging)
        sku_id = sanitize_sku_id(sku_id)
        sku_dir = sku_dir_of(GALLERY_ROOT, packaging, sku_id)
    except EnrollError:
        raise HTTPException(404)
    target = (sku_dir / Path(filename).name).resolve()
    if (
        not target.is_relative_to(sku_dir)
        or not target.is_file()
        or target.suffix.lower() not in IMAGE_EXTENSIONS
    ):
        raise HTTPException(404)
    return FileResponse(target)
