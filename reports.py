"""Mistake reports for shelf photos and individual crops.

Analysis results under tmp/web are pruned, so each report copies the shelf
photo (and the crop, when relevant) into data/reports/ for later review.

Used by the recognition UI and the data dashboard.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from enroll import CROP_NAME_RE, REQUEST_ID_RE, EnrollError, resolve_crop

REPORTS_ROOT = Path("data/reports")
RESULTS_ROOT = Path("tmp/web")
INDEX_NAME = "index.json"
MEDIA_NAMES = ("shelf.jpg", "annotated.jpg", "crop.jpg")
NOTE_MAX = 2000

SHELF_REASONS = {
    "missing_products": "Missing products",
    "extra_detections": "False detections",
    "bad_boxes": "Boxes poorly fitted",
    "wrong_counts": "Wrong facing counts",
    "other": "Other",
}

CROP_REASONS = {
    "wrong_sku": "Wrong SKU match",
    "should_be_unknown": "Should be unknown",
    "should_be_recognized": "Should be recognized",
    "not_a_product": "Not a product",
    "other": "Other",
}

REASON_LABELS = {**SHELF_REASONS, **CROP_REASONS}

router = APIRouter(prefix="/api/reports", tags=["reports"])
_index_lock = threading.Lock()


class ReportError(ValueError):
    """Invalid report payload or missing analysis files."""


class PredictedSnapshot(BaseModel):
    status: str | None = None
    sku_id: str | None = None
    packaging: str | None = None
    similarity: float | None = None
    margin: float | None = None
    reason: str | None = None
    det_conf: float | None = None
    runner_up: dict[str, Any] | None = None
    box: list[int] | None = None


class SummarySnapshot(BaseModel):
    total_detections: int | None = None
    recognized: int | None = None
    unknown: int | None = None


class CreateReportBody(BaseModel):
    kind: Literal["shelf", "crop"]
    request_id: str = Field(..., min_length=1, max_length=80)
    reason: str = Field(..., min_length=1, max_length=80)
    note: str = Field("", max_length=NOTE_MAX)
    crop_name: str | None = Field(None, max_length=120)
    crop_id: int | None = None
    predicted: PredictedSnapshot | None = None
    expected_sku: str | None = Field(None, max_length=120)
    expected_packaging: str | None = Field(None, max_length=40)
    summary: SummarySnapshot | None = None
    source_filename: str | None = Field(None, max_length=260)


def reasons_catalog() -> dict:
    return {
        "shelf": [{"id": k, "label": v} for k, v in SHELF_REASONS.items()],
        "crop": [{"id": k, "label": v} for k, v in CROP_REASONS.items()],
    }


def _safe_request_id(request_id: str) -> str:
    value = (request_id or "").strip()
    if not REQUEST_ID_RE.fullmatch(value):
        raise ReportError("Invalid request_id.")
    return value


def _safe_report_id(report_id: str) -> str:
    value = (report_id or "").strip()
    if not REQUEST_ID_RE.fullmatch(value):
        raise ReportError("Invalid report id.")
    return value


def _clean_note(note: str | None) -> str:
    return (note or "").strip()[:NOTE_MAX]


def _clean_optional(value: str | None, limit: int) -> str | None:
    text = (value or "").strip()
    if not text:
        return None
    return text[:limit]


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_if_exists(src: Path, dest: Path) -> bool:
    if not src.is_file():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return True


def _result_dir(results_root: Path, request_id: str) -> Path:
    request_id = _safe_request_id(request_id)
    folder = (results_root / request_id).resolve()
    root = results_root.resolve()
    if not folder.is_relative_to(root) or not folder.is_dir():
        raise ReportError("Analysis result not found. Analyze the photo again.")
    return folder


def _index_path(reports_root: Path) -> Path:
    return reports_root / INDEX_NAME


def _dedupe_reports(items: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for item in items:
        report_id = item.get("id")
        if not report_id or report_id in seen:
            continue
        seen.add(report_id)
        unique.append(item)
    return unique


def _load_index(reports_root: Path) -> list[dict]:
    path = _index_path(reports_root)
    if path.is_file():
        try:
            data = _read_json(path)
            if isinstance(data, list):
                return _dedupe_reports(data)
        except (OSError, json.JSONDecodeError):
            pass
    return _rebuild_index(reports_root)


def _rebuild_index(reports_root: Path) -> list[dict]:
    items: list[dict] = []
    if reports_root.is_dir():
        for folder in reports_root.iterdir():
            meta = folder / "report.json"
            if not folder.is_dir() or not meta.is_file():
                continue
            try:
                report = _read_json(meta)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(report, dict) and report.get("id"):
                items.append(report)
    items.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    _write_json(_index_path(reports_root), items)
    return items


def _save_index(reports_root: Path, items: list[dict]) -> None:
    _write_json(_index_path(reports_root), items)


def _media_urls(report: dict) -> dict[str, str | None]:
    report_id = report["id"]
    files = report.get("files") or {}
    urls = {}
    for key in ("shelf", "annotated", "crop"):
        name = files.get(key)
        urls[f"{key}_url"] = f"/api/reports/media/{report_id}/{name}" if name else None
    return urls


def public_report(report: dict) -> dict:
    out = dict(report)
    out["reason_label"] = REASON_LABELS.get(report.get("reason") or "", report.get("reason") or "")
    out.update(_media_urls(report))
    return out


def _counts(items: list[dict]) -> dict:
    by_reason: dict[str, int] = {}
    shelf = crop = 0
    for item in items:
        kind = item.get("kind")
        if kind == "shelf":
            shelf += 1
        elif kind == "crop":
            crop += 1
        reason = item.get("reason") or "other"
        by_reason[reason] = by_reason.get(reason, 0) + 1
    return {
        "total": len(items),
        "shelf": shelf,
        "crop": crop,
        "by_reason": by_reason,
    }


def create_report(
    *,
    results_root: Path,
    reports_root: Path,
    payload: dict,
    app_db=None,
    storage=None,
    cropper=None,
) -> dict:
    kind = payload.get("kind")
    if kind not in ("shelf", "crop"):
        raise ReportError("kind must be 'shelf' or 'crop'.")

    allowed = SHELF_REASONS if kind == "shelf" else CROP_REASONS
    reason = (payload.get("reason") or "").strip()
    if reason not in allowed:
        raise ReportError("Unknown report reason.")

    note = _clean_note(payload.get("note"))
    if reason == "other" and not note:
        raise ReportError("Please write a reason.")

    request_id = _safe_request_id(payload.get("request_id") or "")

    # Prefer DB + object storage (Phase 1); fall back to legacy tmp/web directory.
    scan = app_db.get_scan(request_id, include_detections=False) if (app_db is not None and storage is not None) else None
    shelf_bytes: bytes | None = None
    crop_bytes: bytes | None = None
    shelf_src: Path | None = None
    annotated_src: Path | None = None
    crop_src: Path | None = None
    crop_name = None

    if scan is not None:
        try:
            shelf_bytes = storage.get_bytes(scan["image_key"])
        except Exception as exc:
            raise ReportError("Shelf photo is no longer available in storage.") from exc
        if kind == "crop":
            det_id = payload.get("crop_id")
            raw_name = (payload.get("crop_name") or "").strip()
            if det_id is None and raw_name:
                if raw_name.isdigit():
                    det_id = int(raw_name)
                elif "_" in raw_name and raw_name.split("_", 1)[0].isdigit():
                    det_id = int(raw_name.split("_", 1)[0])
            if det_id is None:
                raise ReportError("crop_id or crop_name is required for crop reports.")
            det_row = app_db.get_scan_detection(request_id, int(det_id))
            if det_row is None:
                raise ReportError("Crop not found.")
            if cropper is None:
                from storage import OnDemandCropper

                cropper = OnDemandCropper()
            crop_bytes = cropper.slice_crop_jpeg(storage, scan["image_key"], det_row["box"])
            crop_name = raw_name or f"{int(det_id):04d}_{det_row['det_conf']:.2f}.jpg"
    else:
        result_dir = _result_dir(results_root, request_id)
        shelf_src = result_dir / "plain.jpg"
        if not shelf_src.is_file():
            raise ReportError("Shelf photo is no longer on disk. Analyze it again.")
        annotated_src = result_dir / "annotated.jpg"
        if kind == "crop":
            raw_name = (payload.get("crop_name") or "").strip()
            if not raw_name:
                raise ReportError("crop_name is required for crop reports.")
            try:
                crop_src = resolve_crop(results_root, request_id, raw_name)
            except EnrollError as exc:
                raise ReportError(str(exc)) from exc
            crop_name = crop_src.name

    report_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    dest = reports_root / report_id
    dest.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {}
    if shelf_bytes is not None:
        (dest / "shelf.jpg").write_bytes(shelf_bytes)
        files["shelf"] = "shelf.jpg"
    elif shelf_src is not None and _copy_if_exists(shelf_src, dest / "shelf.jpg"):
        files["shelf"] = "shelf.jpg"
    if annotated_src is not None and _copy_if_exists(annotated_src, dest / "annotated.jpg"):
        files["annotated"] = "annotated.jpg"
    if crop_bytes is not None:
        (dest / "crop.jpg").write_bytes(crop_bytes)
        files["crop"] = "crop.jpg"
    elif crop_src is not None:
        if not _copy_if_exists(crop_src, dest / "crop.jpg"):
            raise ReportError("Could not copy the crop image.")
        files["crop"] = "crop.jpg"

    predicted = payload.get("predicted")
    if isinstance(predicted, dict):
        predicted = {k: v for k, v in predicted.items() if v is not None}
        if not predicted:
            predicted = None

    summary = payload.get("summary")
    if isinstance(summary, dict):
        summary = {k: v for k, v in summary.items() if v is not None}
        if not summary:
            summary = None

    report = {
        "id": report_id,
        "kind": kind,
        "reason": reason,
        "note": note,
        "request_id": request_id,
        "source_filename": _clean_optional(payload.get("source_filename"), 260),
        "crop_name": crop_name,
        "crop_id": payload.get("crop_id"),
        "predicted": predicted,
        "expected_sku": _clean_optional(payload.get("expected_sku"), 120),
        "expected_packaging": _clean_optional(payload.get("expected_packaging"), 40),
        "summary": summary,
        "files": files,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    _write_json(dest / "report.json", report)
    with _index_lock:
        items = [r for r in _load_index(reports_root) if r.get("id") != report_id]
        items.insert(0, report)
        _save_index(reports_root, items)
    return public_report(report)


def list_reports(
    reports_root: Path,
    *,
    kind: str | None = None,
    reason: str | None = None,
) -> dict:
    with _index_lock:
        items = _load_index(reports_root)
    counts = _counts(items)
    filtered = items
    if kind in ("shelf", "crop"):
        filtered = [r for r in filtered if r.get("kind") == kind]
    if reason:
        filtered = [r for r in filtered if r.get("reason") == reason]
    return {
        "reports": [public_report(r) for r in filtered],
        "counts": counts,
    }


def get_report(reports_root: Path, report_id: str) -> dict:
    report_id = _safe_report_id(report_id)
    path = reports_root / report_id / "report.json"
    if not path.is_file():
        raise ReportError("Report not found.")
    return public_report(_read_json(path))


def delete_report(reports_root: Path, report_id: str) -> dict:
    report_id = _safe_report_id(report_id)
    folder = (reports_root / report_id).resolve()
    root = reports_root.resolve()
    if not folder.is_relative_to(root) or not folder.is_dir():
        raise ReportError("Report not found.")
    for f in folder.rglob("*"):
        if f.is_file():
            f.unlink(missing_ok=True)
    for d in sorted(folder.rglob("*"), reverse=True):
        if d.is_dir():
            d.rmdir()
    folder.rmdir()
    with _index_lock:
        items = [r for r in _load_index(reports_root) if r.get("id") != report_id]
        _save_index(reports_root, items)
    return {"deleted": True, "id": report_id}


def media_file(reports_root: Path, report_id: str, filename: str) -> Path:
    report_id = _safe_report_id(report_id)
    name = Path((filename or "").strip()).name
    if name not in MEDIA_NAMES or not CROP_NAME_RE.fullmatch(name):
        raise ReportError("File not found.")
    path = (reports_root / report_id / name).resolve()
    root = (reports_root / report_id).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ReportError("File not found.")
    return path


def _http_error(exc: ReportError, status: int = 400) -> HTTPException:
    return HTTPException(status, str(exc))


@router.get("/reasons")
def reasons_api() -> dict:
    return reasons_catalog()


@router.get("")
@router.get("/")
def list_api(
    kind: str | None = Query(None),
    reason: str | None = Query(None),
) -> dict:
    return list_reports(REPORTS_ROOT, kind=kind, reason=reason)


@router.post("")
@router.post("/")
def create_api(request: Request, body: CreateReportBody) -> dict:
    try:
        return create_report(
            results_root=RESULTS_ROOT,
            reports_root=REPORTS_ROOT,
            payload=body.model_dump(),
            app_db=getattr(request.app.state, "db", None),
            storage=getattr(request.app.state, "storage", None),
            cropper=getattr(request.app.state, "cropper", None),
        )
    except ReportError as exc:
        raise _http_error(exc) from exc


@router.get("/media/{report_id}/{filename}")
def media_api(report_id: str, filename: str):
    try:
        path = media_file(REPORTS_ROOT, report_id, filename)
    except ReportError as exc:
        raise HTTPException(404, str(exc)) from exc
    return FileResponse(path)


@router.get("/{report_id}")
def get_api(report_id: str) -> dict:
    try:
        return get_report(REPORTS_ROOT, report_id)
    except ReportError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.delete("/{report_id}")
def delete_api(report_id: str) -> dict:
    try:
        return delete_report(REPORTS_ROOT, report_id)
    except ReportError as exc:
        raise HTTPException(404, str(exc)) from exc
