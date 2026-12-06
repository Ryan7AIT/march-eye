"""Compare saved training runs under runs/. No models and no GPU are loaded.

Reads YOLO ``results.csv`` / ``args.yaml`` and DINOv3 ``train_info.json``, plus
the plot images those runs already wrote. Predict dumps under
``runs/detect/predict*`` contribute one annotated shelf image each; crops are
not listed.

Endpoints (all under /api/eval):
    GET /runs          detectors, embedders, and predict dumps
    GET /media/...     image files under runs/
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

logger = logging.getLogger("eval-runs")

RUNS_ROOT = Path("runs")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SKIP_DIRS = {"crops", "weights", "tmp", "__pycache__"}

# Plot files worth showing. Training mosaics (train_batch*.jpg) are left out.
CURVE_FILES = (
    ("results.png", "results", "Results"),
    ("BoxPR_curve.png", "pr", "PR curve"),
    ("BoxP_curve.png", "precision", "Precision curve"),
    ("BoxR_curve.png", "recall", "Recall curve"),
    ("BoxF1_curve.png", "f1", "F1 curve"),
    ("confusion_matrix.png", "confusion", "Confusion matrix"),
    ("confusion_matrix_normalized.png", "confusion_norm", "Confusion matrix (normalized)"),
    ("labels.jpg", "labels", "Labels"),
    ("loss.png", "loss", "Loss"),
)

VAL_IMAGE_RE = re.compile(
    r"^val_batch(\d+)_(labels|pred)\.(?:jpg|jpeg|png|webp)$",
    re.IGNORECASE,
)
YAML_LINE_RE = re.compile(r"^([A-Za-z0-9_]+):\s*(.*)$")
ARGS_KEYS = {"epochs", "imgsz", "model", "batch", "name"}

router = APIRouter(prefix="/api/eval", tags=["eval"])


def _num(value: object, ndigits: int = 6) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return round(number, ndigits)


def _as_int(value: object) -> int | None:
    number = _num(value, ndigits=6)
    if number is None:
        return None
    return int(number)


def _media_url(runs_root: Path, path: Path) -> str:
    rel = path.relative_to(runs_root).as_posix()
    return "/api/eval/media/" + quote(rel)


def _rel_id(runs_root: Path, folder: Path) -> str:
    return folder.relative_to(runs_root).as_posix()


def _natural_key(text: str) -> list:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def _visible_dirs(names: list[str]) -> list[str]:
    return [name for name in names if not name.startswith(".") and name.lower() not in SKIP_DIRS]


def _has_weight_files(folder: Path) -> bool:
    weights = folder / "weights"
    if not weights.is_dir():
        return False
    return any(path.is_file() and path.suffix.lower() == ".pt" for path in weights.iterdir())


def _epoch_of(row: dict) -> int | None:
    for key, value in row.items():
        if key and key.strip().lower() == "epoch":
            return _as_int(value)
    return None


def _metric_row(row: dict) -> dict:
    folded = {
        key: key.strip().lower().replace(" ", "")
        for key in row
        if key
    }

    def pick(match) -> float | None:
        for original, key in folded.items():
            if match(key):
                return _num(row[original])
        return None

    return {
        "precision": pick(lambda key: "precision" in key),
        "recall": pick(lambda key: "recall" in key and "map" not in key),
        "map50": pick(lambda key: "map50" in key and "95" not in key),
        "map50_95": pick(lambda key: "map50-95" in key or "map50_95" in key),
    }


def _parse_results_csv(path: Path) -> tuple[dict | None, int | None]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if any((value or "").strip() for value in row.values())]
    if not rows:
        return None, None

    best_value = None
    best_epoch = None
    for row in rows:
        score = _metric_row(row)["map50_95"]
        if score is None:
            continue
        if best_value is None or score > best_value:
            best_value = score
            best_epoch = _epoch_of(row)

    metrics = _metric_row(rows[-1])
    metrics["best_map50_95"] = best_value
    metrics["best_epoch"] = best_epoch
    return metrics, _epoch_of(rows[-1]) or len(rows)


def _coerce_scalar(raw: str):
    value = re.split(r"\s+#", raw, maxsplit=1)[0].strip().strip("'\"")
    if value in {"", "null", "None", "~"}:
        return None
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    number = _num(value)
    if number is None:
        return value
    if number.is_integer() and "." not in value and "e" not in value.lower():
        return int(number)
    return number


def _parse_args_yaml(path: Path) -> dict:
    found: dict = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line[0] in " \t#-" or line.startswith("---"):
            continue
        match = YAML_LINE_RE.match(line)
        if match is None:
            continue
        key, raw = match.group(1), match.group(2)
        if key in ARGS_KEYS:
            found[key] = _coerce_scalar(raw)
    return found


def _model_name(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return Path(value.replace("\\", "/")).name


def _curve_images(folder: Path, runs_root: Path) -> list[dict]:
    by_name = {path.name.lower(): path for path in folder.iterdir() if path.is_file()}
    images: list[dict] = []
    for filename, role, label in CURVE_FILES:
        path = by_name.get(filename.lower())
        if path is None:
            continue
        images.append(
            {
                "name": path.name,
                "role": role,
                "label": label,
                "url": _media_url(runs_root, path),
            }
        )

    batches: dict[int, dict[str, Path]] = {}
    for path in folder.iterdir():
        if not path.is_file():
            continue
        match = VAL_IMAGE_RE.match(path.name)
        if match is None:
            continue
        batches.setdefault(int(match.group(1)), {})[match.group(2).lower()] = path

    for batch in sorted(batches):
        for kind in ("labels", "pred"):
            path = batches[batch].get(kind)
            if path is None:
                continue
            images.append(
                {
                    "name": path.name,
                    "role": f"val_{kind}",
                    "label": f"Val batch {batch} {'labels' if kind == 'labels' else 'predictions'}",
                    "batch": batch,
                    "url": _media_url(runs_root, path),
                }
            )
    return images


def _read_detector(folder: Path, runs_root: Path) -> dict:
    metrics = None
    epochs_ran = None
    csv_path = folder / "results.csv"
    if csv_path.is_file():
        try:
            metrics, epochs_ran = _parse_results_csv(csv_path)
        except Exception:
            logger.warning("Could not read %s", csv_path, exc_info=True)

    args: dict = {}
    args_path = folder / "args.yaml"
    if args_path.is_file():
        try:
            args = _parse_args_yaml(args_path)
        except Exception:
            logger.warning("Could not read %s", args_path, exc_info=True)

    rel = _rel_id(runs_root, folder)
    return {
        "id": rel,
        "name": folder.name,
        "kind": "yolo_train",
        "path": "runs/" + rel,
        "epochs_ran": epochs_ran,
        "epochs": _as_int(args.get("epochs")),
        "imgsz": _as_int(args.get("imgsz")) if not isinstance(args.get("imgsz"), str) else args.get("imgsz"),
        "batch": args.get("batch"),
        "model": _model_name(args.get("model")),
        "weights": _has_weight_files(folder),
        "metrics": metrics,
        "images": _curve_images(folder, runs_root),
    }


def _read_embedder(folder: Path, runs_root: Path) -> dict:
    info: dict = {}
    info_path = folder / "train_info.json"
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if not isinstance(info, dict):
            info = {}
    except Exception:
        logger.warning("Could not read %s", info_path, exc_info=True)

    rel = _rel_id(runs_root, folder)
    loss = info.get("loss")
    sampler = info.get("sampler")
    return {
        "id": rel,
        "name": folder.name,
        "kind": "embedder",
        "path": "runs/" + rel,
        "steps": _as_int(info.get("steps")),
        "final_ema_loss": _num(info.get("final_ema_loss")),
        "final_batch_recall1": _num(info.get("final_batch_recall1")),
        "train_skus": _as_int(info.get("train_skus")),
        "train_images": _as_int(info.get("train_images")),
        "sampler": sampler if isinstance(sampler, str) else None,
        "loss": loss if isinstance(loss, str) else None,
        "base_model": info.get("base_model") if isinstance(info.get("base_model"), str) else None,
        "images": _curve_images(folder, runs_root),
    }


def _read_predict(folder: Path, runs_root: Path) -> dict:
    images = []
    for path in sorted(folder.iterdir(), key=lambda item: item.name.lower()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        images.append(
            {
                "name": path.name,
                "role": "annotated",
                "label": path.name,
                "url": _media_url(runs_root, path),
            }
        )
    rel = _rel_id(runs_root, folder)
    return {
        "id": rel,
        "name": folder.name,
        "kind": "yolo_predict",
        "path": "runs/" + rel,
        "images": images,
    }


def _is_predict_dir(folder: Path) -> bool:
    return folder.parent.name == "detect" and folder.name.startswith("predict")


def _best(rows: list[dict], pick, higher: bool = True) -> dict:
    winner_id = None
    winner = None
    for row in rows:
        value = pick(row)
        if value is None:
            continue
        if winner is None or (value > winner if higher else value < winner):
            winner = value
            winner_id = row["id"]
    return {"id": winner_id, "value": winner}


def scan_runs(runs_root: Path | None = None) -> dict:
    """Classify every saved run under ``runs_root`` (default: ``runs/``)."""
    root = RUNS_ROOT if runs_root is None else runs_root
    detectors: list[dict] = []
    embedders: list[dict] = []
    predicts: list[dict] = []

    if root.is_dir():
        for current_name, dirnames, _filenames in os.walk(root):
            current = Path(current_name)
            if current == root:
                dirnames[:] = _visible_dirs(dirnames)
                continue
            if _is_predict_dir(current):
                predicts.append(_read_predict(current, root))
                dirnames.clear()
                continue
            if (current / "train_info.json").is_file():
                embedders.append(_read_embedder(current, root))
                dirnames.clear()
                continue
            if (current / "results.csv").is_file() or _has_weight_files(current):
                detectors.append(_read_detector(current, root))
                dirnames.clear()
                continue
            dirnames[:] = _visible_dirs(dirnames)

    detectors.sort(key=lambda row: row["id"].lower())
    embedders.sort(key=lambda row: row["id"].lower())
    predicts.sort(key=lambda row: _natural_key(row["id"]))

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "detectors": detectors,
        "embedders": embedders,
        "predicts": predicts,
        "summary": {
            "n_detectors": len(detectors),
            "n_embedders": len(embedders),
            "n_predicts": len(predicts),
            "best_map50": _best(
                detectors,
                lambda row: None if not row.get("metrics") else row["metrics"].get("map50"),
            ),
            "best_batch_recall1": _best(
                embedders,
                lambda row: row.get("final_batch_recall1"),
            ),
        },
    }


def resolve_media(runs_root: Path, rel: str) -> Path:
    """Return an image under ``runs_root`` or raise 404."""
    root = runs_root.resolve()
    target = (root / rel).resolve()
    if (
        not target.is_relative_to(root)
        or target.suffix.lower() not in IMAGE_EXTENSIONS
        or not target.is_file()
    ):
        raise HTTPException(404)
    return target


@router.get("/runs")
def runs() -> dict:
    return scan_runs(RUNS_ROOT)


@router.get("/media/{rel:path}")
def media(rel: str):
    return FileResponse(resolve_media(RUNS_ROOT, rel))
