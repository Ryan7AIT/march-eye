"""Match a folder of product crops against the FAISS gallery.

Loads gallery/faiss.index + metadata.json, embeds every image in --input
(batched), runs cosine search, and writes recognized vs unknown JSON.

Packaging type comes from gallery folders
(`data/single_products/{bottle|can|carton}/{sku_id}/`), not from the detector.
Search is full-gallery by default. Optional `--packaging-aware` still filters
by a `_(bottle|can|carton)_{conf}` filename suffix when you have one.

Decision rule (inter-product margin):
  1. Retrieve top-k gallery *images*.
  2. Score each (sku_id, packaging_type) by its best cosine against per-SKU
     prototypes (mean, or 2-3 k-means centers for SKUs with many images).
  3. Recognize only if best_score >= --threshold AND
     (best - second_best) >= --margin.
     Margin is skipped when only one distinct product appears in the candidates.

Example:
    python recognize.py
    python recognize.py --input tmp/crops --gallery gallery --threshold 0.85 --margin 0.02
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:  # lightweight VPS env without tqdm

    def tqdm(iterable, **_kwargs):
        return iterable

from embed_gallery import (
    DINOV3_MODEL,
    IMAGE_EXTENSIONS,
    PACKAGING_CLASSES,
    DinoV3Embedder,
    resolve_model_id,
)

PACKAGING_RE = re.compile(
    r"_(?P<packaging>bottle|can|carton)_(?P<conf>\d+(?:\.\d+)?)$",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Similarity-search crops against the FAISS gallery.")
    parser.add_argument("--input", type=Path, default=Path("tmp/crops"), help="Folder of crop images")
    parser.add_argument("--gallery", type=Path, default=Path("gallery"), help="Dir with faiss.index + metadata.json")
    parser.add_argument("--out", type=Path, default=Path("tmp/recognize_results.json"), help="Output JSON path")
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD, help="Min top-1 cosine similarity"
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=DEFAULT_MARGIN,
        help="Min inter-product gap (best vs second sku+packaging); ignored with one product",
    )
    parser.add_argument(
        "--packaging-aware",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "If the crop filename encodes packaging (e.g. _bottle_0.93), restrict "
            "search to that gallery folder. Off by default: packaging comes from "
            "the matched gallery entry."
        ),
    )
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument(
        "--model",
        default=DINOV3_MODEL,
        help=(
            "Hugging Face DINO id, or alias dinov3; "
            "must match the model that built the gallery"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--k-search",
        type=int,
        default=DEFAULT_K_SEARCH,
        help="FAISS neighbors retrieved before collapsing to unique products",
    )
    return parser.parse_args()


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Input folder not found: {folder}")
    paths = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images found in {folder}")
    return paths


def packaging_from_path(path: Path) -> str | None:
    match = PACKAGING_RE.search(path.stem)
    if not match:
        return None
    return match.group("packaging").lower()


def read_gallery_metadata(gallery_dir: Path) -> dict:
    meta_path = gallery_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing gallery metadata: {meta_path}. Run: python embed_gallery.py"
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def gallery_matches(
    meta: dict,
    model_id: str,
    canvas_width: int,
    canvas_height: int,
) -> bool:
    """True when the saved index was built with this model and canvas."""
    canvas = meta.get("image_canvas") or {}
    try:
        width = int(canvas.get("width"))
        height = int(canvas.get("height"))
    except (TypeError, ValueError):
        return False
    return meta.get("model") == model_id and width == canvas_width and height == canvas_height


def require_gallery_match(
    meta: dict,
    model_id: str,
    canvas_width: int,
    canvas_height: int,
) -> None:
    """Refuse to search an index built with a different embedder or canvas."""
    if gallery_matches(meta, model_id, canvas_width, canvas_height):
        return
    canvas = meta.get("image_canvas") or {}
    raise RuntimeError(
        "Gallery index does not match this embedder "
        f"(index model={meta.get('model')!r} "
        f"canvas={canvas.get('width')}x{canvas.get('height')}, "
        f"embedder model={model_id!r} canvas={canvas_width}x{canvas_height}). "
        "Rebuild with: python embed_gallery.py --source data/single_products --out gallery"
    )


def load_gallery(gallery_dir: Path):
    index_path = gallery_dir / "faiss.index"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Missing gallery files under {gallery_dir} (need faiss.index and metadata.json). "
            "Run: python embed_gallery.py"
        )
    index = faiss.read_index(str(index_path))
    meta = read_gallery_metadata(gallery_dir)
    entries = meta["entries"]
    if index.ntotal != len(entries):
        raise ValueError(
            f"Gallery size mismatch: faiss has {index.ntotal} vectors, metadata has {len(entries)} entries"
        )
    return index, entries


def gallery_vectors(index: faiss.Index) -> np.ndarray:
    """Return all vectors stored in an IndexFlat* as (n, d) float32."""
    return np.vstack([index.reconstruct(i) for i in range(index.ntotal)]).astype(np.float32)


def build_packaging_indices(
    vectors: np.ndarray, entries: list[dict]
) -> dict[str, tuple[faiss.Index, list[int]]]:
    """Map packaging -> (sub-index, list of global entry ids)."""
    by_pack: dict[str, list[int]] = {c: [] for c in PACKAGING_CLASSES}
    for i, entry in enumerate(entries):
        pack = entry["packaging_type"]
        if pack in by_pack:
            by_pack[pack].append(i)

    out: dict[str, tuple[faiss.Index, list[int]]] = {}
    dim = vectors.shape[1]
    for pack, ids in by_pack.items():
        if not ids:
            continue
        sub = faiss.IndexFlatIP(dim)
        sub.add(vectors[ids])
        out[pack] = (sub, ids)
    return out


def embed_paths(
    paths: list[Path],
    model,
    preprocess,
    device: str,
    batch_size: int,
) -> np.ndarray:
    import torch

    vectors: list[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(paths), batch_size), desc="Embedding crops"):
            batch = paths[start : start + batch_size]
            tensors = [preprocess(Image.open(p).convert("RGB")) for p in batch]
            pixel_values = torch.stack(tensors).to(device)
            feats = model.encode_image(pixel_values).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            vectors.append(feats.cpu().numpy().astype(np.float32))
    return np.vstack(vectors)


DEFAULT_K_SEARCH = 32
# Starting point from IMPROVEMENTS.md; re-sweep after cleaning data/eval.
DEFAULT_THRESHOLD = 0.85
DEFAULT_MARGIN = 0.010

# Prototype layout per SKU: <2 images -> that image, 2..5 -> mean,
# 6..9 -> 2 k-means centers, >=10 -> 3 centers.
KMEANS_MIN_IMAGES = 6
KMEANS_THREE_MIN_IMAGES = 10


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a vector or each row of a matrix (same clamp as the embedder)."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, 1e-12)


def _sku_prototype_matrix(vectors: np.ndarray) -> np.ndarray:
    """Return (k, d) normalized prototypes for one SKU's gallery vectors."""
    n = len(vectors)
    mean = l2_normalize(vectors.mean(axis=0, keepdims=True))
    if n < KMEANS_MIN_IMAGES:
        return mean
    k = 3 if n >= KMEANS_THREE_MIN_IMAGES else 2
    try:
        from scipy.cluster.vq import kmeans2

        centers, labels = kmeans2(
            vectors.astype(np.float64), k, minit="++", seed=0, missing="raise"
        )
    except Exception:  # empty cluster or numerical failure -> plain mean
        return mean
    if len(np.unique(labels)) < k or not np.isfinite(centers).all():
        return mean
    return l2_normalize(centers.astype(np.float32))


def build_sku_prototypes(
    vectors: np.ndarray,
    entries: list[dict],
    exclude: set[int] | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """Map (sku_id, packaging_type) -> (k, d) prototype matrix.

    ``exclude`` drops gallery rows (leave-one-out self-tests).
    """
    groups: dict[tuple[str, str], list[int]] = {}
    for i, entry in enumerate(entries):
        if exclude and i in exclude:
            continue
        groups.setdefault((entry["sku_id"], entry["packaging_type"]), []).append(i)
    vectors = np.asarray(vectors, dtype=np.float32)
    return {key: _sku_prototype_matrix(vectors[ids]) for key, ids in groups.items()}


def build_prototype_matrix(
    prototypes: dict[tuple[str, str], np.ndarray],
) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Stack all per-SKU prototypes into one (M, D) float32 matrix for exact vectorized search."""
    if not prototypes:
        return np.zeros((0, 0), dtype=np.float32), []
    rows: list[np.ndarray] = []
    keys: list[tuple[str, str]] = []
    for key in sorted(prototypes.keys()):
        mat = np.asarray(prototypes[key], dtype=np.float32)
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)
        if len(mat) == 0:
            continue
        rows.append(mat)
        keys.extend([key] * len(mat))
    if not rows:
        return np.zeros((0, 0), dtype=np.float32), []
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float32), keys


def rank_skus_from_prototypes(
    query_vectors: np.ndarray,
    proto_matrix: np.ndarray,
    proto_keys: list[tuple[str, str]],
    *,
    sku_match_paths: dict[tuple[str, str], str] | None = None,
    top_n: int = 10,
) -> list[list[dict]]:
    """Score every query against ALL SKU prototypes in one vectorized matrix multiply.

    Eliminates gallery-size imbalance where a single SKU with 32+ photos could fill
    all top-k FAISS image hits and bypass the inter-product margin guard.
    """
    q = np.asarray(query_vectors, dtype=np.float32)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    if len(q) == 0 or len(proto_keys) == 0 or proto_matrix.size == 0:
        return [[] for _ in range(len(q))]

    # Exact cosine similarity against every prototype: (N_queries, M_protos)
    scores = q @ proto_matrix.T

    # Group prototype columns by unique (sku_id, packaging_type)
    unique_keys: list[tuple[str, str]] = []
    key_to_cols: dict[tuple[str, str], list[int]] = {}
    for col, key in enumerate(proto_keys):
        if key not in key_to_cols:
            key_to_cols[key] = []
            unique_keys.append(key)
        key_to_cols[key].append(col)

    n_skus = len(unique_keys)
    sku_scores = np.empty((len(q), n_skus), dtype=np.float32)
    for idx, key in enumerate(unique_keys):
        cols = key_to_cols[key]
        if len(cols) == 1:
            sku_scores[:, idx] = scores[:, cols[0]]
        else:
            sku_scores[:, idx] = scores[:, cols].max(axis=1)

    k = min(max(1, int(top_n)), n_skus)
    out: list[list[dict]] = []
    match_paths = sku_match_paths or {}
    for row_scores in sku_scores:
        order = np.argsort(-row_scores)[:k]
        ranks = []
        for idx in order:
            sku_id, packaging = unique_keys[int(idx)]
            ranks.append(
                {
                    "sku_id": sku_id,
                    "packaging_type": packaging,
                    "match_path": match_paths.get((sku_id, packaging), ""),
                    "similarity": float(row_scores[int(idx)]),
                }
            )
        out.append(ranks)
    return out


def deduplicate_nested_boxes(
    detections: list[dict],
    vectors: np.ndarray | None = None,
    *,
    ioa_threshold: float = 0.85,
    max_area_ratio: float = 0.85,
) -> tuple[list[dict], np.ndarray | None, int]:
    """Drop smaller inner boxes nested inside a larger product box (e.g., label inside bottle).

    Standard NMS uses IoU = inter/union, which misses nested boxes because union is large.
    Using IoA = inter / min(area_a, area_b) catches label/cap double-detections cleanly.
    """
    n = len(detections)
    if n < 2:
        return detections, vectors, 0

    boxes = [det["box"] for det in detections]
    areas = [max(1, (b[2] - b[0]) * (b[3] - b[1])) for b in boxes]
    drop: set[int] = set()

    for i in range(n):
        if i in drop:
            continue
        ax1, ay1, ax2, ay2 = boxes[i]
        area_a = areas[i]
        for j in range(i + 1, n):
            if j in drop:
                continue
            bx1, by1, bx2, by2 = boxes[j]
            ix1 = max(ax1, bx1)
            iy1 = max(ay1, by1)
            ix2 = min(ax2, bx2)
            iy2 = min(ay2, by2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = (ix2 - ix1) * (iy2 - iy1)
            area_b = areas[j]
            smaller = min(area_a, area_b)
            larger = max(area_a, area_b)
            if inter / float(smaller) < ioa_threshold:
                continue
            # Only drop when one box is meaningfully nested inside a larger box.
            if smaller / float(larger) <= max_area_ratio:
                if area_a < area_b:
                    drop.add(i)
                    break
                drop.add(j)

    if not drop:
        return detections, vectors, 0

    keep = [i for i in range(n) if i not in drop]
    kept_dets = [detections[i] for i in keep]
    kept_vecs = vectors[keep] if vectors is not None else None
    return kept_dets, kept_vecs, len(drop)


def _group_shelf_rows(detections: list[dict], vertical_overlap: float = 0.45) -> list[list[int]]:
    """Cluster detection indices into horizontal shelf rows, sorted left-to-right."""
    if not detections:
        return []
    # Sort top-to-bottom by vertical center
    order = sorted(
        range(len(detections)),
        key=lambda idx: (detections[idx]["box"][1] + detections[idx]["box"][3]) * 0.5,
    )
    rows: list[list[int]] = []
    row_spans: list[tuple[float, float]] = []

    for idx in order:
        y1, y2 = float(detections[idx]["box"][1]), float(detections[idx]["box"][3])
        h = max(1.0, y2 - y1)
        placed = False
        for r_idx, (ry1, ry2) in enumerate(row_spans):
            inter = max(0.0, min(y2, ry2) - max(y1, ry1))
            denom = min(h, max(1.0, ry2 - ry1))
            if inter / denom >= vertical_overlap:
                rows[r_idx].append(idx)
                # Update running average span softly
                n_r = len(rows[r_idx])
                row_spans[r_idx] = (
                    (ry1 * (n_r - 1) + y1) / n_r,
                    (ry2 * (n_r - 1) + y2) / n_r,
                )
                placed = True
                break
        if not placed:
            rows.append([idx])
            row_spans.append((y1, y2))

    for row in rows:
        row.sort(key=lambda idx: (detections[idx]["box"][0] + detections[idx]["box"][2]) * 0.5)
    return rows


def resolve_size_sibling_ties(
    detections: list[dict],
    sku_attrs: dict[tuple[str, str], Any],
    *,
    tie_margin_window: float = 0.035,
    min_threshold: float = DEFAULT_THRESHOLD,
) -> int:
    """Resolve close size-sibling ties (e.g. 1.25L vs 2L same flavor) using shelf-row geometry.

    Triggers ONLY when top-1 and runner_up share the same (packaging, brand, line, flavor)
    with different `volume_ml` and narrow margin (< tie_margin_window).
    Returns the number of detections resolved/adjusted.
    """
    if len(detections) < 2 or not sku_attrs:
        return 0

    rows = _group_shelf_rows(detections)
    resolved_count = 0

    def _box_h(det: dict) -> float:
        b = det["box"]
        return float(max(1, b[3] - b[1]))

    def _candidate_pair(det: dict):
        sim = det.get("similarity")
        margin = det.get("margin")
        runner_up = det.get("runner_up")
        top_sku = det.get("sku_id")
        top_pack = det.get("packaging") or det.get("_top_packaging")
        if (
            sim is None
            or sim < min_threshold
            or margin is None
            or margin >= tie_margin_window
            or not runner_up
            or not top_sku
            or not top_pack
        ):
            return None
        ru_sku = runner_up.get("sku_id")
        ru_pack = runner_up.get("packaging_type")
        if not ru_sku or not ru_pack:
            return None
        a1 = sku_attrs.get((top_sku, top_pack))
        a2 = sku_attrs.get((ru_sku, ru_pack))
        if a1 is None or a2 is None:
            return None
        if a1.size_sibling_key != a2.size_sibling_key:
            return None
        if a1.volume_ml is None or a2.volume_ml is None or a1.volume_ml == a2.volume_ml:
            return None
        return (
            (top_sku, top_pack, int(a1.volume_ml), float(sim), det.get("match_path") or det.get("_top_match_path")),
            (ru_sku, ru_pack, int(a2.volume_ml), float(runner_up["similarity"]), runner_up.get("match_path")),
        )

    for row in rows:
        if len(row) < 2:
            continue
        # Snapshot confident detections in this row before mutating any ties.
        confident_by_idx: dict[int, tuple[str, str, int, float]] = {}
        for idx in row:
            d = detections[idx]
            if d.get("status") != "recognized":
                continue
            if _candidate_pair(d) is not None:
                continue  # Don't treat another ambiguous tie as a reference anchor.
            attr = sku_attrs.get((d.get("sku_id"), d.get("packaging")))
            if attr is not None and attr.volume_ml is not None:
                confident_by_idx[idx] = (
                    d["sku_id"],
                    d["packaging"],
                    int(attr.volume_ml),
                    _box_h(d),
                )

        for pos, idx in enumerate(row):
            det = detections[idx]
            pair = _candidate_pair(det)
            if pair is None:
                continue
            cand1, cand2 = pair
            sibling_keys = {(cand1[0], cand1[1]): cand1, (cand2[0], cand2[1]): cand2}
            h_curr = _box_h(det)
            chosen = None
            reason_tag = None

            # 1) Immediate horizontal neighbor continuity + similar pixel height (±10%).
            neighbor_votes: list[tuple[str, str]] = []
            for n_pos in (pos - 1, pos + 1):
                if 0 <= n_pos < len(row):
                    n_info = confident_by_idx.get(row[n_pos])
                    if n_info is not None and (n_info[0], n_info[1]) in sibling_keys:
                        h_n = n_info[3]
                        if abs(h_curr - h_n) / max(h_curr, h_n) <= 0.10:
                            neighbor_votes.append((n_info[0], n_info[1]))
            if neighbor_votes and len(set(neighbor_votes)) == 1:
                chosen = sibling_keys[neighbor_votes[0]]
                reason_tag = "row_neighbor"

            # 2) Relative row pixel height against confident sibling anchors in the same row.
            if chosen is None:
                heights_by_key: dict[tuple[str, str], list[float]] = {}
                for n_info in confident_by_idx.values():
                    k = (n_info[0], n_info[1])
                    if k in sibling_keys:
                        heights_by_key.setdefault(k, []).append(n_info[3])
                k1, k2 = (cand1[0], cand1[1]), (cand2[0], cand2[1])
                if k1 in heights_by_key and k2 in heights_by_key:
                    m1 = float(np.median(heights_by_key[k1]))
                    m2 = float(np.median(heights_by_key[k2]))
                    if abs(m1 - m2) / max(m1, m2) >= 0.08:
                        chosen = cand1 if abs(h_curr - m1) <= abs(h_curr - m2) else cand2
                        reason_tag = "row_height"
                elif len(heights_by_key) == 1:
                    only_k = next(iter(heights_by_key))
                    other_k = k2 if only_k == k1 else k1
                    ref_h = float(np.median(heights_by_key[only_k]))
                    ref_vol = sibling_keys[only_k][2]
                    other_vol = sibling_keys[other_k][2]
                    ratio = h_curr / ref_h
                    if other_vol > ref_vol and ratio >= 1.12:
                        chosen = sibling_keys[other_k]
                        reason_tag = "row_height"
                    elif other_vol < ref_vol and ratio <= 0.88:
                        chosen = sibling_keys[other_k]
                        reason_tag = "row_height"

            if chosen is not None:
                other = cand2 if chosen is cand1 else cand1
                det["sku_id"] = chosen[0]
                det["packaging"] = chosen[1]
                det["similarity"] = round(chosen[3], 4)
                det["match_path"] = chosen[4]
                det["status"] = "recognized"
                det["reason"] = None
                det["tie_breaker"] = reason_tag
                det["runner_up"] = {
                    "sku_id": other[0],
                    "packaging_type": other[1],
                    "match_path": other[4],
                    "similarity": round(other[3], 4),
                }
                resolved_count += 1

    return resolved_count


def rank_skus_from_hits(
    hits: list[tuple[int, float]],
    entries: list[dict],
    query: np.ndarray | None = None,
    prototypes: dict[tuple[str, str], np.ndarray] | None = None,
) -> list[dict]:
    """Collapse image-level FAISS hits into one row per (sku_id, packaging).

    ``hits`` is a list of ``(global_entry_id, similarity)`` sorted by score desc.
    Candidates come from the hits. With ``query`` and ``prototypes`` the score of
    each product is the best cosine against its prototypes (mean / k-means
    centers); otherwise it is the best single-image score. ``match_path`` is
    always the best-matching gallery image. Rows are sorted by similarity
    descending. The same sku_id in two packaging folders stays two products.
    """
    best: dict[tuple[str, str], dict] = {}
    for entry_id, score in hits:
        entry = entries[entry_id]
        sku = entry["sku_id"]
        packaging = entry["packaging_type"]
        key = (sku, packaging)
        prev = best.get(key)
        if prev is None or score > prev["similarity"]:
            best[key] = {
                "sku_id": sku,
                "packaging_type": packaging,
                "match_path": entry["image_path"],
                "entry_id": entry_id,
                "similarity": float(score),
            }
    if query is not None and prototypes:
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        for key, row in best.items():
            protos = prototypes.get(key)
            if protos is not None and len(protos):
                row["similarity"] = float((protos @ q).max())
    return sorted(best.values(), key=lambda r: r["similarity"], reverse=True)


def search_index_hits(
    query: np.ndarray,
    index: faiss.Index,
    global_ids: list[int] | None,
    k_search: int,
) -> list[tuple[int, float]]:
    """Run FAISS search and return ``(global_entry_id, score)`` hits."""
    k = min(max(k_search, 1), index.ntotal)
    if k <= 0:
        return []
    q = query.reshape(1, -1).astype(np.float32)
    scores, ids = index.search(q, k)
    hits: list[tuple[int, float]] = []
    for score, lid in zip(scores[0], ids[0]):
        if lid < 0:
            continue
        entry_id = global_ids[int(lid)] if global_ids is not None else int(lid)
        hits.append((entry_id, float(score)))
    return hits


def decide_match(
    sku_ranks: list[dict],
    threshold: float,
    margin: float,
) -> dict:
    """Apply threshold + inter-product margin; return status fields for one query."""
    if not sku_ranks:
        return {
            "status": "unknown",
            "reason": "no_match",
            "sku_id": None,
            "packaging_type": None,
            "similarity": None,
            "margin": None,
            "runner_up": None,
            "sku_ranks": [],
        }

    best = sku_ranks[0]
    second = sku_ranks[1] if len(sku_ranks) > 1 else None
    sim1 = best["similarity"]
    gap = (sim1 - second["similarity"]) if second is not None else None

    runner_up = None
    if second is not None:
        runner_up = {
            "sku_id": second["sku_id"],
            "packaging_type": second.get("packaging_type"),
            "match_path": second["match_path"],
            "similarity": round(second["similarity"], 4),
        }

    result = {
        "sku_id": best["sku_id"],
        "packaging_type": best["packaging_type"],
        "match_path": best["match_path"],
        "similarity": round(sim1, 4),
        "margin": None if gap is None else round(gap, 4),
        "runner_up": runner_up,
        "sku_ranks": [
            {
                "sku_id": r["sku_id"],
                "packaging_type": r.get("packaging_type"),
                "similarity": round(r["similarity"], 4),
                "match_path": r["match_path"],
            }
            for r in sku_ranks
        ],
    }

    # Compare with the same rounded gap we expose in JSON so CLI KPIs and
    # status never disagree on razor-thin margins (e.g. 0.04996 -> 0.0500).
    gap_cmp = None if gap is None else round(gap, 4)

    if sim1 < threshold:
        result.update(status="unknown", reason="below_threshold")
    elif gap_cmp is not None and gap_cmp < margin:
        result.update(status="unknown", reason="low_margin")
    else:
        result.update(status="recognized", reason=None)
    return result


def search_top_skus(
    query_paths: list[Path],
    vectors: np.ndarray,
    full_index: faiss.Index,
    pack_indices: dict[str, tuple[faiss.Index, list[int]]],
    entries: list[dict],
    packaging_aware: bool,
    k_search: int = DEFAULT_K_SEARCH,
    prototypes: dict[tuple[str, str], np.ndarray] | None = None,
) -> list[dict]:
    """Return per-query inter-product ranked matches."""
    results: list[dict] = []
    for i, path in enumerate(query_paths):
        q = vectors[i]
        packaging = packaging_from_path(path)

        if packaging_aware and packaging is not None:
            if packaging not in pack_indices:
                results.append(
                    {
                        "packaging": packaging,
                        "sku_ranks": [],
                        "reason": "no_gallery_for_packaging",
                    }
                )
                continue
            index, global_ids = pack_indices[packaging]
            hits = search_index_hits(q, index, global_ids, k_search)
            sku_ranks = rank_skus_from_hits(hits, entries, q, prototypes)
            results.append(
                {"packaging": packaging, "sku_ranks": sku_ranks, "reason": None}
            )
            continue

        hits = search_index_hits(q, full_index, None, k_search)
        sku_ranks = rank_skus_from_hits(hits, entries, q, prototypes)
        note = "packaging_unknown" if (packaging_aware and packaging is None) else None
        results.append(
            {"packaging": packaging, "sku_ranks": sku_ranks, "reason": note}
        )
    return results


def build_results(
    query_paths: list[Path],
    search_rows: list[dict],
    threshold: float,
    margin: float,
) -> dict:
    recognized: list[dict] = []
    unknown: list[dict] = []

    for path, row in zip(query_paths, search_rows):
        packaging_hint = row["packaging"]
        if row["reason"] == "no_gallery_for_packaging":
            unknown.append(
                {
                    "query_path": path.as_posix(),
                    "query_packaging": packaging_hint,
                    "similarity": None,
                    "margin": None,
                    "reason": "no_gallery_for_packaging",
                }
            )
            continue

        decision = decide_match(row["sku_ranks"], threshold, margin)
        payload = {
            "query_path": path.as_posix(),
            "query_packaging": packaging_hint,
            "sku_id": decision["sku_id"],
            "packaging_type": decision.get("packaging_type"),
            "match_path": decision.get("match_path"),
            "similarity": decision["similarity"],
            "margin": decision["margin"],
        }
        if decision["runner_up"] is not None:
            payload["runner_up"] = decision["runner_up"]

        if decision["status"] != "recognized":
            payload["reason"] = decision["reason"]
            unknown.append(payload)
            continue

        if row["reason"] == "packaging_unknown":
            payload["note"] = "packaging_unknown"
        recognized.append(payload)

    return {
        "recognized": recognized,
        "unknown": unknown,
        "summary": {
            "total": len(query_paths),
            "recognized": len(recognized),
            "unknown": len(unknown),
        },
    }


def main() -> None:
    import torch

    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA requested but unavailable; falling back to cpu")
        device = "cpu"

    query_paths = list_images(args.input)
    index, entries = load_gallery(args.gallery)
    vectors_gallery = gallery_vectors(index)
    pack_indices = build_packaging_indices(vectors_gallery, entries)
    prototypes = build_sku_prototypes(vectors_gallery, entries)

    logging.info("Queries: %d images from %s", len(query_paths), args.input)
    logging.info("Gallery: %d vectors from %s", index.ntotal, args.gallery)
    logging.info(
        "Packaging-aware=%s threshold=%.3f inter-product margin=%.3f k_search=%d",
        args.packaging_aware,
        args.threshold,
        args.margin,
        args.k_search,
    )
    for pack in PACKAGING_CLASSES:
        n = pack_indices[pack][0].ntotal if pack in pack_indices else 0
        logging.info("  gallery[%s]=%d", pack, n)

    model_id = resolve_model_id(args.model)
    logging.info("Loading %s on %s", model_id, device)
    embedder = DinoV3Embedder(model_id, device)
    require_gallery_match(
        read_gallery_metadata(args.gallery),
        embedder.model_id,
        embedder.canvas_width,
        embedder.canvas_height,
    )
    query_vectors = embedder.embed_paths(query_paths, args.batch_size)
    search_rows = search_top_skus(
        query_paths,
        query_vectors,
        index,
        pack_indices,
        entries,
        args.packaging_aware,
        k_search=args.k_search,
        prototypes=prototypes,
    )

    payload = {
        "source_dir": args.input.as_posix(),
        "gallery_dir": args.gallery.as_posix(),
        "threshold": args.threshold,
        "margin": args.margin,
        "margin_mode": "inter_sku",
        "k_search": args.k_search,
        "packaging_aware": args.packaging_aware,
        **build_results(query_paths, search_rows, args.threshold, args.margin),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logging.info(
        "Done: %d recognized, %d unknown -> %s",
        payload["summary"]["recognized"],
        payload["summary"]["unknown"],
        args.out,
    )


if __name__ == "__main__":
    main()