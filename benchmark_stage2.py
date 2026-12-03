"""Multi-model Stage-2 benchmark: evaluate and compare embedders side by side.

Uses the exact production matching logic from ``recognize.py``
(``build_sku_prototypes`` -> ``search_index_hits`` -> ``rank_skus_from_hits``
-> ``decide_match``), removes gallery images byte-identical to an eval query
so self-copies cannot inflate accuracy, and breaks down errors and cosine
distributions by catalog attributes from ``sku_attributes.py``.

Examples:
    python benchmark_stage2.py
    python benchmark_stage2.py --models base=facebook/dinov3-vitb16-pretrain-lvd1689m today=runs/dinov3_ft
    python benchmark_stage2.py --models today=runs/dinov3_ft sampler=runs/dinov3_sampler arcface=runs/dinov3_sampler_arcface
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import torch

from embed_gallery import (
    DINOV3_MODEL,
    IMAGE_EXTENSIONS,
    PACKAGING_CLASSES,
    DinoV3Embedder,
    collect_gallery_images,
)
from recognize import (
    DEFAULT_K_SEARCH,
    DEFAULT_MARGIN,
    DEFAULT_THRESHOLD,
    build_sku_prototypes,
    decide_match,
    rank_skus_from_hits,
    search_index_hits,
)
from sku_attributes import (
    DEFAULT_CATALOG_CSV,
    SkuAttributes,
    classify_pair_relationship,
    load_catalog_csv,
    resolve_sku_attributes,
)

HARD_UNKNOWN_PROBES = (
    ("234567.png", "Ramy Citron 1.25L"),
    ("789542.png", "Ramy Light Orange 1.25L"),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Side-by-side Stage-2 benchmark for DINOv3 checkpoints.")
    p.add_argument(
        "--models",
        nargs="+",
        default=[f"base={DINOV3_MODEL}", "today=runs/dinov3_ft"],
        help="name=model_path_or_hf_id entries (or plain paths)",
    )
    p.add_argument("--source", type=Path, default=Path("data/single_products"))
    p.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_CSV)
    p.add_argument("--cache-dir", type=Path, default=Path("tmp/bench_cache"))
    p.add_argument("--out", type=Path, default=Path("tmp/benchmark_stage2.json"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--k-search", type=int, default=DEFAULT_K_SEARCH)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    p.add_argument("--no-cache", action="store_true", help="Recompute all embeddings")
    return p.parse_args()


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_model_specs(specs: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for raw in specs:
        if "=" in raw:
            label, model = raw.split("=", 1)
            out.append((label.strip(), model.strip()))
        else:
            model = raw.strip()
            label = Path(model).name if Path(model).exists() else model.split("/")[-1]
            out.append((label, model))
    return out


def find_dir(eval_dir: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        cand = eval_dir / name
        if cand.is_dir():
            return cand
    return eval_dir / names[0]


def collect_known_eval(known_root: Path) -> list[tuple[Path, tuple[str, str]]]:
    items: list[tuple[Path, tuple[str, str]]] = []
    if not known_root.is_dir():
        return items
    for packaging in PACKAGING_CLASSES:
        class_dir = known_root / packaging
        if not class_dir.is_dir():
            continue
        for sku_dir in sorted(d for d in class_dir.iterdir() if d.is_dir()):
            for p in sorted(sku_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    items.append((p, (sku_dir.name, packaging)))
    return items


def collect_unknown_eval(unknown_root: Path) -> list[Path]:
    if not unknown_root.is_dir():
        return []
    return sorted(
        p for p in unknown_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def model_cache_fingerprint(model_id: str, paths: list[Path]) -> str:
    """Cache key: model identity + weight file stats + every image path/size/mtime."""
    h = hashlib.md5()
    h.update(model_id.encode("utf-8"))
    p = Path(model_id)
    if p.is_dir():
        for weight_name in ("model.safetensors", "pytorch_model.bin", "config.json"):
            wp = p / weight_name
            if wp.is_file():
                st = wp.stat()
                h.update(f"{weight_name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    for img_path in paths:
        st = img_path.stat()
        h.update(f"{img_path.as_posix()}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return h.hexdigest()[:16]


def embed_with_cache(
    model_id: str,
    paths: list[Path],
    device: str,
    batch_size: int,
    cache_dir: Path,
    use_cache: bool,
    embedder: DinoV3Embedder | None,
) -> tuple[np.ndarray, DinoV3Embedder | None]:
    fp = model_cache_fingerprint(model_id, paths)
    safe_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model_id.strip("/\\"))
    cache_file = cache_dir / f"{safe_tag}_{len(paths)}_{fp}.npy"
    if use_cache and cache_file.is_file():
        arr = np.load(cache_file)
        if arr.shape[0] == len(paths):
            return arr.astype(np.float32), embedder

    if embedder is None:
        logging.info("Loading embedder %s on %s", model_id, device)
        embedder = DinoV3Embedder(model_id, device)
    vecs = embedder.embed_paths(paths, batch_size)
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, vecs)
    return vecs, embedder


def percentiles(values: list[float] | np.ndarray) -> dict[str, float] | None:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    ps = np.percentile(arr, [0, 10, 50, 90, 100])
    return {k: round(float(v), 4) for k, v in zip(("min", "p10", "p50", "p90", "max"), ps)}


def gallery_cone_metrics(
    gallery_vecs: np.ndarray,
    entries: list[dict],
    attr_map: dict[tuple[str, str], SkuAttributes],
) -> dict:
    """Same-SKU vs different-SKU nearest-neighbour cosines and sibling prototype cosines."""
    keys = [(e["sku_id"], e["packaging_type"]) for e in entries]
    key_arr = np.array([f"{p}/{s}" for s, p in keys])
    sims = gallery_vecs @ gallery_vecs.T
    np.fill_diagonal(sims, -2.0)

    intra_nn: list[float] = []
    inter_nn: list[float] = []
    for i in range(len(entries)):
        same = key_arr == key_arr[i]
        same[i] = False
        diff = key_arr != key_arr[i]
        if same.any():
            intra_nn.append(float(sims[i, same].max()))
        if diff.any():
            inter_nn.append(float(sims[i, diff].max()))

    unique_keys = sorted(set(keys))
    protos: dict[tuple[str, str], np.ndarray] = {}
    for k in unique_keys:
        idxs = [i for i, ek in enumerate(keys) if ek == k]
        vec = gallery_vecs[idxs].mean(axis=0)
        protos[k] = (vec / max(float(np.linalg.norm(vec)), 1e-12)).astype(np.float32)

    size_cos: list[float] = []
    flavor_cos: list[float] = []
    other_cos: list[float] = []
    for i, ka in enumerate(unique_keys):
        for kb in unique_keys[i + 1 :]:
            cos_val = float(protos[ka] @ protos[kb])
            rel = classify_pair_relationship(attr_map[ka], attr_map[kb])
            if rel == "size_sibling":
                size_cos.append(cos_val)
            elif rel == "flavor_sibling":
                flavor_cos.append(cos_val)
            elif rel != "duplicate_sku_folder":
                other_cos.append(cos_val)

    intra_stats, size_stats, flavor_stats = percentiles(intra_nn), percentiles(size_cos), percentiles(flavor_cos)

    def gap(a: dict | None, b: dict | None) -> float | None:
        return round(a["p10"] - b["p90"], 4) if a and b else None

    return {
        "intra_nn": intra_stats,
        "inter_nn": percentiles(inter_nn),
        "proto_size_sibling_cosine": size_stats,
        "proto_flavor_sibling_cosine": flavor_stats,
        "proto_other_cosine": percentiles(other_cos),
        "gap_intra_p10_vs_flavor_sib_p90": gap(intra_stats, flavor_stats),
        "gap_intra_p10_vs_size_sib_p90": gap(intra_stats, size_stats),
    }


def evaluate_model(
    label: str,
    model_id: str,
    gallery_records: list[dict],
    known_items: list[tuple[Path, tuple[str, str]]],
    unknown_paths: list[Path],
    attr_map: dict[tuple[str, str], SkuAttributes],
    args: argparse.Namespace,
    device: str,
) -> dict:
    gallery_paths = [Path(r["image_path"]) for r in gallery_records]
    hash_to_gallery_ids: dict[str, list[int]] = defaultdict(list)
    for idx, path in enumerate(gallery_paths):
        hash_to_gallery_ids[file_md5(path)].append(idx)

    entries = [
        {"id": i, "sku_id": r["sku_id"], "packaging_type": r["packaging_type"], "image_path": r["image_path"]}
        for i, r in enumerate(gallery_records)
    ]
    gallery_products = {(e["sku_id"], e["packaging_type"]) for e in entries}

    eval_paths = [p for p, _ in known_items] + unknown_paths
    eval_truths: list[tuple[str, str] | None] = [t for _, t in known_items] + [None] * len(unknown_paths)
    eval_hashes = [file_md5(p) for p in eval_paths]

    use_cache = not args.no_cache
    gallery_vecs, embedder = embed_with_cache(
        model_id, gallery_paths, device, args.batch_size, args.cache_dir, use_cache, None
    )
    query_vecs, embedder = embed_with_cache(
        model_id, eval_paths, device, args.batch_size, args.cache_dir, use_cache, embedder
    )
    del embedder

    index = faiss.IndexFlatIP(gallery_vecs.shape[1])
    index.add(gallery_vecs)
    base_prototypes = build_sku_prototypes(gallery_vecs, entries)

    n_known = n_missing = n_self_removed = 0
    top1_hits = top5_hits = 0
    known_ok_sims: list[float] = []
    known_bad_sims: list[float] = []
    unknown_sims: list[float] = []
    margin_ok: list[float] = []
    margin_bad: list[float] = []
    recognized_ok = misidentified = rejected = unknown_accepted = 0
    error_counts: dict[str, int] = defaultdict(int)
    confusions: dict[str, int] = defaultdict(int)
    probes: dict[str, dict] = {}

    for q_path, truth, q_vec, q_hash in zip(eval_paths, eval_truths, query_vecs, eval_hashes):
        if truth is not None and truth not in gallery_products:
            n_missing += 1
            continue

        excluded = set(hash_to_gallery_ids.get(q_hash, []))
        n_self_removed += len(excluded)
        k_retrieve = min(index.ntotal, args.k_search + len(excluded) + 8)
        raw_hits = search_index_hits(q_vec, index, None, k_retrieve)
        hits = [(eid, s) for eid, s in raw_hits if eid not in excluded][: args.k_search]
        prototypes = (
            build_sku_prototypes(gallery_vecs, entries, exclude=excluded) if excluded else base_prototypes
        )

        sku_ranks = rank_skus_from_hits(hits, entries, q_vec, prototypes)
        decision = decide_match(sku_ranks, args.threshold, args.margin)

        best_sim = float(decision["similarity"]) if decision["similarity"] is not None else 0.0
        best_margin = float(decision["margin"]) if decision["margin"] is not None else 0.0
        pred_key = (
            (decision["sku_id"], decision["packaging_type"]) if decision["sku_id"] is not None else None
        )
        accepted = decision["status"] == "recognized"

        if truth is None:
            unknown_sims.append(best_sim)
            unknown_accepted += int(accepted)
            for name, desc in HARD_UNKNOWN_PROBES:
                if q_path.name == name:
                    probes[name] = {
                        "description": desc,
                        "similarity": round(best_sim, 4),
                        "margin": round(best_margin, 4),
                        "nearest_sku": f"{decision['packaging_type']}/{decision['sku_id']}",
                        "status": decision["status"],
                    }
            continue

        n_known += 1
        ranked_keys = [(r["sku_id"], r["packaging_type"]) for r in sku_ranks]
        top5_hits += int(truth in ranked_keys[:5])

        if pred_key == truth:
            top1_hits += 1
            known_ok_sims.append(best_sim)
            margin_ok.append(best_margin)
            recognized_ok += int(accepted)
            rejected += int(not accepted)
        else:
            known_bad_sims.append(best_sim)
            margin_bad.append(best_margin)
            misidentified += int(accepted)
            rejected += int(not accepted)
            true_attr = attr_map.get(truth) or resolve_sku_attributes(*truth)
            if pred_key is not None:
                pred_attr = attr_map.get(pred_key) or resolve_sku_attributes(*pred_key)
                rel = classify_pair_relationship(true_attr, pred_attr)
                error_counts[rel] += 1
                confusions[f"{truth[1]}/{truth[0]} -> {pred_key[1]}/{pred_key[0]} ({rel})"] += 1
            else:
                error_counts["no_prediction"] += 1

    n_kn = max(n_known, 1)
    n_unk = max(len(unknown_sims), 1)
    return {
        "label": label,
        "model": model_id,
        "n_gallery_images": len(entries),
        "n_gallery_skus": len(gallery_products),
        "n_known_eval": n_known,
        "n_known_missing_gallery": n_missing,
        "n_unknown_eval": len(unknown_sims),
        "self_matches_removed": n_self_removed,
        "accuracy": {
            "top1": round(top1_hits / n_kn, 4),
            "top5": round(top5_hits / n_kn, 4),
            "top1_errors": n_known - top1_hits,
            "recognized_ok_rate": round(recognized_ok / n_kn, 4),
            "misidentified_accept_rate": round(misidentified / n_kn, 4),
            "known_rejected_rate": round(rejected / n_kn, 4),
            "unknown_false_accept_rate": round(unknown_accepted / n_unk, 4),
        },
        "errors_by_type": {
            name: error_counts.get(name, 0)
            for name in (
                "size_sibling",
                "flavor_sibling",
                "duplicate_sku_folder",
                "same_brand_line_other",
                "same_brand_other_line",
                "same_brand_other_packaging",
                "other_brand",
            )
        },
        "top_confusions": dict(sorted(confusions.items(), key=lambda kv: (-kv[1], kv[0]))[:15]),
        "distributions": {
            "known_correct_sim": percentiles(known_ok_sims),
            "known_wrong_sim": percentiles(known_bad_sims),
            "unknown_sim": percentiles(unknown_sims),
            "margin_when_correct": percentiles(margin_ok),
            "margin_when_wrong": percentiles(margin_bad),
        },
        "gallery_cones": gallery_cone_metrics(gallery_vecs, entries, attr_map),
        "hard_unknown_probes": probes,
    }


def print_comparison_table(results: list[dict], threshold: float, margin: float) -> None:
    if not results:
        return
    labels = [r["label"] for r in results]
    col_w = max(14, *(len(name) + 2 for name in labels))
    metric_w = 44
    width = metric_w + 4 + col_w * len(results)

    def row(title: str, vals: list[str]) -> None:
        print(f"  {title:<{metric_w}}" + "".join(f"{v:>{col_w}}" for v in vals))

    def pct(v: float | None) -> str:
        return "-" if v is None else f"{v * 100:.1f}%"

    def dec(v: float | None) -> str:
        return "-" if v is None else f"{v:.4f}"

    def get(r: dict, *path):
        cur = r
        for p in path:
            cur = (cur or {}).get(p)
        return cur

    print()
    print("=" * width)
    print(f"STAGE-2 EMBEDDER BENCHMARK (prototype scoring | th={threshold:.2f}, margin={margin:.2f})")
    print("=" * width)
    row("Metric", labels)
    print("-" * width)

    print(f" [1] Overall recognition (known n={results[0]['n_known_eval']})")
    row("Top-1 accuracy (no threshold)", [pct(r["accuracy"]["top1"]) for r in results])
    row("Top-5 accuracy (no threshold)", [pct(r["accuracy"]["top5"]) for r in results])
    row(f"Recognized correctly (@th={threshold:.2f})", [pct(r["accuracy"]["recognized_ok_rate"]) for r in results])
    row(f"Accepted as wrong SKU (@th={threshold:.2f})", [pct(r["accuracy"]["misidentified_accept_rate"]) for r in results])
    row("Top-1 errors (count)", [str(r["accuracy"]["top1_errors"]) for r in results])
    print("-" * width)

    print(" [2] Error breakdown (improvement 1: catalog sampler)")
    row("Size-sibling errors (1.25L vs 2L ...)", [str(r["errors_by_type"]["size_sibling"]) for r in results])
    row("Flavor-sibling errors (same size)", [str(r["errors_by_type"]["flavor_sibling"]) for r in results])
    row("Duplicate-folder errors", [str(r["errors_by_type"]["duplicate_sku_folder"]) for r in results])
    row(
        "Other errors (line / packaging / brand)",
        [
            str(
                sum(
                    r["errors_by_type"][k]
                    for k in (
                        "same_brand_line_other",
                        "same_brand_other_line",
                        "same_brand_other_packaging",
                        "other_brand",
                    )
                )
            )
            for r in results
        ],
    )
    print("-" * width)

    print(" [3] Margin and cone separation (improvement 3: ArcFace / CosFace)")
    row("Margin when correct (median)", [dec(get(r, "distributions", "margin_when_correct", "p50")) for r in results])
    row("Margin when correct (p10)", [dec(get(r, "distributions", "margin_when_correct", "p10")) for r in results])
    row("Known correct cosine (p10)", [dec(get(r, "distributions", "known_correct_sim", "p10")) for r in results])
    row("Gallery flavor-sibling proto cos (p90)", [dec(get(r, "gallery_cones", "proto_flavor_sibling_cosine", "p90")) for r in results])
    row("Gallery size-sibling proto cos (p90)", [dec(get(r, "gallery_cones", "proto_size_sibling_cosine", "p90")) for r in results])
    row("Gap: same-SKU p10 - flavor-sibling p90", [dec(get(r, "gallery_cones", "gap_intra_p10_vs_flavor_sib_p90")) for r in results])
    row("Gap: same-SKU p10 - size-sibling p90", [dec(get(r, "gallery_cones", "gap_intra_p10_vs_size_sib_p90")) for r in results])
    print("-" * width)

    print(f" [4] Open-set rejection (unknown n={results[0]['n_unknown_eval']})")
    row(f"Unknown false-accept (@th={threshold:.2f})", [pct(r["accuracy"]["unknown_false_accept_rate"]) for r in results])
    row("Unknown best cosine (median)", [dec(get(r, "distributions", "unknown_sim", "p50")) for r in results])
    row("Unknown best cosine (p90)", [dec(get(r, "distributions", "unknown_sim", "p90")) for r in results])
    for name, desc in HARD_UNKNOWN_PROBES:
        row(f"Probe {name} ({desc})", [dec(get(r, "hard_unknown_probes", name, "similarity")) for r in results])
    print("=" * width)

    for r in results:
        print(f"\nTop confusions for [{r['label']}] ({r['model']}), self-matches removed: {r['self_matches_removed']}")
        if not r["top_confusions"]:
            print("  (none)")
        for pair, count in list(r["top_confusions"].items())[:10]:
            print(f"  {count}x  {pair}")
    print()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA requested but unavailable; falling back to cpu")
        device = "cpu"

    gallery_records = collect_gallery_images(args.source)
    known_items = collect_known_eval(find_dir(args.eval_dir, ("Known", "known")))
    unknown_paths = collect_unknown_eval(find_dir(args.eval_dir, ("unknown", "Unknown")))
    logging.info(
        "Gallery: %d images | eval: %d known, %d unknown crops",
        len(gallery_records), len(known_items), len(unknown_paths),
    )

    catalog_map = load_catalog_csv(args.catalog)
    all_keys = {(r["sku_id"], r["packaging_type"]) for r in gallery_records} | {t for _, t in known_items}
    attr_map = {k: resolve_sku_attributes(k[0], k[1], catalog_map) for k in all_keys}

    results = [
        evaluate_model(label, model_id, gallery_records, known_items, unknown_paths, attr_map, args, device)
        for label, model_id in parse_model_specs(args.models)
    ]
    print_comparison_table(results, args.threshold, args.margin)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {"threshold": args.threshold, "margin": args.margin, "k_search": args.k_search, "results": results},
            indent=2,
        ),
        encoding="utf-8",
    )
    logging.info("Wrote benchmark report to %s", args.out)


if __name__ == "__main__":
    main()
