"""Structured JSONL performance logging and CLI analyzer.

Records per-request latency breakdowns (upload, network VPS<->RunPod, YOLO
detection, cropping, DINOv3 embedding, FAISS similarity search, disk/render)
to a JSONL file (default: `logs/perf.jsonl`) and emits a compact summary line
to standard logging (`journalctl -u shelf`).

Analyze saved logs anytime:
    python perf_log.py
    python perf_log.py --log logs/perf.jsonl --endpoint analyze --last 50
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("shelf-perf")

DISABLED_VALUES = {"0", "off", "none", "false"}


def default_perf_log_path(default: str = "logs/perf.jsonl") -> Path | None:
    raw = os.environ.get("PERF_LOG_PATH")
    if raw is None:
        return Path(default)
    clean = raw.strip()
    if not clean or clean.lower() in DISABLED_VALUES:
        return None
    return Path(clean)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _format_mb(n_bytes: int | None) -> str:
    if not n_bytes:
        return "0B"
    if n_bytes < 1024 * 1024:
        return f"{n_bytes / 1024:.0f}KB"
    return f"{n_bytes / (1024 * 1024):.2f}MB"


def format_perf_line(entry: dict[str, Any]) -> str:
    """Build a compact, scannable single-line summary for stdout / journalctl."""
    endpoint = entry.get("endpoint", "unknown")
    status = entry.get("status", "ok")
    mode = entry.get("mode") or "-"
    parts = [f"PERF {endpoint}"]
    if entry.get("request_id"):
        parts.append(f"req={entry['request_id']}")
    parts.append(f"mode={mode}")
    if status != "ok":
        parts.append(f"status={status}")
        if entry.get("http_status"):
            parts.append(f"http={entry['http_status']}")
    if entry.get("upload_bytes"):
        parts.append(f"size={_format_mb(entry['upload_bytes'])}")
    if entry.get("image_size"):
        w, h = entry["image_size"]
        parts.append(f"{w}x{h}")
    if "n_detections" in entry and entry["n_detections"] is not None:
        rec = entry.get("recognized", 0)
        unk = entry.get("unknown", 0)
        parts.append(f"dets={entry['n_detections']}({rec}ok/{unk}unk)")
    elif entry.get("n_images") is not None:
        parts.append(f"imgs={entry['n_images']}")

    timings = entry.get("timings_ms") or {}
    total = timings.get("request_total", timings.get("total"))
    order = (
        "upload_read",
        "decode",
        "client_resize",
        "network",
        "gpu_rpc_total",
        "detect",
        "gpu_crop",
        "embed_prep",
        "embed_gpu",
        "embed",
        "crop_write",
        "faiss_match",
        "faiss_search",
        "persist_index",
        "render_write",
    )
    breakdown = [f"{k}={timings[k]:.0f}ms" for k in order if k in timings and timings[k] is not None]
    total_str = f"total={total:.0f}ms" if isinstance(total, (int, float)) else ""
    header = " ".join(parts)
    if breakdown:
        return f"{header} | {total_str} [{' '.join(breakdown)}]"
    return f"{header} | {total_str}".rstrip(" |")


DEFAULT_MAX_LOG_BYTES = 10 * 1024 * 1024  # 10 MB before rotating to .1
TAIL_READ_WINDOW_BYTES = 512 * 1024       # Read last 512 KB for recent queries


class PerfLogger:
    """Thread-safe JSONL performance logger with size-based rotation and tail reading."""

    def __init__(
        self,
        log_path: Path | str | None = None,
        *,
        use_default: bool = True,
        max_bytes: int = DEFAULT_MAX_LOG_BYTES,
    ) -> None:
        if log_path is not None:
            self.path: Path | None = Path(log_path)
        elif use_default:
            self.path = default_perf_log_path()
        else:
            self.path = None
        self.max_bytes = max(1024, int(max_bytes))
        self._lock = threading.Lock()

    def _rotate_if_needed_locked(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            if self.path.stat().st_size >= self.max_bytes:
                backup = self.path.with_suffix(self.path.suffix + ".1")
                os.replace(self.path, backup)
        except OSError:
            pass

    def record(self, entry: dict[str, Any]) -> dict[str, Any]:
        payload = {"ts": _utc_now_iso(), **entry}
        logger.info("%s", format_perf_line(payload))
        if self.path is not None:
            line = json.dumps(payload, ensure_ascii=False)
            with self._lock:
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    self._rotate_if_needed_locked()
                    with self.path.open("a", encoding="utf-8") as fh:
                        fh.write(line + "\n")
                except OSError as exc:
                    logger.warning("Could not write perf log %s: %s", self.path, exc)
        return payload

    def read_recent(
        self,
        *,
        limit: int = 100,
        endpoint: str | None = None,
    ) -> list[dict[str, Any]]:
        if self.path is None or not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        try:
            size = self.path.stat().st_size
            with self.path.open("rb") as fh:
                if limit > 0 and size > TAIL_READ_WINDOW_BYTES:
                    fh.seek(max(0, size - TAIL_READ_WINDOW_BYTES))
                    fh.readline()  # discard partial first line
                text = fh.read().decode("utf-8", errors="replace")
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if endpoint and item.get("endpoint") != endpoint:
                    continue
                rows.append(item)
        except OSError:
            return []
        if limit > 0:
            rows = rows[-limit:]
        return rows


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def summarize_perf(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute count, errors, and avg/p50/p95/max (ms) per timing stage."""
    by_stage: dict[str, list[float]] = {}
    ok_count = 0
    error_count = 0
    for item in entries:
        if item.get("status", "ok") == "ok":
            ok_count += 1
        else:
            error_count += 1
        timings = item.get("timings_ms") or {}
        for key, value in timings.items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                by_stage.setdefault(key, []).append(float(value))

    stages: dict[str, dict[str, float | int]] = {}
    for key, vals in sorted(by_stage.items()):
        vals.sort()
        stages[key] = {
            "count": len(vals),
            "avg_ms": round(sum(vals) / len(vals), 1),
            "p50_ms": round(_percentile(vals, 50), 1),
            "p95_ms": round(_percentile(vals, 95), 1),
            "max_ms": round(vals[-1], 1),
        }

    return {
        "total_requests": len(entries),
        "ok": ok_count,
        "errors": error_count,
        "stages": stages,
    }


_default_logger: PerfLogger | None = None


def get_perf_logger() -> PerfLogger:
    global _default_logger
    if _default_logger is None:
        _default_logger = PerfLogger()
    return _default_logger


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize JSONL performance logs.")
    parser.add_argument(
        "--log",
        type=Path,
        default=default_perf_log_path() or Path("logs/perf.jsonl"),
        help="Path to perf JSONL file (default: logs/perf.jsonl)",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="Filter by endpoint (e.g. analyze, catalog_search, catalog_add_images)",
    )
    parser.add_argument(
        "--last",
        type=int,
        default=100,
        help="Analyze last N matching requests (0 = all, default: 100)",
    )
    parser.add_argument(
        "--recent",
        type=int,
        default=10,
        help="Print the last N individual request lines (default: 10)",
    )
    args = parser.parse_args()

    pl = PerfLogger(args.log)
    rows = pl.read_recent(limit=args.last, endpoint=args.endpoint)
    if not rows:
        print(f"No entries found in {args.log}" + (f" (endpoint={args.endpoint})" if args.endpoint else ""))
        return 0

    summary = summarize_perf(rows)
    print(
        f"Log: {args.log} | requests={summary['total_requests']} "
        f"(ok={summary['ok']}, errors={summary['errors']})"
    )
    print("")
    print(f"{'Stage':<18} {'Count':>6} {'Avg ms':>9} {'P50 ms':>9} {'P95 ms':>9} {'Max ms':>9}")
    print("-" * 66)
    for stage, st in summary["stages"].items():
        print(
            f"{stage:<18} {st['count']:>6} {st['avg_ms']:>9.1f} "
            f"{st['p50_ms']:>9.1f} {st['p95_ms']:>9.1f} {st['max_ms']:>9.1f}"
        )

    if args.recent > 0:
        print("")
        print(f"Last {min(args.recent, len(rows))} requests:")
        for row in rows[-args.recent:]:
            print(f"  {row.get('ts', '')}  {format_perf_line(row)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
