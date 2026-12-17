"""Lightweight zero-dependency .env file loader.

Loads key=value pairs from `.env` in the working directory (or `SHELF_ENV_FILE`)
into `os.environ` without overriding already-set OS / systemd environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: Path | str | None = None, *, override: bool = False) -> bool:
    raw_path = path or os.environ.get("SHELF_ENV_FILE")
    if raw_path:
        env_file = Path(raw_path)
    else:
        cwd_env = Path(".env")
        repo_env = Path(__file__).resolve().parent / ".env"
        env_file = cwd_env if cwd_env.is_file() else repo_env
    if not env_file.is_file():
        return False

    try:
        lines = env_file.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return False

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if override or key not in os.environ:
            os.environ[key] = value
    return True
