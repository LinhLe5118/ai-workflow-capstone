"""JSONL logging for model training and predictions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def log_dir_for_mode(mode: str = "production", base_dir: str | Path = "logs") -> Path:
    root = Path(base_dir)
    return root / "test" if mode == "test" else root / "production"


def log_path(log_type: str, mode: str = "production", base_dir: str | Path = "logs") -> Path:
    if log_type not in {"train", "predict"}:
        raise ValueError("log_type must be 'train' or 'predict'")
    return log_dir_for_mode(mode, base_dir) / f"{log_type}.jsonl"


def write_log(log_type: str, record: dict, mode: str = "production", base_dir: str | Path = "logs") -> dict:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        **record,
    }
    path = log_path(log_type, mode, base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def read_logs(log_type: str, mode: str = "production", base_dir: str | Path = "logs") -> list[dict]:
    path = log_path(log_type, mode, base_dir)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]
