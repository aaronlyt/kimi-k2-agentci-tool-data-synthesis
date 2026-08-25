"""JSONL / JSON IO primitives (single implementation, atomic writes)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping


def _ensure_parent(path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_jsonl(path: Path | str, records: Iterable[Mapping[str, Any]]) -> Path:
    """Write records to ``path`` atomically (tmp file + rename)."""
    path = _ensure_parent(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, path)
    return path


def append_jsonl(path: Path | str, record: Mapping[str, Any]) -> Path:
    """Append one record to ``path`` (creating parents as needed)."""
    path = _ensure_parent(path)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return path


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts (raises on malformed lines)."""
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: malformed JSON line") from exc
    return records


def write_json(path: Path | str, obj: Any, *, indent: int = 2) -> Path:
    """Write ``obj`` as pretty JSON atomically."""
    path = _ensure_parent(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=indent, default=str)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def read_json(path: Path | str) -> Any:
    """Read a JSON document."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


__all__ = ["append_jsonl", "read_json", "read_jsonl", "write_json", "write_jsonl"]
