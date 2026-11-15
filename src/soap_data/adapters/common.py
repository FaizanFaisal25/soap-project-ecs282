from __future__ import annotations

from pathlib import Path
from typing import Any

from ..io import sha256_file


def files_with_suffix(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")
    return sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.casefold() in suffixes
    )


def checksum(path: Path, cache: dict[Path, str]) -> str:
    if path not in cache:
        cache[path] = sha256_file(path)
    return cache[path]


def first_text(row: dict[str, Any], names: tuple[str, ...]) -> str:
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, dict):
            nested = first_text(value, ("text", "content", "value", "section_text"))
            if nested:
                return nested
    return ""
