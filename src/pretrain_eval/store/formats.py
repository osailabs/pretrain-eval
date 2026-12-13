from __future__ import annotations

import json
import os
import re
import tempfile
import tomllib
from pathlib import Path
from typing import Any

import tomli_w
import yaml

from pretrain_eval.schema import OutputFormat

SUPPORTED_EXTENSIONS: dict[str, OutputFormat] = {
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
}


def detect_format(path: Path) -> OutputFormat | None:
    return SUPPORTED_EXTENSIONS.get(path.suffix.lower())


def _strip_nones(obj: Any) -> Any:
    """TOML has no null value; recursively omit None entries before serialization."""
    if isinstance(obj, dict):
        return {k: _strip_nones(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_nones(v) for v in obj if v is not None]
    return obj


def _sort_keys_recursive(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sort_keys_recursive(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, list):
        return [_sort_keys_recursive(v) for v in obj]
    return obj


def read_structured_file(path: Path) -> tuple[dict[str, Any], OutputFormat]:
    fmt = detect_format(path)
    if fmt is None:
        raise ValueError(f"Unsupported file extension: {path.suffix}")
    text = path.read_text(encoding="utf-8")
    if fmt == "json":
        data = json.loads(text)
    elif fmt == "yaml":
        data = yaml.safe_load(text)
    elif fmt == "toml":
        data = tomllib.loads(text)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported format: {fmt}")
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {path}, got {type(data).__name__}")
    return data, fmt


def dump_structured_text(data: dict[str, Any], fmt: OutputFormat) -> str:
    if fmt == "json":
        return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if fmt == "yaml":
        return yaml.safe_dump(
            data,
            sort_keys=True,
            allow_unicode=True,
            default_flow_style=False,
            width=100,
        )
    if fmt == "toml":
        cleaned = _sort_keys_recursive(_strip_nones(data))
        return tomli_w.dumps(cleaned)
    raise ValueError(f"Unsupported output format: {fmt}")


def write_structured_file(path: Path, data: dict[str, Any], fmt: OutputFormat) -> Path:
    """Atomically write canonical JSON, YAML, or TOML to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = dump_structured_text(data, fmt)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-._")
    return slug.lower() or "unnamed"
