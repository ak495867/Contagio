from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

CONFIG_FILENAMES = (".contagio.toml", "contagio.toml", "pyproject.toml")


def _normalize_keys(payload: dict[str, Any]) -> dict[str, Any]:
    return {str(key).replace("-", "_"): value for key, value in payload.items()}


def discover_config_path(cwd: Path | None = None) -> Path | None:
    root = (cwd or Path.cwd()).resolve()
    for name in CONFIG_FILENAMES:
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


def load_config(
    config_path: str | Path | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    if config_path is not None:
        path = Path(config_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if tomllib is None:
            raise RuntimeError("TOML configuration requires Python 3.11+ or tomli")
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        if path.name == "pyproject.toml":
            tool_section = raw.get("tool", {})
            section = tool_section.get("contagio", {}) if isinstance(tool_section, dict) else {}
        else:
            section = raw
        if not isinstance(section, dict):
            raise ValueError(f"{path} configuration must be a TOML table")
        return _normalize_keys(section)
    discovered = discover_config_path(cwd)
    if discovered is None or tomllib is None:
        return {}
    raw = tomllib.loads(discovered.read_text(encoding="utf-8"))
    if discovered.name == "pyproject.toml":
        tool_section = raw.get("tool", {})
        if not isinstance(tool_section, dict) or "contagio" not in tool_section:
            return {}
        section = tool_section["contagio"]
    else:
        section = raw
    if not isinstance(section, dict):
        raise ValueError(f"{discovered} configuration must be a TOML table")
    return _normalize_keys(section)
