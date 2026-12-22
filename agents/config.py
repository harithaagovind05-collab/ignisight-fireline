"""Shared config loading for the agents package.

All tunable numbers live in config.yaml under the `agents:` section.
"""
from __future__ import annotations

from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def resolve_path(path) -> Path:
    """Return an absolute path. Relative paths are resolved from the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path=None) -> dict:
    """Load config.yaml (or a given path)."""
    path = resolve_path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config at {path} is empty or not a mapping")
    return config
