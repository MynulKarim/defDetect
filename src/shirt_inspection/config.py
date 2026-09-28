from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML and resolve data paths relative to the configuration file."""
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for key in ("database_path", "image_root", "processed_dir"):
        value = Path(config["data"][key])
        if not value.is_absolute():
            config["data"][key] = str((config_path.parent / value).resolve())
    output_dir = Path(config["project"]["output_dir"])
    if not output_dir.is_absolute():
        config["project"]["output_dir"] = str((config_path.parent.parent / output_dir).resolve())
    return config

