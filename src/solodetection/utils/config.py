"""Loading of YAML configuration files."""

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:  # the config has accents; Windows would read it as cp1252
        return yaml.safe_load(f)
