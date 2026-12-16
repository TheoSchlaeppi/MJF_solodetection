"""Chargement des fichiers de configuration YAML."""

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:  # le config a des accents ; Windows lirait en cp1252
        return yaml.safe_load(f)
