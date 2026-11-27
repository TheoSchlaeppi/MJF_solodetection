"""Résolution des chemins : le dataset vit HORS du repo (variable MJF_DATA_ROOT)."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def data_root() -> Path:
    """Racine du dataset, définie par la variable d'environnement MJF_DATA_ROOT."""
    value = os.environ.get("MJF_DATA_ROOT")
    if not value:
        raise RuntimeError(
            "MJF_DATA_ROOT n'est pas défini. Copier .env.example en .env "
            "et y indiquer le chemin absolu du dataset (en dehors du repo)."
        )
    root = Path(value).expanduser().resolve()
    if root.is_relative_to(REPO_ROOT):
        raise RuntimeError(f"Le dataset ne doit pas être dans le repo : {root}")
    return root
