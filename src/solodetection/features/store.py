"""Lecture/écriture des fichiers de features (.npz : un ou plusieurs tableaux + métadonnées JSON)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_features(path: Path, arrays: dict[str, np.ndarray], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")  # écrit puis renomme : pas de fichier à moitié écrit
    np.savez(tmp, **arrays, meta=json.dumps(meta, ensure_ascii=False))
    tmp.replace(path)


def load_features(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        return {k: f[k] for k in f.files if k != "meta"}, meta
