"""Résolution des chemins : le dataset vit HORS du repo (variable MJF_DATA_ROOT)."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# Modèles Hugging Face téléchargés dans le projet (.cache/ est ignoré par git), pas dans ~/.cache.
os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".cache" / "huggingface"))


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Charge les variables KEY=VALUE du fichier .env (sans écraser l'environnement)."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def data_root() -> Path:
    """Racine du dataset, définie par la variable d'environnement MJF_DATA_ROOT."""
    load_dotenv()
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


def repo_path(relative: str) -> Path:
    """Chemin d'un fichier versionné (ex. annotations/solos_timecodes.csv)."""
    return REPO_ROOT / relative


def feature_file(features_dir: Path, extractor: str, audio_filename: str) -> Path:
    """Fichier .npz des features d'un enregistrement, ex. features/mert/MERT-v1-95M/<nom>.npz."""
    return features_dir / extractor / (Path(audio_filename).stem + ".npz")
