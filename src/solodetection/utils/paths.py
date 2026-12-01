"""Résolution des chemins : le dataset vit HORS du repo.

Ordre de recherche de la racine des données :
  1. variable d'environnement MJF_DATA_ROOT ;
  2. ligne MJF_DATA_ROOT=... dans le fichier .env à la racine du repo ;
  3. dossier par défaut C:\\MJF_DATA_ROOT, s'il existe ;
  4. sinon, erreur.

Exception : le cache de FEATURES peut être copié dans le repo, en data/features/ (data/ est
ignoré par git). S'il existe, features_root() l'utilise en priorité. Les vidéos et l'audio
bruts, eux, restent obligatoirement hors du repo.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = Path(r"C:\MJF_DATA_ROOT")
REPO_FEATURES_DIR = REPO_ROOT / "data" / "features"  # copie locale du cache (data/ ignoré par git)


def _read_dotenv(key: str) -> str | None:
    """Lit `key` dans le .env du repo (format KEY=valeur), sans dépendance externe."""
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        return None
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() == key:
            return value.strip().strip('"').strip("'") or None
    return None


# Modèles Hugging Face téléchargés dans le projet (.cache/ est ignoré par git), pas dans ~/.cache.
os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".cache" / "huggingface"))


def data_root() -> Path:
    """Racine du dataset (voir l'ordre de recherche dans la docstring du module)."""
    value = os.environ.get("MJF_DATA_ROOT") or _read_dotenv("MJF_DATA_ROOT")
    if value:
        root = Path(value).expanduser().resolve()
    elif DEFAULT_DATA_ROOT.is_dir():
        root = DEFAULT_DATA_ROOT.resolve()
    else:
        raise RuntimeError(
            "Dossier de données introuvable. Soit placer les données dans "
            f"{DEFAULT_DATA_ROOT}, soit définir MJF_DATA_ROOT (variable d'environnement "
            "ou fichier .env à la racine du repo, voir .env.example)."
        )
    if not root.is_dir():
        raise RuntimeError(f"MJF_DATA_ROOT pointe vers un dossier qui n'existe pas : {root}")
    if root.is_relative_to(REPO_ROOT):
        raise RuntimeError(f"Le dataset ne doit pas être dans le repo : {root}")
    return root


def features_root(features_dir: str = "features") -> Path:
    """Dossier du cache de features.

    = data/features/ dans le repo s'il existe (copie locale, ignorée par git),
    sinon $MJF_DATA_ROOT/<features_dir> (features_dir vient de configs/default.yaml).
    """
    if REPO_FEATURES_DIR.is_dir():
        return REPO_FEATURES_DIR
    return data_root() / features_dir


def repo_path(relative: str) -> Path:
    """Chemin d'un fichier versionné du repo (ex. configs/default.yaml)."""
    return REPO_ROOT / relative


def feature_file(features_dir: Path, extractor: str, media_filename: str) -> Path:
    """Fichier .npz des features d'un enregistrement, ex. features/mert/MERT-v1-95M/<nom de la vidéo>.npz."""
    return features_dir / extractor / (Path(media_filename).stem + ".npz")
