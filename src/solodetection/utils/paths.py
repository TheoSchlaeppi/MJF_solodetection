"""Path resolution: the dataset lives OUTSIDE the repo.

Search order for the data root:
  1. environment variable MJF_DATA_ROOT;
  2. line MJF_DATA_ROOT=... in the .env file at the repo root;
  3. default folder C:\\MJF_DATA_ROOT, if it exists;
  4. otherwise, error.

Exception: the FEATURES cache can be copied into the repo, in data/features/ (data/ is ignored by git).
If it exists, features_root() uses it first. Raw videos and audio must stay outside the repo.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = Path(r"C:\MJF_DATA_ROOT")
REPO_FEATURES_DIR = REPO_ROOT / "data" / "features"  # copie locale du cache (data/ ignoré par git)


def _read_dotenv(key: str) -> str | None:
    """Reads `key` from the repo's .env (KEY=value format), without external dependency."""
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
    """Root of the dataset (see the search order in the module docstring)."""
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
    """Folder of the features cache.

    = data/features/ in the repo if it exists (local copy, ignored by git),
    otherwise $MJF_DATA_ROOT/<features_dir> (features_dir comes from configs/default.yaml).
    """
    if REPO_FEATURES_DIR.is_dir():
        return REPO_FEATURES_DIR
    return data_root() / features_dir


def repo_path(relative: str) -> Path:
    """Path of a versioned file of the repo (e.g. configs/default.yaml)."""
    return REPO_ROOT / relative


def feature_file(features_dir: Path, extractor: str, media_filename: str) -> Path:
    """Feature .npz file of a recording, e.g. features/mert/MERT-v1-95M/<video name>.npz."""
    return features_dir / extractor / (Path(media_filename).stem + ".npz")
