"""Découpage train/val/test à partir des colonnes `split` et `fold` du CSV.

Le découpage lui-même (stratifié par période, groupé par concert) est calculé
une fois par scripts/make_splits.ps1 et stocké dans solos_timecodes_split.csv.
Ici on ne fait que le lire :
  - test  : split == "test" (jamais utilisé pendant le développement)
  - val   : split == "dev" et fold == val_fold
  - train : les autres folds de dev, + split == "train" (données ajoutées, ex. morceaux MJF de YouTube) :
            toujours en train, jamais en validation, donc les folds de validation restent comparables
  - exclu : vidéo écartée (fichier tronqué, annotation indécidable), dans aucun groupe

Les features sont extraites pour tous les fichiers indépendamment du découpage
(les extracteurs sont figés, donc aucune fuite) : changer de fold ne demande
aucune ré-extraction.
"""

from __future__ import annotations

from solodetection.data.annotations import Recording


def dev_folds(recs: list[Recording]) -> list[int]:
    return sorted({r.fold for r in recs if r.split == "dev" and r.fold is not None})


def split_recordings(
    recs: list[Recording], val_fold: int | None
) -> dict[str, list[Recording]]:
    """Renvoie {'train', 'val', 'test'}. val_fold=None -> tout le dev en train (entraînement final)."""
    unknown = {r.split for r in recs} - {"dev", "train", "test", "exclu"}
    if unknown:
        raise ValueError(f"Valeurs de split inconnues : {unknown}")
    if val_fold is not None and val_fold not in dev_folds(recs):
        raise ValueError(f"Fold {val_fold} absent (folds : {dev_folds(recs)})")
    out = {"train": [], "val": [], "test": []}
    for r in recs:
        if r.split == "exclu":
            continue
        if r.split == "test":
            out["test"].append(r)
        elif r.split == "dev" and val_fold is not None and r.fold == val_fold:
            out["val"].append(r)
        else:
            out["train"].append(r)
    return out
