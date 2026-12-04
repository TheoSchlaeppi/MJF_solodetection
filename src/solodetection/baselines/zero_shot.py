"""Baseline instrument SANS entraînement, pour comparer à la tête apprise du BiGRU.

Audio : probabilités AudioSet de PANNs, regroupées par famille (max sur les classes de la famille).
Vidéo : probabilités CLIP de la personne principale (`inst_*` des 24 features brutes).

PANNs entend tout le groupe : un piano qui accompagne garde une forte probabilité pendant le solo de
sax. On compare donc chaque famille à SON niveau habituel dans le morceau : score = (moyenne sur le
segment − moyenne sur le morceau) / écart-type sur le morceau. Ce qui « monte » pendant le segment
est le soliste. Les scores audio et vidéo (quand la vidéo connaît la famille) sont additionnés.
"""

from __future__ import annotations

import warnings

import numpy as np

from solodetection.data.instruments import FAMILIES

AUDIOSET_CLASSES = {
    "guitare": ("Guitar", "Electric guitar", "Acoustic guitar", "Steel guitar, slide guitar"),
    "saxophone": ("Saxophone",),
    "claviers": ("Keyboard (musical)", "Piano", "Electric piano", "Organ", "Electronic organ",
                 "Hammond organ", "Synthesizer"),
    "cuivres": ("Brass instrument", "Trumpet", "Trombone", "French horn"),
    "basse": ("Bass guitar", "Double bass"),
    "batterie": ("Drum kit", "Drum", "Snare drum", "Percussion", "Cymbal", "Drum roll", "Tabla"),
    "autre": ("Flute", "Violin, fiddle", "Clarinet", "Harmonica"),
}


def audio_family_probs(probs: np.ndarray, labels: list[str]) -> np.ndarray:
    """(T, 527) probabilités AudioSet -> (T, 7) une valeur par famille (max sur ses classes)."""
    idx = {l: i for i, l in enumerate(labels)}
    out = np.zeros((len(probs), len(FAMILIES)), np.float64)
    for k, fam in enumerate(FAMILIES):
        cols = [idx[c] for c in AUDIOSET_CLASSES[fam] if c in idx]
        if cols:
            out[:, k] = np.asarray(probs[:, cols], np.float64).max(axis=1)
    return out


def video_family_probs(video_raw: np.ndarray, names: list[str]) -> np.ndarray:
    """(T, 24) features vidéo brutes -> (T, 7), NaN pour les familles que CLIP ne couvre pas (« autre »)."""
    out = np.full((len(video_raw), len(FAMILIES)), np.nan)
    for k, fam in enumerate(FAMILIES):
        col = f"inst_{fam}"
        if col in names:
            out[:, k] = video_raw[:, names.index(col)]
    return out


def _relative(fam: np.ndarray, sl: slice) -> np.ndarray:
    """(moyenne segment − moyenne morceau) / écart-type morceau, par famille (NaN ignorés)."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # « Mean of empty slice » : famille absente
        mu, sd = np.nanmean(fam, axis=0), np.nanstd(fam, axis=0)
        seg = np.nanmean(fam[sl], axis=0)
    return (seg - mu) / np.where(sd > 1e-6, sd, 1.0)


def zero_shot_family(audio_fam: np.ndarray | None, video_fam: np.ndarray | None, sl: slice) -> int:
    """Famille prédite pour le segment `sl` (indices de fenêtres)."""
    score = np.zeros(len(FAMILIES))
    if audio_fam is not None:
        score += np.nan_to_num(_relative(audio_fam, sl))
    if video_fam is not None:
        score += np.nan_to_num(_relative(video_fam, sl))
    return int(score.argmax())
