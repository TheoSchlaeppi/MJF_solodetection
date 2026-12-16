"""Instrument baseline WITHOUT training, to compare with the BiGRU's learned head.

Audio: PANNs AudioSet probabilities, grouped by family (max over the family's classes).
Video: CLIP probabilities of the main person (`inst_*` among the 24 raw features).

PANNs hears the whole band: an accompanying piano keeps a high probability during a sax solo.
So each family is compared with ITS usual level in the song: score = (mean over the segment
− mean over the song) / std over the song. What "rises" during the segment is the soloist.
Audio and video scores (when the video knows the family) are added.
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
    """(T, 527) AudioSet probabilities -> (T, 7), one value per family (max over its classes)."""
    idx = {l: i for i, l in enumerate(labels)}
    out = np.zeros((len(probs), len(FAMILIES)), np.float64)
    for k, fam in enumerate(FAMILIES):
        cols = [idx[c] for c in AUDIOSET_CLASSES[fam] if c in idx]
        if cols:
            out[:, k] = np.asarray(probs[:, cols], np.float64).max(axis=1)
    return out


def video_family_probs(video_raw: np.ndarray, names: list[str]) -> np.ndarray:
    """(T, 24) raw video features -> (T, 7), NaN for the families CLIP does not cover ("other")."""
    out = np.full((len(video_raw), len(FAMILIES)), np.nan)
    for k, fam in enumerate(FAMILIES):
        col = f"inst_{fam}"
        if col in names:
            out[:, k] = video_raw[:, names.index(col)]
    return out


def _relative(fam: np.ndarray, sl: slice) -> np.ndarray:
    """(segment mean − song mean) / song std, per family (NaNs ignored)."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # « Mean of empty slice » : famille absente
        mu, sd = np.nanmean(fam, axis=0), np.nanstd(fam, axis=0)
        seg = np.nanmean(fam[sl], axis=0)
    return (seg - mu) / np.where(sd > 1e-6, sd, 1.0)


def zero_shot_family(audio_fam: np.ndarray | None, video_fam: np.ndarray | None, sl: slice) -> int:
    """Predicted family for the segment `sl` (window indices)."""
    score = np.zeros(len(FAMILIES))
    if audio_fam is not None:
        score += np.nan_to_num(_relative(audio_fam, sl))
    if video_fam is not None:
        score += np.nan_to_num(_relative(video_fam, sl))
    return int(score.argmax())
