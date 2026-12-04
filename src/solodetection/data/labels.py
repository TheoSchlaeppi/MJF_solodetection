"""Labels par fenêtre de 0,5 s (même grille que les features, voir features/windowing.py).

- y[k] = 1 si le CENTRE de la fenêtre k est dans un solo, sinon 0.
- mask[k] = False si ce centre est à moins de `ignore_margin_s` d'un début ou d'une fin de solo :
  les timecodes annotés sont approximatifs (à ~1 s près), on ne pénalise pas le modèle là-dessus.
- bound[k] (window_boundaries) : cible « un solo commence ou finit ici », entre 0 et 1. Elle vaut 1
  sur une frontière et décroît en gaussienne autour (timecodes approximatifs) ; c'est elle qui
  apprend au modèle à séparer deux solos qui s'enchaînent, que `y` (1 tout du long) ne distingue pas.
"""

from __future__ import annotations

import numpy as np

from solodetection.data.annotations import Recording


def window_labels(rec: Recording, n_windows: int, window_s: float = 0.5,
                  ignore_margin_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(y uint8 (n_windows,), mask bool (n_windows,)) pour un enregistrement."""
    t = (np.arange(n_windows) + 0.5) * window_s
    y = np.zeros(n_windows, bool)
    mask = np.ones(n_windows, bool)
    for s in rec.solos:
        y |= (t >= s.start_s) & (t < s.end_s)
        if ignore_margin_s > 0:
            for b in (s.start_s, s.end_s):
                mask &= np.abs(t - b) >= ignore_margin_s
    return y.astype(np.uint8), mask


def window_instruments(rec: Recording, n_windows: int, window_s: float = 0.5) -> np.ndarray:
    """Famille de l'instrument soliste par fenêtre (indice dans FAMILIES), -1 hors solo."""
    from solodetection.data.instruments import family_index

    t = (np.arange(n_windows) + 0.5) * window_s
    inst = np.full(n_windows, -1, np.int64)
    for s in rec.solos:
        inst[(t >= s.start_s) & (t < s.end_s)] = family_index(s.instrument)
    return inst


def boundary_times(rec: Recording, duration_s: float, edge_s: float = 1.0) -> np.ndarray:
    """Instants des débuts et fins de solo (s), triés, sans doublons (la fin d'un solo et le début du
    suivant, à moins d'une seconde, comptent pour une seule frontière). Les frontières à moins de
    `edge_s` du début ou de la fin de la vidéo sont retirées : rien à détecter (la vidéo commence ou
    s'arrête là)."""
    times = sorted(t for s in rec.solos for t in (s.start_s, s.end_s))
    merged: list[float] = []
    for t in times:
        if merged and t - merged[-1] < 1.0:
            merged[-1] = (merged[-1] + t) / 2
        else:
            merged.append(t)
    return np.array([t for t in merged if edge_s <= t <= duration_s - edge_s], np.float64)


def window_boundaries(rec: Recording, n_windows: int, window_s: float = 0.5,
                      sigma_s: float = 0.75) -> np.ndarray:
    """Cible douce « frontière de solo » par fenêtre (n_windows,) float32, entre 0 et 1.

    = max sur les frontières b de exp(-(t - b)² / 2σ²) : 1 sur la frontière, ~0,4 à ±1 s, ~0,1 à ±1,5 s.
    """
    t = (np.arange(n_windows) + 0.5) * window_s
    out = np.zeros(n_windows, np.float64)
    for b in boundary_times(rec, n_windows * window_s):
        out = np.maximum(out, np.exp(-0.5 * ((t - b) / sigma_s) ** 2))
    return out.astype(np.float32)
