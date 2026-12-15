"""Labels par fenêtre de 0,5 s (même grille que les features, voir features/windowing.py).

- y[k] = 1 si le CENTRE de la fenêtre k est dans un solo, sinon 0.
- mask[k] = False si ce centre est à moins de `ignore_margin_s` d'un début ou d'une fin de solo :
  les timecodes annotés sont approximatifs (à ~1 s près), on ne pénalise pas le modèle là-dessus.
"""

from __future__ import annotations

import numpy as np

from solodetection.data.annotations import Recording


def window_labels(rec: Recording, n_windows: int, window_s: float = 0.5, ignore_margin_s: float = 1.0,
                  keep_gap_centers: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(y uint8 (n_windows,), mask bool (n_windows,)) pour un enregistrement.

    keep_gap_centers : entre deux solos séparés de moins de 2 x ignore_margin_s, la marge masque tout le trou et le
    modèle n'apprend jamais qu'il y a une coupure. On garde alors la fenêtre du milieu du trou (piste « frontières »)."""
    t = (np.arange(n_windows) + 0.5) * window_s
    y = np.zeros(n_windows, bool)
    mask = np.ones(n_windows, bool)
    for s in rec.solos:
        y |= (t >= s.start_s) & (t < s.end_s)
        if ignore_margin_s > 0:
            for b in (s.start_s, s.end_s):
                mask &= np.abs(t - b) >= ignore_margin_s
    if keep_gap_centers and ignore_margin_s > 0:
        solos = sorted((s.start_s, s.end_s) for s in rec.solos)
        for (_, e), (s2, _) in zip(solos, solos[1:]):
            if 0 < s2 - e < 2 * ignore_margin_s:
                inside = np.flatnonzero((t > e) & (t < s2))
                if len(inside):
                    mask[inside[np.argmin(np.abs(t[inside] - (e + s2) / 2))]] = True
    return y.astype(np.uint8), mask


def boundary_weights(rec: Recording, n_windows: int, window_s: float = 0.5, near_s: float = 10.0,
                     weight: float = 1.0) -> np.ndarray:
    """Poids par fenêtre pour la loss solo/pas solo (piste « frontières ») : `weight` pour les fenêtres HORS solo à
    moins de `near_s` d'un début ou d'une fin de solo (trous entre deux solos, débordements avant/après), 1 ailleurs.
    Le modèle est ainsi plus puni quand il prolonge un solo ou en fusionne deux."""
    t = (np.arange(n_windows) + 0.5) * window_s
    w = np.ones(n_windows, np.float32)
    if weight == 1.0 or not rec.solos:
        return w
    inside = np.zeros(n_windows, bool)
    near = np.zeros(n_windows, bool)
    for s in rec.solos:
        inside |= (t >= s.start_s) & (t < s.end_s)
        near |= ((t >= s.start_s - near_s) & (t < s.start_s)) | ((t >= s.end_s) & (t < s.end_s + near_s))
    w[near & ~inside] = weight
    return w


def window_instruments(rec: Recording, n_windows: int, window_s: float = 0.5) -> np.ndarray:
    """Famille de l'instrument soliste par fenêtre (indice dans FAMILIES), -1 hors solo."""
    from solodetection.data.instruments import family_index

    t = (np.arange(n_windows) + 0.5) * window_s
    inst = np.full(n_windows, -1, np.int64)
    for s in rec.solos:
        if s.instrument.strip():   # instrument non renseigné : le solo compte, pas son instrument (reste à -1)
            inst[(t >= s.start_s) & (t < s.end_s)] = family_index(s.instrument)
    return inst
