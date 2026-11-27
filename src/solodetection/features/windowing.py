"""Alignement temporel commun des modalités sur une grille de 0,5 s.

La fenêtre k couvre l'intervalle [k * window_s, (k + 1) * window_s).
Toutes les branches (audio, vidéo, labels) produisent une ligne par fenêtre
pour qu'on puisse les concaténer directement.
"""

from __future__ import annotations

import math

DEFAULT_WINDOW_S = 0.5


def n_windows(duration_s: float, window_s: float = DEFAULT_WINDOW_S) -> int:
    """Nombre de fenêtres couvrant `duration_s` (la dernière peut être partielle)."""
    return max(1, math.ceil(duration_s / window_s - 1e-9))


def window_index(t_s: float, window_s: float = DEFAULT_WINDOW_S) -> int:
    """Indice de la fenêtre contenant l'instant `t_s`."""
    return int(math.floor(t_s / window_s))
