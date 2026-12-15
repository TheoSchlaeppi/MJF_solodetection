"""Nouveauté de Foote : où le son ou l'image changent nettement, calculé sur les features en cache, sans apprentissage.

Idée reprise du Jazz Structure Dataset (Balke et al., TISMIR 2022), où cette méthode (MFCC, noyau de 16 ou 32 s)
fait aussi bien qu'un CNN entraîné pour trouver les frontières de chorus. Chez nous, elle sert à couper deux solos
ENCHAÎNÉS (sans pause), que le réseau voit souvent comme un seul : un changement de soliste change le timbre
(MERT, PANNs) et l'image (qui est au premier plan, instrument vu par CLIP), même entre deux saxophonistes.

Pour chaque frontière b entre les pas b-1 et b : bloc gauche [b-L, b) et bloc droit [b, b+L), similarité cosinus,
pondérée par une gaussienne qui décroît avec la distance à b (noyau en damier de Foote) :
    nouveauté(b) = sim(gauche, gauche) + sim(droite, droite) - 2 sim(gauche, droite).
Elle est forte quand chaque bloc est homogène et que les deux diffèrent. On ne calcule que la bande de la matrice
d'auto-similarité utile au noyau : O(T × L × D) en mémoire et en calcul, même pour une vidéo de 2 h.

`semi_hmm.viterbi` l'utilise comme bonus sur la transition « solo -> solo enchaîné » (`chain_bonus`).
"""

from __future__ import annotations

import numpy as np

from solodetection.data.dataset import song_normalize

SOURCES = ("audio", "video", "audio+video")


def _unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, np.float32))
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def novelty_features(raw: dict[str, np.ndarray], source: str) -> np.ndarray:
    """Features en cache (sortie de `dataset.load_raw`) -> (T, D), lignes de norme 1.

    Chaque modalité est centrée-réduite sur la vidéo (on cherche ce qui CHANGE dans ce concert, pas ce qui le
    distingue des autres), mise à norme 1, puis les modalités sont mises bout à bout avec le même poids.
    MERT : moyenne des 13 couches. Vidéo : les 24 features brutes (pose, cadrage, instrument vu par CLIP).
    """
    if source not in SOURCES:
        raise ValueError(f"source inconnue : {source} (choix : {SOURCES})")
    blocks = []
    if "audio" in source:
        blocks.append(_unit_rows(song_normalize(np.asarray(raw["mert"], np.float32).mean(axis=1))))
        blocks.append(_unit_rows(song_normalize(np.asarray(raw["panns"], np.float32))))
    if "video" in source:
        blocks.append(_unit_rows(song_normalize(np.nan_to_num(np.asarray(raw["video_raw"], np.float32)))))
    T = min(len(b) for b in blocks)
    return _unit_rows(np.concatenate([b[:T] for b in blocks], axis=1))


def pool(x: np.ndarray, size: int) -> np.ndarray:
    """Moyenne par blocs de `size` lignes (même découpage que `semi_hmm._pool`)."""
    if size <= 1:
        return np.asarray(x, np.float32)
    starts = np.arange(0, len(x), size)
    n = np.diff(np.append(starts, len(x)))
    return np.add.reduceat(np.asarray(x, np.float32), starts, axis=0) / n[:, None]


def foote_novelty(x: np.ndarray, half: int) -> np.ndarray:
    """x (T, D) -> nouveauté (T + 1,) à chaque frontière b (b = 0 : avant le 1er pas, b = T : après le dernier).

    `half` = L, demi-largeur du noyau en pas. Les bords sont prolongés par répétition du premier / dernier pas
    (la nouveauté y tend vers 0). Normalisée par la somme des poids : 0 = rien ne change, jusqu'à ~4 au maximum.
    """
    x = _unit_rows(x)
    T, L = len(x), max(1, int(half))
    if T == 0:
        return np.zeros(1)
    xp = np.concatenate([np.repeat(x[:1], L, 0), x, np.repeat(x[-1:], L, 0)])   # indice d'origine i -> i + L
    n = len(xp)
    # diag[d][t] = <xp[t], xp[t + d]>, d = 0 .. 2L - 1 (la seule bande dont le noyau a besoin).
    diag = np.zeros((2 * L, n), np.float32)
    for d in range(2 * L):
        diag[d, : n - d] = np.einsum("ij,ij->i", xp[: n - d], xp[d:])
    g = np.exp(-0.5 * ((np.arange(L) + 0.5) / (0.5 * L)) ** 2)      # poids selon la distance à la frontière
    b = np.arange(T + 1) + L                                         # frontières, en indices de xp
    within = np.zeros(T + 1)
    cross = np.zeros(T + 1)
    for i in range(L):
        for j in range(L):
            w = g[i] * g[j]
            dd = abs(i - j)
            within += w * diag[dd, b - 1 - max(i, j)]   # gauche : pas b-1-i et b-1-j
            within += w * diag[dd, b + min(i, j)]       # droite : pas b+i et b+j
            cross += w * diag[i + j + 1, b - 1 - i]     # gauche b-1-i contre droite b+j
    return np.maximum(within - 2 * cross, 0.0) / g.sum() ** 2


def normalize_novelty(nov: np.ndarray, q: float = 99.0) -> np.ndarray:
    """Ramène la nouveauté d'une vidéo dans [0, 1] (divisée par son percentile q) : un bonus comparable d'une vidéo à
    l'autre, quelle que soit la variabilité propre du concert."""
    nov = np.asarray(nov, np.float64)
    scale = np.percentile(nov, q) if len(nov) else 0.0
    return np.clip(nov / scale, 0.0, 1.0) if scale > 1e-9 else np.zeros_like(nov)


def chain_bonus(raw: dict[str, np.ndarray], source: str, kernel_s: float, window_s: float = 0.5,
                step_s: float = 1.0) -> np.ndarray:
    """Features en cache -> nouveauté normalisée (T_pas + 1,) sur la grille du semi-HMM (pas de `step_s`).

    kernel_s : largeur totale du noyau (2 L pas), comme les 16 / 32 s du JSD.
    """
    size = max(1, int(round(step_s / window_s)))
    x = pool(novelty_features(raw, source), size)
    half = max(1, int(round(kernel_s / (2 * size * window_s))))
    return normalize_novelty(foote_novelty(x, half))
