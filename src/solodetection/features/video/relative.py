"""Instrument vu à l'image, en RELATIF : qui apparaît plus que d'habitude, et plus qu'il y a 30 s.

Constat (scripts/diagnose_video.py, 76 vidéos de dev) : pendant un solo, l'instrument du soliste est plus visible à
l'image (personne principale, CLIP) qu'en dehors dans 88 % des solos, et nettement plus que dans les 30 s d'avant dans
71 % des cas — et même dans 14 des 18 solos que le modèle n'entend pas du tout. Mais en valeur ABSOLUE, « guitare à
0,5 » ne dit rien : dans certaines vidéos le guitariste est à l'écran tout le temps. Le signal utile est relatif.

Pour chaque fenêtre de 0,5 s et chacune des 6 familles vues à l'image (saxophone, cuivres, guitare, basse, claviers,
batterie), à partir des colonnes inst_* des 24 features vidéo brutes :
    centré  = actuel - moyenne de la vidéo        (plus visible que d'habitude dans CETTE vidéo)
    hausse  = actuel - moyenne des 30 s d'avant   (vient d'apparaître : souvent l'entrée d'un soliste)
avec « actuel » = moyenne sur ±2 s (les probabilités CLIP sont bruitées d'une image à l'autre). Les fenêtres où CLIP
n'a vu personne (somme des inst_* <= 0,05) sont ignorées dans les moyennes ; sans observation, la valeur est 0.
Aucune statistique du train : marche aussi pour une nouvelle vidéo, entière.
"""

from __future__ import annotations

import numpy as np

VIDEO_FAMILIES = ("saxophone", "cuivres", "guitare", "basse", "claviers", "batterie")
REL_FEATURES = [f"inst_{f}_centre" for f in VIDEO_FAMILIES] + [f"inst_{f}_hausse" for f in VIDEO_FAMILIES]
SEEN_MIN = 0.05


def _window_mean(cs: np.ndarray, cn: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Moyenne des fenêtres vues dans [lo, hi) (sommes cumulées cs (T+1, K), cn (T+1,)) ; NaN si aucune."""
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n[:, None] > 0, (cs[hi] - cs[lo]) / n[:, None], np.nan)


def video_relative(X: np.ndarray, names: list[str], window_s: float = 0.5, smooth_s: float = 2.0,
                   before_s: float = 30.0, min_before: int = 10) -> np.ndarray:
    """X (T, 24) features vidéo brutes, names leurs noms -> (T, 12) float32 : 6 « centré » puis 6 « hausse »."""
    col = {n: i for i, n in enumerate(names)}
    P = np.asarray(X, dtype=np.float64)[:, [col[f"inst_{f}"] for f in VIDEO_FAMILIES]]
    T, K = P.shape
    out = np.zeros((T, 2 * K), np.float32)
    seen = P.sum(1) > SEEN_MIN
    if T == 0 or not seen.any():
        return out
    cs = np.vstack([np.zeros(K), np.cumsum(np.where(seen[:, None], P, 0.0), axis=0)])
    cn = np.concatenate([[0], np.cumsum(seen)])
    k = np.arange(T)
    h = int(round(smooth_s / window_s))
    cur = _window_mean(cs, cn, np.maximum(k - h, 0), np.minimum(k + h + 1, T))
    video_mean = P[seen].mean(0)
    b = int(round(before_s / window_s))
    lo, hi = np.maximum(k - h - b, 0), np.maximum(k - h, 0)   # les 30 s qui précèdent la fenêtre « actuelle »
    before = _window_mean(cs, cn, lo, hi)
    few = (cn[hi] - cn[lo]) < min_before                        # début de vidéo : trop peu d'images avant
    before[few] = video_mean
    out[:, :K] = np.nan_to_num(cur - video_mean)
    out[:, K:] = np.nan_to_num(cur - before)
    return out
