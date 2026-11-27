"""Aire relative des boîtes englobantes et détection des coupures caméra.

- Choix de la « personne principale » (celle que la caméra met en avant).
- Détection des cuts par différence d'histogrammes de couleur entre images analysées.
"""

from __future__ import annotations

import numpy as np

# Seuil pour COMPTER une personne / la choisir comme principale. Plus haut que le seuil de
# suivi (0.1) : les détections 0.1-0.25 servent seulement à prolonger les pistes.
COUNT_CONF = 0.25
# Confiance minimale d'un point-clé pour l'utiliser.
KPT_CONF = 0.3
L_SHOULDER, R_SHOULDER = 5, 6

# Cut : distance de Bhattacharyya entre histogrammes HSV de deux images analysées successives.
# 0 = images identiques, 1 = complètement différentes. La valeur brute est sauvegardée,
# on peut donc changer le seuil plus tard sans relancer YOLO (sauf le reset du tracker).
CUT_THRESHOLD = 0.5


def box_area(box_xyxyn: np.ndarray) -> np.ndarray:
    """Aire normalisée (fraction de l'image) de boîtes (..., 4)."""
    w = np.clip(box_xyxyn[..., 2] - box_xyxyn[..., 0], 0, 1)
    h = np.clip(box_xyxyn[..., 3] - box_xyxyn[..., 1], 0, 1)
    return w * h


def valid_persons(box_xyxyn: np.ndarray, box_conf: np.ndarray) -> np.ndarray:
    """Personnes à prendre en compte : assez sûres, et pas une tête du public en bas de l'image.

    Public au premier plan = boîte qui commence dans les 40 % du bas ET touche le bord bas.
    """
    box_xyxyn = np.asarray(box_xyxyn).reshape(-1, 4)
    audience = (box_xyxyn[:, 1] > 0.6) & (box_xyxyn[:, 3] > 0.97)
    return (np.asarray(box_conf).reshape(-1) >= COUNT_CONF) & ~audience


def select_main(box_xyxyn: np.ndarray, box_conf: np.ndarray, kpt_conf: np.ndarray) -> int:
    """Indice de la personne principale sur une image, ou -1.

    = la plus grande boîte parmi les personnes valides dont les deux épaules sont visibles
    (sinon, la plus grande parmi les valides). Les épaules visibles écartent les fragments
    de corps et les boîtes coupées.
    """
    valid = valid_persons(box_xyxyn, box_conf)
    if not valid.any():
        return -1
    kpt_conf = np.asarray(kpt_conf).reshape(len(valid), -1)
    shoulders = (kpt_conf[:, L_SHOULDER] >= KPT_CONF) & (kpt_conf[:, R_SHOULDER] >= KPT_CONF)
    cand = valid & shoulders
    if not cand.any():
        cand = valid
    idx = np.flatnonzero(cand)
    return int(idx[np.argmax(box_area(np.asarray(box_xyxyn).reshape(-1, 4)[idx]))])


def frame_histogram(frame_bgr: np.ndarray) -> np.ndarray:
    """Histogramme teinte × saturation d'une image réduite (rapide, peu sensible au bruit)."""
    import cv2

    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def histogram_distance(h1: np.ndarray, h2: np.ndarray) -> float:
    import cv2

    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))
