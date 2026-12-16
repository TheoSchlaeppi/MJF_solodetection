"""Relative area of bounding boxes and detection of camera cuts.

- Choice of the "main person" (the one the camera puts forward).
- Cut detection by colour histogram difference between analysed frames.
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
    """Normalized area (fraction of the image) of boxes (..., 4)."""
    w = np.clip(box_xyxyn[..., 2] - box_xyxyn[..., 0], 0, 1)
    h = np.clip(box_xyxyn[..., 3] - box_xyxyn[..., 1], 0, 1)
    return w * h


def valid_persons(box_xyxyn: np.ndarray, box_conf: np.ndarray) -> np.ndarray:
    """People to take into account: confident enough, and not an audience head at the bottom of the image.

    Audience in the foreground = box that starts in the bottom 40 % AND touches the bottom edge.
    """
    box_xyxyn = np.asarray(box_xyxyn).reshape(-1, 4)
    audience = (box_xyxyn[:, 1] > 0.6) & (box_xyxyn[:, 3] > 0.97)
    return (np.asarray(box_conf).reshape(-1) >= COUNT_CONF) & ~audience


def select_main(box_xyxyn: np.ndarray, box_conf: np.ndarray, kpt_conf: np.ndarray) -> int:
    """Index of the main person in a frame, or -1.

    = the largest box among the valid people whose two shoulders are visible
    (otherwise, the largest among the valid ones). Visible shoulders rule out body fragments
    and cropped boxes.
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
    """Hue × saturation histogram of a downscaled frame (fast, not very sensitive to noise)."""
    import cv2

    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def histogram_distance(h1: np.ndarray, h2: np.ndarray) -> float:
    import cv2

    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))
