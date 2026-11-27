"""Vecteur de features vidéo par fenêtre de 0,5 s, à partir des squelettes suivis.

Entrée : le dictionnaire produit par pose_tracking.track_video (fichier features/pose/*.npz).
Sortie : X de forme (nombre de fenêtres, 24), une ligne toutes les 0,5 s, + les noms des colonnes.

Pas de normalisation ici : les valeurs sont brutes (fractions, vitesses en largeurs
d'épaules par seconde, secondes...). Une valeur absente (personne à l'écran, pas de vitesse
calculable...) vaut 0 ; person_present / motion_valid disent au modèle quand c'est le cas.

Calcul en deux temps :
  1. une valeur par image analysée (~10 par seconde) ;
  2. une valeur par fenêtre de 0,5 s = moyenne des images de la fenêtre (max pour les cuts).
"""

from __future__ import annotations

import numpy as np

from .. import windowing
from .framing import box_area, select_main, valid_persons
from .instruments import FAMILY_COLUMNS, family_probs
from .kinematics import MOVING_SPEED, per_detection_kinematics, track_keys

FRAMING_FEATURES = [
    "person_present",     # part des images avec au moins une personne
    "n_persons",          # nombre moyen de personnes
    "main_area",          # taille de la personne principale (fraction de l'image)
    "main_dominance",     # aire principale / aire de toutes les personnes
    "cut_in_window",      # 1 si un cut dans la fenêtre
    "zoom_rate",          # variation de log(main_area) par seconde (zoom avant > 0)
    "main_id_stable",     # la personne principale reste la même d'une image à l'autre
]
KINEMATICS_FEATURES = [
    "main_wrist_speed",       # vitesse des poignets de la personne principale
    "motion_share_top",       # part du mouvement faite par la personne la plus active
    "wrist_speed_max",        # vitesse des poignets de la personne qui bouge le plus
    "main_wrists_raised",     # part des poignets au-dessus des épaules
    "n_moving_persons",       # personnes dont les poignets bougent nettement
    "main_hands_near_face",   # main(s) près du visage (vents)
    "main_wrist_asym",        # |vitesse main gauche - main droite|
]
RELIABILITY_FEATURES = [
    "main_kpt_conf",      # confiance moyenne des points des bras
    "motion_valid",       # part des images où la vitesse a pu être calculée
    "main_track_age",     # depuis combien de temps la personne principale est suivie (max 5 s)
]
INSTRUMENT_FEATURES = ["main_person_has_inst"] + [f"inst_{f}" for f in FAMILY_COLUMNS]
FEATURE_NAMES = FRAMING_FEATURES + KINEMATICS_FEATURES + RELIABILITY_FEATURES + INSTRUMENT_FEATURES

MAX_TRACK_AGE_S = 5.0
MAX_ZOOM_RATE = 5.0
NO_MAIN = np.iinfo(np.int64).min


def video_duration_s(tracks: dict) -> float:
    fps = float(tracks["src_fps"])
    n_frames = int(tracks["n_frames"])
    if n_frames <= 0 and len(tracks["frames_analyzed"]):
        n_frames = int(tracks["frames_analyzed"][-1]) + 1
    return n_frames / fps


def n_windows(tracks: dict, window_s: float = 0.5) -> int:
    """Même grille que l'audio (features/windowing.py) : la fenêtre k couvre [k*w, (k+1)*w)."""
    return windowing.n_windows(video_duration_s(tracks), window_s)


def _window_mean(values: np.ndarray, win: np.ndarray, T: int) -> np.ndarray:
    """Moyenne par fenêtre en ignorant les NaN ; 0 si la fenêtre n'a aucune valeur."""
    ok = ~np.isnan(values)
    s = np.bincount(win[ok], weights=values[ok], minlength=T)
    n = np.bincount(win[ok], minlength=T)
    return np.where(n > 0, s / np.maximum(n, 1), 0.0)


def _window_max(values: np.ndarray, win: np.ndarray, T: int) -> np.ndarray:
    out = np.zeros(T)
    ok = ~np.isnan(values)
    np.maximum.at(out, win[ok], values[ok])
    return out


def compute_video_features(tracks: dict, window_s: float = 0.5) -> tuple[np.ndarray, list[str]]:
    """Squelettes suivis -> (X (T, 24) float32, noms des colonnes)."""
    fps = float(tracks["src_fps"])
    frames = tracks["frames_analyzed"].astype(np.int64)
    F = len(frames)
    T = n_windows(tracks, window_s)
    t_frame = frames / fps
    win = np.minimum((t_frame // window_s).astype(np.int64), T - 1)
    cut = tracks["cut"].astype(bool) if "cut" in tracks else np.zeros(F, bool)

    box = tracks["box_xyxyn"].astype(np.float64)
    conf = tracks["box_conf"].astype(np.float64)
    kconf = tracks["kpt_conf"].astype(np.float64)
    t_det = tracks["time_s"].astype(np.float64)
    pos = np.searchsorted(frames, tracks["frame"].astype(np.int64))  # image de chaque détection
    key = track_keys(tracks)
    kin = per_detection_kinematics(tracks, pos)

    # --- 1. Une valeur par image analysée ----------------------------------------------
    nan = np.full(F, np.nan)
    present, n_persons = np.zeros(F), np.zeros(F)
    main_area, dominance = np.zeros(F), np.zeros(F)
    main_speed, share, speed_max, raised = nan.copy(), nan.copy(), nan.copy(), nan.copy()
    n_moving, near_face, asym = nan.copy(), nan.copy(), nan.copy()
    arm_conf, motion_ok, track_age = nan.copy(), np.zeros(F), nan.copy()
    main_key = np.full(F, NO_MAIN, np.int64)

    order = np.argsort(pos, kind="stable")
    bounds = np.searchsorted(pos[order], np.arange(F + 1))
    for p in range(F):
        idx = order[bounds[p]:bounds[p + 1]]
        if len(idx) == 0:
            continue
        valid = valid_persons(box[idx], conf[idx])
        vidx = idx[valid]
        present[p] = float(len(vidx) > 0)
        n_persons[p] = len(vidx)

        s = kin["wrist_speed"][vidx]
        s = s[~np.isnan(s)]
        if s.size:
            speed_max[p] = s.max()
            share[p] = s.max() / s.sum() if s.sum() > 0 else np.nan
            n_moving[p] = float((s > MOVING_SPEED).sum())

        m_local = select_main(box[idx], conf[idx], kconf[idx])
        if m_local < 0:
            continue
        m = idx[m_local]
        main_key[p] = key[m]
        main_area[p] = box_area(box[m])
        total = box_area(box[vidx]).sum()
        dominance[p] = main_area[p] / total if total > 0 else 0.0
        main_speed[p] = kin["wrist_speed"][m]
        motion_ok[p] = float(not np.isnan(main_speed[p]))
        raised[p] = kin["wrists_raised"][m]
        near_face[p] = kin["hands_near_face"][m]
        asym[p] = kin["wrist_asym"][m]
        arm_conf[p] = kin["arm_conf"][m]
        track_age[p] = min(t_det[m] - kin["track_start"][m], MAX_TRACK_AGE_S)

    # Zoom et stabilité : comparaison avec l'image analysée précédente (même plan).
    zoom, stable = nan.copy(), nan.copy()
    for p in range(1, F):
        if main_key[p] == NO_MAIN:
            stable[p] = 0.0
            continue
        same = main_key[p] == main_key[p - 1] and not cut[p]
        stable[p] = float(same)
        if same and main_area[p] > 0 and main_area[p - 1] > 0:
            dt = t_frame[p] - t_frame[p - 1]
            zoom[p] = np.clip((np.log(main_area[p]) - np.log(main_area[p - 1])) / dt,
                              -MAX_ZOOM_RATE, MAX_ZOOM_RATE)

    # Instruments : probas CLIP de la personne principale, sur les images où elle a été classée.
    inst = np.full((F, len(INSTRUMENT_FEATURES)), np.nan)
    if "inst_probs" in tracks and len(tracks["inst_frame"]):
        labels = [str(x) for x in tracks["inst_labels"]]
        ipos = np.searchsorted(frames, tracks["inst_frame"].astype(np.int64))
        ikey = tracks["inst_shot"].astype(np.int64) * 1_000_000 + tracks["inst_track_id"].astype(np.int64)
        for p, k, probs in zip(ipos, ikey, tracks["inst_probs"]):
            if p < F and main_key[p] == k:
                inst[p] = family_probs(probs, labels)

    # --- 2. Une valeur par fenêtre de 0,5 s ----------------------------------------------
    cols = {
        "person_present": _window_mean(present, win, T),
        "n_persons": _window_mean(n_persons, win, T),
        "main_area": _window_mean(main_area, win, T),
        "main_dominance": _window_mean(dominance, win, T),
        "cut_in_window": _window_max(cut.astype(np.float64), win, T),
        "zoom_rate": _window_mean(zoom, win, T),
        "main_id_stable": _window_mean(stable, win, T),
        "main_wrist_speed": _window_mean(main_speed, win, T),
        "motion_share_top": _window_mean(share, win, T),
        "wrist_speed_max": _window_mean(speed_max, win, T),
        "main_wrists_raised": _window_mean(raised, win, T),
        "n_moving_persons": _window_mean(n_moving, win, T),
        "main_hands_near_face": _window_mean(near_face, win, T),
        "main_wrist_asym": _window_mean(asym, win, T),
        "main_kpt_conf": _window_mean(arm_conf, win, T),
        "motion_valid": _window_mean(motion_ok, win, T),
        "main_track_age": _window_mean(track_age, win, T),
    }
    for j, name in enumerate(INSTRUMENT_FEATURES):
        cols[name] = _window_mean(inst[:, j], win, T)

    X = np.stack([cols[n] for n in FEATURE_NAMES], axis=1).astype(np.float32)
    return X, list(FEATURE_NAMES)


def video_metadata(tracks: dict, names: list[str], window_s: float) -> dict:
    """Métadonnées JSON enregistrées avec X (même convention que les extracteurs audio)."""
    return {
        "extractor": "video",
        "feature_names": list(names),
        "window_s": float(window_s),
        "duration_s": video_duration_s(tracks),
        "has_instruments": bool("inst_probs" in tracks),
        "pose_model": str(tracks.get("model", "")),
        "tracker": str(tracks.get("tracker", "")),
        "src_fps": float(tracks["src_fps"]),
        "stride": int(tracks.get("stride", 1)),
        "cut_threshold": float(tracks.get("cut_threshold", np.nan)),
    }
