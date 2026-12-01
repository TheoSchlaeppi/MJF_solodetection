"""Vitesse des poignets normalisée par la taille du corps.

Toutes les mesures sont RELATIVES AU CORPS : position du poignet moins le milieu des épaules,
divisée par la taille de la personne, exprimée en « largeurs d'épaules ». Cette taille est le
MAX de trois estimations, car la largeur des épaules seule s'effondre quand le musicien est de
profil (épaules superposées à l'écran -> division par ~0 -> vitesses absurdes) :
  - largeur des épaules ;
  - longueur du torse (épaules -> hanches) x TORSO_TO_SW, insensible au profil ;
  - hauteur de la tête (nez -> épaules) x HEAD_TO_SW, utile en gros plan (hanches hors cadre).
Une personne trop petite à l'écran (taille < MIN_SCALE_FRAC de la largeur de l'image) n'a pas
de vitesse : ses points-clés sont trop imprécis. Conséquences :
  - un panoramique ou un zoom de caméra déplace tout le corps -> vitesse relative ~ 0 ;
  - gros plan ou plan large -> même échelle (« largeurs d'épaules ») ;
  - un musicien qui marche sur scène sans jouer -> vitesse relative ~ 0.
Les vitesses ne sont calculées qu'entre images CONSÉCUTIVES d'une même piste dans un même
plan (jamais à travers un cut), après un léger lissage (moyenne glissante sur 3 images) qui
réduit le tremblement des points-clés.
"""

from __future__ import annotations

import numpy as np

from .framing import KPT_CONF

NOSE, L_EYE, R_EYE = 0, 1, 2
L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
ARM_KPTS = slice(5, 11)  # épaules, coudes, poignets

# Proportions moyennes d'un adulte (largeur d'épaules ~0,4 m, torse ~0,5 m, nez-épaules ~0,25 m).
TORSO_TO_SW = 0.8
HEAD_TO_SW = 1.6
MIN_SCALE_FRAC = 0.02   # taille minimale (fraction de la largeur de l'image) pour calculer une vitesse

MOVING_SPEED = 1.0      # au-dessus (largeurs d'épaules / s), une personne « bouge nettement »
NEAR_FACE_DIST = 0.6    # poignet à moins de 0.6 largeur d'épaules du visage = main au visage


def body_scale(xy: np.ndarray, c: np.ndarray, width: float) -> np.ndarray:
    """Taille de chaque personne en pixels, en équivalent « largeur d'épaules » (NaN si inconnue).

    xy : (N, 17, 2) points en pixels ; c : (N, 17) confiances ; width : largeur de l'image.
    """
    sh_ok = (c[:, L_SHOULDER] >= KPT_CONF) & (c[:, R_SHOULDER] >= KPT_CONF)
    sh_c = (xy[:, L_SHOULDER] + xy[:, R_SHOULDER]) / 2
    sh_w = np.linalg.norm(xy[:, L_SHOULDER] - xy[:, R_SHOULDER], axis=-1)

    hips_ok = (c[:, L_HIP] >= KPT_CONF) & (c[:, R_HIP] >= KPT_CONF)
    torso = np.linalg.norm(sh_c - (xy[:, L_HIP] + xy[:, R_HIP]) / 2, axis=-1)

    eyes_ok = (c[:, L_EYE] >= KPT_CONF) & (c[:, R_EYE] >= KPT_CONF)
    nose_ok = c[:, NOSE] >= KPT_CONF
    head_pt = np.where(nose_ok[:, None], xy[:, NOSE], (xy[:, L_EYE] + xy[:, R_EYE]) / 2)
    head = np.linalg.norm(sh_c - head_pt, axis=-1)

    estimates = np.stack([
        sh_w,
        np.where(hips_ok, TORSO_TO_SW * torso, 0.0),
        np.where(nose_ok | eyes_ok, HEAD_TO_SW * head, 0.0),
    ], axis=1)
    scale = estimates.max(axis=1)
    ok = sh_ok & (scale >= MIN_SCALE_FRAC * width)
    return np.where(ok, scale, np.nan)


def _nanmean(a: np.ndarray, axis: int) -> np.ndarray:
    """Moyenne en ignorant les NaN, NaN si tout est NaN (sans avertissement numpy)."""
    ok = ~np.isnan(a)
    n = ok.sum(axis=axis)
    s = np.where(ok, a, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def _smooth3(x: np.ndarray) -> np.ndarray:
    """Moyenne glissante centrée sur 3 éléments le long de l'axe 0, en ignorant les NaN."""
    pad = np.full((1,) + x.shape[1:], np.nan)
    stacked = np.stack([np.concatenate([pad, x[:-1]]), x, np.concatenate([x[1:], pad])])
    out = _nanmean(stacked, axis=0)
    out[np.isnan(x)] = np.nan  # ne pas inventer de point là où il n'était pas visible
    return out


def track_keys(tracks: dict) -> np.ndarray:
    """Identifiant unique de piste = (plan, ID). Pistes non confirmées (-1) : une clé par ligne."""
    tid = tracks["track_id"].astype(np.int64)
    shot = tracks["shot"].astype(np.int64) if "shot" in tracks else np.zeros_like(tid)
    key = shot * 1_000_000 + tid
    unconfirmed = tid < 0
    key[unconfirmed] = -(np.flatnonzero(unconfirmed) + 1)
    return key


def per_detection_kinematics(tracks: dict, pos: np.ndarray) -> dict[str, np.ndarray]:
    """Mesures par détection (une ligne = une personne sur une image).

    pos : position de chaque détection dans tracks["frames_analyzed"] (0, 1, 2, ...).
    Renvoie (N,) : wrist_speed, wrist_asym, wrists_raised, hands_near_face, arm_conf, track_start.
    """
    W, H = float(tracks["width"]), float(tracks["height"])
    xy = tracks["kpt_xyn"].astype(np.float64) * np.array([W, H])  # en pixels : x et y à la même échelle
    c = tracks["kpt_conf"].astype(np.float64)
    t = tracks["time_s"].astype(np.float64)
    n = len(t)
    key = track_keys(tracks)

    sh_c = (xy[:, L_SHOULDER] + xy[:, R_SHOULDER]) / 2
    scale = body_scale(xy, c, W)          # NaN si épaules invisibles ou personne trop petite
    sh_ok = ~np.isnan(scale)

    # Poignets relatifs au corps (N, 2 mains, 2 coords), NaN si invisibles.
    rel = (xy[:, [L_WRIST, R_WRIST]] - sh_c[:, None, :]) / scale[:, None, None]
    wrist_ok = (c[:, [L_WRIST, R_WRIST]] >= KPT_CONF) & sh_ok[:, None]
    rel[~wrist_ok] = np.nan

    # Poignets au-dessus des épaules (y de l'image vers le bas -> y relatif < 0).
    raised = np.where(wrist_ok, (rel[..., 1] < 0).astype(np.float64), np.nan)
    wrists_raised = _nanmean(raised, axis=1)

    # Main près du visage (nez, sinon milieu des yeux).
    eyes_ok = (c[:, L_EYE] >= KPT_CONF) & (c[:, R_EYE] >= KPT_CONF)
    face = np.where((c[:, NOSE] >= KPT_CONF)[:, None], xy[:, NOSE], (xy[:, L_EYE] + xy[:, R_EYE]) / 2)
    face_ok = ((c[:, NOSE] >= KPT_CONF) | eyes_ok) & sh_ok
    face_rel = (face - sh_c) / scale[:, None]
    dist = np.linalg.norm(rel - face_rel[:, None, :], axis=-1)  # (N, 2), NaN si poignet invisible
    any_wrist = wrist_ok.any(axis=1)
    near = np.where(np.isnan(dist), np.inf, dist).min(axis=1) < NEAR_FACE_DIST
    hands_near_face = np.where(face_ok & any_wrist, near.astype(np.float64), np.nan)

    arm_conf = c[:, ARM_KPTS].mean(axis=1)

    # Vitesses : piste par piste, segment par segment (images analysées consécutives).
    speed_lr = np.full((n, 2), np.nan)
    track_start = t.copy()
    order = np.lexsort((pos, key))
    k_sorted = key[order]
    splits = np.flatnonzero(np.diff(k_sorted)) + 1
    for idx in np.split(order, splits):
        if len(idx) == 0 or key[idx[0]] < 0:
            continue  # piste non confirmée : une seule ligne, pas de vitesse
        track_start[idx] = t[idx].min()
        seg_splits = np.flatnonzero(np.diff(pos[idx]) != 1) + 1
        for s in np.split(idx, seg_splits):
            if len(s) < 2:
                continue
            r = _smooth3(rel[s])
            d = np.linalg.norm(np.diff(r, axis=0), axis=-1)  # (L-1, 2)
            dt = np.diff(t[s])[:, None]
            with np.errstate(invalid="ignore", divide="ignore"):
                speed_lr[s[1:]] = np.where(dt > 0, d / dt, np.nan)

    wrist_speed = _nanmean(speed_lr, axis=1)
    wrist_asym = np.abs(speed_lr[:, 0] - speed_lr[:, 1])  # NaN si une main manque

    return {
        "wrist_speed": wrist_speed,
        "wrist_asym": wrist_asym,
        "wrists_raised": wrists_raised,
        "hands_near_face": hands_near_face,
        "arm_conf": arm_conf,
        "track_start": track_start,
    }
