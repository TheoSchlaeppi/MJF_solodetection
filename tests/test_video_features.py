"""Tests du vecteur de features vidéo sur des squelettes synthétiques (aucune vraie vidéo).

    .\\.venv\\python.exe tests/test_video_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from solodetection.features.video import framing  # noqa: E402
from solodetection.features.video.instruments import FAMILY_COLUMNS, MUSICIAN_LABELS, family_probs  # noqa: E402
from solodetection.features.video.video_features import FEATURE_NAMES, compute_video_features  # noqa: E402

W, H, FPS, STRIDE, N_AN = 640, 480, 25.0, 2, 50   # 50 images analysées = 100 images = 4 s = 8 fenêtres


def person(cx, cy, wrist_dx=0.0, wrist_dy=0.0, scale=1.0, profile=False):
    """Un musicien en pixels : 17 points COCO + boîte. Épaules écartées de 40*scale px
    (1 px seulement de profil : les épaules se superposent à l'écran)."""
    s = scale
    half_sh = 0.5 * s if profile else 20 * s
    k = np.zeros((17, 2))
    k[0] = (cx, cy - 30 * s)                                   # nez
    k[1], k[2] = (cx - 8 * s, cy - 36 * s), (cx + 8 * s, cy - 36 * s)  # yeux
    k[3], k[4] = (cx - 14 * s, cy - 32 * s), (cx + 14 * s, cy - 32 * s)
    k[5], k[6] = (cx - half_sh, cy), (cx + half_sh, cy)        # épaules
    k[7], k[8] = (cx - 25 * s, cy + 25 * s), (cx + 25 * s, cy + 25 * s)
    k[9] = (cx - 20 * s + wrist_dx, cy + 45 * s + wrist_dy)    # poignet gauche
    k[10] = (cx + 20 * s + wrist_dx, cy + 45 * s + wrist_dy)   # poignet droit
    k[11:] = (cx, cy + 80 * s)
    box = np.array([cx - 60 * s, cy - 60 * s, cx + 60 * s, cy + 200 * s])
    return k, box


def make_tracks(people_at, cuts=(), extra=None):
    """people_at(p, t) -> liste de (track_id, kpts_px, box_px, conf) pour l'image analysée p."""
    rows = {k: [] for k in ("frame", "time_s", "track_id", "box_xyxyn", "box_conf", "kpt_xyn", "kpt_conf", "shot")}
    frames = np.arange(N_AN) * STRIDE
    cut = np.zeros(N_AN, np.uint8)
    cut[list(cuts)] = 1
    shot_of = np.cumsum(cut)
    for p, f in enumerate(frames):
        t = f / FPS
        for tid, k, box, conf in people_at(p, t):
            rows["frame"].append(f)
            rows["time_s"].append(t)
            rows["track_id"].append(tid)
            rows["box_xyxyn"].append(box / [W, H, W, H])
            rows["box_conf"].append(conf)
            rows["kpt_xyn"].append(k / [W, H])
            rows["kpt_conf"].append(np.full(17, 0.9))
            rows["shot"].append(shot_of[p])
    tracks = {k: np.asarray(v, dtype=np.float32) for k, v in rows.items()}
    tracks["box_xyxyn"] = tracks["box_xyxyn"].reshape(-1, 4)       # formes correctes même sans personne
    tracks["kpt_xyn"] = tracks["kpt_xyn"].reshape(-1, 17, 2)
    tracks["kpt_conf"] = tracks["kpt_conf"].reshape(-1, 17)
    for k in ("frame", "track_id", "shot"):
        tracks[k] = tracks[k].astype(np.int32)
    tracks.update(frames_analyzed=frames.astype(np.int32), cut=cut, src_fps=np.float32(FPS),
                  width=np.int32(W), height=np.int32(H), n_frames=np.int32(N_AN * STRIDE))
    if extra:
        tracks.update(extra)
    return tracks


def col(X, name):
    return X[:, FEATURE_NAMES.index(name)]


def playing(t, amp=20.0, hz=1.0):
    return amp * np.sin(2 * np.pi * hz * t)


def test_shape_names_no_nan():
    X, names = compute_video_features(make_tracks(lambda p, t: [(1, *person(320, 150), 0.9)]))
    assert X.shape == (8, 24) and names == FEATURE_NAMES and len(set(names)) == 24
    assert not np.isnan(X).any()


def test_video_without_anyone():
    """Plan sur le public ou la salle pendant toute la vidéo : pas de crash, tout à 0."""
    X, _ = compute_video_features(make_tracks(lambda p, t: []))
    assert X.shape == (8, 24) and not np.isnan(X).any() and np.all(X == 0)


def test_static_vs_playing():
    Xs, _ = compute_video_features(make_tracks(lambda p, t: [(1, *person(320, 150), 0.9)]))
    Xp, _ = compute_video_features(make_tracks(lambda p, t: [(1, *person(320, 150, wrist_dx=playing(t)), 0.9)]))
    assert col(Xs, "main_wrist_speed").max() < 1e-6
    assert col(Xp, "main_wrist_speed")[1:].mean() > 0.5
    assert col(Xp, "motion_valid")[1:].min() > 0.9


def test_camera_pan_does_not_create_motion():
    """Panoramique de 150 px/s : tout le corps bouge, mais la vitesse relative ne change pas."""
    pan = lambda t: 150 * t  # noqa: E731
    Xp, _ = compute_video_features(make_tracks(lambda p, t: [(1, *person(320, 150, wrist_dx=playing(t)), 0.9)]))
    Xpan, _ = compute_video_features(make_tracks(
        lambda p, t: [(1, *person(100 + pan(t), 150, wrist_dx=playing(t)), 0.9)]))
    Xstill_pan, _ = compute_video_features(make_tracks(lambda p, t: [(1, *person(100 + pan(t), 150), 0.9)]))
    assert np.allclose(col(Xp, "main_wrist_speed"), col(Xpan, "main_wrist_speed"), atol=1e-4)
    assert col(Xstill_pan, "main_wrist_speed").max() < 1e-4  # bruit d'arrondi float32 (~2e-6)


def test_profile_musician_has_sane_speed():
    """Bug corrigé : de profil, la largeur d'épaules ~0 faisait exploser la vitesse.
    La taille du corps (torse, tête) donne maintenant la même vitesse que de face."""
    Xf, _ = compute_video_features(make_tracks(lambda p, t: [(1, *person(320, 150, wrist_dx=playing(t)), 0.9)]))
    Xp, _ = compute_video_features(make_tracks(
        lambda p, t: [(1, *person(320, 150, wrist_dx=playing(t), profile=True), 0.9)]))
    assert np.allclose(col(Xf, "main_wrist_speed"), col(Xp, "main_wrist_speed"), rtol=1e-3)
    assert col(Xp, "main_wrist_speed").max() < 5


def test_tiny_person_gets_no_speed():
    """Personne minuscule (taille < 2 % de l'image) : points trop imprécis, pas de vitesse."""
    X, _ = compute_video_features(make_tracks(
        lambda p, t: [(1, *person(320, 150, wrist_dx=playing(t, amp=2), scale=0.1), 0.9)]))
    assert col(X, "motion_valid").max() == 0 and col(X, "main_wrist_speed").max() == 0


def test_no_speed_across_cut():
    """Au cut, même ID mais nouvelle personne (poignets ailleurs) : pas de faux pic de vitesse."""
    def people(p, t):
        dy = 0.0 if p < 25 else -60.0  # saut énorme de la position relative des poignets
        return [(1, *person(320, 150, wrist_dy=dy), 0.9)]
    Xcut, _ = compute_video_features(make_tracks(people, cuts=[25]))
    Xnocut, _ = compute_video_features(make_tracks(people))
    w = int((25 * STRIDE / FPS) // 0.5)  # fenêtre du cut
    assert col(Xcut, "cut_in_window")[w] == 1 and col(Xcut, "cut_in_window").sum() == 1
    assert col(Xcut, "main_wrist_speed").max() < 1e-6
    assert col(Xnocut, "main_wrist_speed")[w] > 1.0       # sans gestion du cut, faux pic
    assert col(Xcut, "main_id_stable")[w] < 1.0


def test_audience_head_is_not_main_person():
    def people(p, t):
        musician = (1, *person(320, 120), 0.9)
        k, _ = person(320, 450, scale=3)
        head_box = np.array([100, 0.7 * H, 600, H])          # énorme, collée au bord bas
        return [musician, (2, k, head_box, 0.95)]
    X, _ = compute_video_features(make_tracks(people))
    assert np.allclose(col(X, "n_persons"), 1.0)
    musician_area = (120 * 260) / (W * H)
    assert np.allclose(col(X, "main_area"), musician_area, rtol=1e-3)


def test_zoom_in_is_positive_and_track_age_capped():
    X, _ = compute_video_features(make_tracks(lambda p, t: [(1, *person(320, 150, scale=1 + 0.2 * t), 0.9)]))
    assert col(X, "zoom_rate")[1:].min() > 0
    assert col(X, "main_track_age").max() <= 5.0
    assert col(X, "main_id_stable")[1:].min() == 1.0


def test_dominance_and_motion_share():
    def people(p, t):
        return [(1, *person(200, 150, wrist_dx=playing(t)), 0.9), (2, *person(450, 150, scale=0.5), 0.9)]
    X, _ = compute_video_features(make_tracks(people))
    assert np.allclose(col(X, "n_persons"), 2.0)
    assert 0.7 < col(X, "main_dominance").mean() < 0.9      # 1 / (1 + 0.25)
    assert col(X, "motion_share_top")[1:].min() > 0.99       # seul le musicien 1 bouge


def test_hands_near_face_for_wind_players():
    X, _ = compute_video_features(make_tracks(lambda p, t: [(1, *person(320, 150, wrist_dy=-75), 0.9)]))
    assert np.allclose(col(X, "main_hands_near_face"), 1.0)
    assert np.allclose(col(X, "main_wrists_raised"), 1.0)


def test_instrument_features():
    labels = list(MUSICIAN_LABELS)
    probs = np.full(len(labels), 0.01)
    probs[labels.index("saxophone")] = 1 - 0.01 * (len(labels) - 1)
    extra = {
        "inst_frame": (np.arange(0, N_AN, 5) * STRIDE).astype(np.int32),
        "inst_track_id": np.ones(N_AN // 5, np.int32),
        "inst_shot": np.zeros(N_AN // 5, np.int32),
        "inst_probs": np.tile(probs, (N_AN // 5, 1)).astype(np.float32),
        "inst_labels": np.asarray(labels),
    }
    X, _ = compute_video_features(make_tracks(lambda p, t: [(1, *person(320, 150), 0.9)], extra=extra))
    assert col(X, "inst_saxophone").max() > 0.8
    assert col(X, "main_person_has_inst").max() > 0.95
    fp = family_probs(probs, labels)
    assert fp.shape == (1 + len(FAMILY_COLUMNS),) and fp[1:].sum() <= fp[0] + 1e-9


def test_histogram_cut_detection():
    a = np.zeros((90, 160, 3), np.uint8)
    a[:, :, 2] = 200                                            # rouge
    b = np.zeros((90, 160, 3), np.uint8)
    b[:, :, 0] = 200                                            # bleu
    ha, hb = framing.frame_histogram(a), framing.frame_histogram(b)
    assert framing.histogram_distance(ha, ha) < 0.05
    assert framing.histogram_distance(ha, hb) > framing.CUT_THRESHOLD


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"OK    {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests OK")
    sys.exit(1 if failed else 0)
