"""Pilote « qui joue ? » : sans vraie vidéo ni CLIP (vidéo synthétique, encodeur factice)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from solodetection.features.video.identity import embed_samples, plan_samples, segment_separation  # noqa: E402


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tracks(n_frames=40, fps=10.0):
    """Une image sur deux analysée ; 2 personnes par image (grande à gauche, petite à droite) ;
    images 20-23 : personne principale minuscule ; images 30-33 : aucune détection."""
    frame, box, conf, kc, shot = [], [], [], [], []
    for f in range(0, n_frames, 2):
        if 30 <= f < 34:
            continue
        big = [0.05, 0.1, 0.45, 0.9] if not 20 <= f < 24 else [0.05, 0.1, 0.1, 0.15]
        for b in (big, [0.6, 0.5, 0.65, 0.55]):
            frame.append(f); box.append(b); conf.append(0.9); kc.append(np.ones(17)); shot.append(f // 20)
    return {"src_fps": fps, "frames_analyzed": np.arange(0, n_frames, 2), "frame": np.array(frame),
            "box_xyxyn": np.array(box, np.float32), "box_conf": np.array(conf, np.float32),
            "kpt_conf": np.array(kc, np.float32), "shot": np.array(shot)}


def test_plan_samples_picks_main_person_and_skips_tiny_or_empty():
    plan = plan_samples(_tracks(), every_s=0.4)                   # 4 images à 10 fps
    assert plan["frame"].tolist() == [0, 4, 8, 12, 16, 24, 28, 36]   # 20 : minuscule, 32 : vide
    np.testing.assert_allclose(plan["time_s"], plan["frame"] / 10.0)
    np.testing.assert_allclose(plan["box_xyxyn"][0], [0.05, 0.1, 0.45, 0.9])   # la grande boîte
    assert plan["shot"].tolist() == [0, 0, 0, 0, 0, 1, 1, 1]
    empty = plan_samples({**_tracks(), "frames_analyzed": np.array([], np.int64)})
    assert all(len(v) == 0 for v in empty.values()) and empty["box_xyxyn"].shape == (0, 4)


def test_embed_samples_reads_requested_frames(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "synthetic.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for f in range(20):                                           # intensité = 10 * numéro d'image
        w.write(np.full((48, 64, 3), 10 * f, np.uint8))
    w.release()
    plan = {"frame": np.array([3, 7, 15]), "box_xyxyn": np.array([[0.25, 0.25, 0.75, 0.75]] * 3, np.float32)}
    seen = []

    def fake_embed(crops):
        seen.extend(c.shape for c in crops)
        return np.array([[c.mean(), 1.0] for c in crops], np.float32)

    keep, E = embed_samples(path, plan, fake_embed, batch=2)
    assert keep.tolist() == [0, 1, 2] and E.dtype == np.float16 and E.shape == (3, 2)
    np.testing.assert_allclose(E[:, 0], [30, 70, 150], atol=6)    # les bonnes images (JPEG ≈)
    assert all(s[0] > 24 and s[1] > 32 for s in seen)             # boîte + marge


def test_segment_separation_tells_people_apart():
    rng = np.random.default_rng(0)
    t = np.arange(0, 40, 0.5)
    a, b = rng.normal(size=8), rng.normal(size=8)

    def emb(centers):
        E = np.array([c + 0.3 * rng.normal(size=8) for c in centers])
        return E / np.linalg.norm(E, axis=1, keepdims=True)

    diff = segment_separation(t, emb([a if x < 20 else b for x in t]), (0, 20), (20, 40))
    same = segment_separation(t, emb([a for _ in t]), (0, 20), (20, 40))
    assert diff["acc"] > 0.95 and diff["across"] < min(diff["within1"], diff["within2"])
    assert same["acc"] < 0.75 and abs(same["across"] - same["within1"]) < 0.05
    assert diff["n1"] == diff["n2"] == 40
    assert segment_separation(t, emb([a for _ in t]), (0, 1), (20, 40)) is None   # trop peu d'images


def test_report_pairs_and_pilot_videos():
    rep = _script("pilot_identity_report")
    gt = [(0, 30, 1), (35, 50, 1), (52, 60, 2), (200, 210, 2)]
    pairs = rep.segment_pairs(gt)
    assert ("PAIRE", (0, 30), (35, 50)) in pairs
    assert ("AUTRE INSTR", (35, 50), (52, 60)) in pairs
    assert ("MOITIÉS", (0, 15.0), (15.0, 30)) in pairs
    assert not any(p[1] == (52, 60) and p[2] == (200, 210) for p in pairs)     # écart > 20 s
    assert sum(p[0] == "MOITIÉS" for p in pairs) == 1                          # seul le solo >= 20 s

    names = _script("pilot_person_embeddings").pilot_videos()
    assert len(names) == 11 and len(set(names)) == 11     # = outputs/analyses/enchaines_meme_instrument.csv
