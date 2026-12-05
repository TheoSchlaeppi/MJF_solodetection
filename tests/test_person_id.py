"""Identités visage + corps et modalité pid : sans vraie vidéo, sans ArcFace ni DINOv2 (encodeurs factices)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from solodetection.data.annotations import Recording, Solo  # noqa: E402
from solodetection.data.instruments import FAMILIES  # noqa: E402
from solodetection.features.video.person_id import (  # noqa: E402
    WINDOW_FEATURES, cluster_identities, dominant_identity, extract_person_vectors, square_pad, window_features)
from solodetection.models.fusion import SoloDetector  # noqa: E402


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _two_people(rng, n_a=40, n_b=40, face_every=2):
    """Musicien A puis musicien B (une image / 0,5 s) ; visage visible une image sur `face_every`."""
    fa, fb, ba, bb = (rng.normal(size=d) for d in (512, 512, 768, 768))
    who = np.array([0] * n_a + [1] * n_b)
    face = _unit(np.where(who[:, None] == 0, fa, fb) + 0.3 * rng.normal(size=(len(who), 512)))
    body = _unit(np.where(who[:, None] == 0, ba, bb) + 0.3 * rng.normal(size=(len(who), 768)))
    ok = np.arange(len(who)) % face_every == 0
    face[~ok] = 0
    return who, face.astype(np.float16), ok, body.astype(np.float16)


def test_cluster_identities_faces_then_bodies():
    rng = np.random.default_rng(0)
    who, face, ok, body = _two_people(rng)
    lab, src = cluster_identities(face, ok, body)
    assert set(lab[ok]) == {0, 1} and (src[ok] == 1).all()
    # même identité pour toutes les images d'un musicien, avec ou sans visage (rattachées par le corps)
    assert len(set(lab[who == 0])) == 1 and len(set(lab[who == 1])) == 1 and lab[0] != lab[-1]
    assert (src[~ok] == 2).all()
    # une « personne » vue sur 2 images seulement (fausse détection) n'est pas une identité
    face2, ok2 = face.copy(), ok.copy()
    face2[[1, 3]] = _unit(np.ones(512))
    ok2[[1, 3]] = True
    lab2, _ = cluster_identities(face2, ok2, body)
    assert lab2.max() == 1
    # aucun visage : aucune identité
    lab3, src3 = cluster_identities(face, np.zeros(len(ok), bool), body)
    assert (lab3 == -1).all() and (src3 == 0).all()


def test_dominant_identity():
    lab = np.array([0, 0, 1, -1, 0, 1, 1, 1])
    assert dominant_identity(lab, np.arange(8) < 5) == (0, 0.75, 4)
    assert dominant_identity(lab, np.arange(8) >= 5) == (1, 1.0, 3)
    assert dominant_identity(lab, np.arange(8) < 2)[0] == -1     # moins de 3 images identifiées


def test_window_features_switch_and_runs():
    rng = np.random.default_rng(1)
    who, face, ok, body = _two_people(rng, 120, 120)                # A 0-60 s, B 60-120 s
    t = np.arange(240) * 0.5 + 0.25
    lab, _ = cluster_identities(face, ok, body)
    X = window_features(t, lab, face, ok, body, T=250, window_s=0.5)  # 5 s de plus sans personne
    assert X.shape == (250, len(WINDOW_FEATURES)) and X.dtype == np.float32
    assert X.min() >= 0 and X.max() <= 1
    known, share, switch, nov_f, nov_b, run_b, run_a = X.T
    assert known[:240].all() and not known[240:].any()
    assert np.allclose(share[:240], 0.5)
    assert switch[120] > 0.9 and switch[60] == 0 and switch[180] == 0     # au changement de musicien
    assert nov_f[120] > 0.5 and nov_f[60] < 0.1 and nov_b[120] > 0.5 and nov_b[180] < 0.1
    assert run_b[0] == 0 and np.isclose(run_b[119], 119 / 120) and run_b[120] == 0   # B vient d'arriver
    assert run_a[119] == 0 and np.isclose(run_a[0], 119 / 120)            # A reste encore 59,5 s
    assert window_features(t[:0], lab[:0], face[:0], ok[:0], body[:0], T=10).shape == (10, 7)


def test_extract_person_vectors_with_fake_models(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "synthetic.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for f in range(20):
        w.write(np.full((48, 64, 3), 10 * f, np.uint8))
    w.release()
    plan = {"frame": np.array([2, 5, 9]), "box_xyxyn": np.array([[0.2, 0.1, 0.6, 0.9]] * 3, np.float32)}

    def face_fn(crop):           # un visage seulement sur les images claires
        return (_unit(np.full(512, crop.mean())).astype(np.float32), 0.9, 20.0) if crop.mean() > 40 else (None, 0, 0)

    v = extract_person_vectors(path, plan, face_fn, lambda cs: _unit(np.ones((len(cs), 768))), batch=2)
    assert v["keep"].tolist() == [0, 1, 2] and v["face_ok"].tolist() == [False, True, True]
    assert v["face_emb"].shape == (3, 512) and not v["face_emb"][0].any()
    assert v["body_emb"].shape == (3, 768) and v["body_emb"].dtype == np.float16
    assert square_pad(np.zeros((90, 30, 3), np.uint8)).shape == (224, 224, 3)


def test_pid_modality_in_dataset_and_model(tmp_path):
    from solodetection.data.dataset import load_raw, make_sequence

    assert load_raw(tmp_path, "absente.mp4", ["pid"]) == {}            # pas de fichier : rien, pas d'erreur
    rng = np.random.default_rng(2)
    who, face, ok, body = _two_people(rng, 60, 60)
    t = np.arange(120) * 0.5 + 0.25
    lab, _ = cluster_identities(face, ok, body)
    raw = {"panns": rng.standard_normal((100, 6)).astype(np.float32),
           "pid_src": {"time_s": t, "labels": lab, "face_emb": face, "face_ok": ok, "body_emb": body}}
    r = Recording("k", "a", "t", 2000, "v.mp4", "v.wav", "p", "dev", 0, [Solo(5.0, 10.0, "piano")])
    s = make_sequence("v", raw, ["pid", "panns"], None, r)
    assert list(s.feats) == ["pid", "panns"] and s.feats["pid"].shape == (100, 7)
    with pytest.raises(FileNotFoundError):
        make_sequence("v", {"panns": raw["panns"]}, ["panns", "pid"], None, r)

    m = SoloDetector(["panns", "pid"], len(FAMILIES), input_dims={"panns": 6}, proj_dim=8, hidden=8)
    assert isinstance(m.proj["pid"].net[0], torch.nn.Identity) and m.config()["input_dims"]["pid"] == 7
    solo, _ = m({"panns": torch.randn(2, 30, 6), "pid": torch.rand(2, 30, 7)}, torch.tensor([30, 20]))
    assert solo.shape == (2, 30)


def test_report_transition_windows():
    spec = importlib.util.spec_from_file_location("rep", REPO / "scripts" / "person_id_report.py")
    rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)
    w = rep.transition_windows([(0, 60, 1), (65, 80, 1), (82, 90, 2), (200, 210, 2)], L=20)
    assert ("PAIRE", (40, 60), (65, 80)) in w and ("AUTRE INSTR", (65, 80), (82, 90)) in w
    assert ("MILIEU SOLO", (10.0, 30.0), (30.0, 50.0)) in w and len(w) == 3
