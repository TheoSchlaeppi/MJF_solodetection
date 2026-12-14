"""Modalité video_rel : instrument vu à l'image en relatif (features/video/relative.py)."""

import numpy as np
import torch

from solodetection.data.dataset import MODALITIES, make_sequence
from solodetection.features.video.relative import REL_FEATURES, VIDEO_FAMILIES, video_relative
from solodetection.models.fusion import INPUT_DIMS, SoloDetector

NAMES = ["autre"] + [f"inst_{f}" for f in VIDEO_FAMILIES]


def _video(T=400, fam="guitare", start=200, base=0.2, high=0.8):
    """Toujours un peu de guitare à l'image, puis gros plan sur le guitariste à partir de `start`."""
    X = np.zeros((T, len(NAMES)), np.float32)
    j = 1 + VIDEO_FAMILIES.index(fam)
    X[:, j] = base
    X[start:, j] = high
    X[:, NAMES.index("inst_claviers")] = 0.1
    return X


def test_shape_and_names():
    out = video_relative(_video(), NAMES)
    assert out.shape == (400, 12) and out.dtype == np.float32
    assert len(REL_FEATURES) == 12 and INPUT_DIMS["video_rel"] == 12 and "video_rel" in MODALITIES


def test_rise_when_soloist_appears():
    out = video_relative(_video(), NAMES)
    g = VIDEO_FAMILIES.index("guitare")
    rise = out[:, 6 + g]
    assert rise[150] == 0                        # rien ne change avant
    assert rise[210] > 0.5                       # la guitare vient d'apparaître : forte hausse
    assert rise[399] < 0.1                       # 100 s plus tard, les 30 s d'avant montrent déjà la guitare
    centre = out[:, g]
    assert centre[150] < 0 < centre[300]         # moins que d'habitude avant, plus pendant


def test_constant_family_gives_zero():
    out = video_relative(_video(), NAMES)
    c = VIDEO_FAMILIES.index("claviers")
    assert np.allclose(out[:, c], 0, atol=1e-6) and np.allclose(out[:, 6 + c], 0, atol=1e-6)


def test_unseen_windows_ignored_and_no_nan():
    X = _video()
    X[100:180] = 0                               # personne vue pendant 40 s
    out = video_relative(X, NAMES)
    assert np.isfinite(out).all()
    assert np.allclose(video_relative(np.zeros((50, len(NAMES))), NAMES), 0)
    assert video_relative(np.zeros((0, len(NAMES))), NAMES).shape == (0, 12)


def test_start_of_video_uses_video_mean():
    out = video_relative(_video(start=0), NAMES)  # guitariste à l'image dès le début, tout le temps
    g = VIDEO_FAMILIES.index("guitare")
    assert abs(out[5, 6 + g]) < 1e-6             # pas de fausse « hausse » au début faute d'historique


def test_model_and_sequence():
    raw = {"video_rel": video_relative(_video(), NAMES)}
    seq = make_sequence("v", raw, ["video_rel"], None)
    assert seq.feats["video_rel"].shape == (400, 12)
    model = SoloDetector(["video_rel"], n_instruments=7)
    out = model({"video_rel": torch.from_numpy(seq.feats["video_rel"][None])}, torch.tensor([400]))
    logits = out[0] if isinstance(out, tuple) else out["solo"]
    assert logits.shape[:2] == (1, 400)
