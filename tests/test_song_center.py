"""Tests des modalités centrées par morceau mert_c / panns_c (données synthétiques, CPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from solodetection.baselines.logistic import window_features  # noqa: E402
from solodetection.data.dataset import (  # noqa: E402
    MODALITIES, load_raw, make_sequence, sample_batch, song_center,
)
from solodetection.data.instruments import FAMILIES  # noqa: E402
from solodetection.features.store import save_features  # noqa: E402
from solodetection.models import SoloDetector  # noqa: E402
from solodetection.training.trainer import load_checkpoint, predict, save_checkpoint, to_torch  # noqa: E402
from solodetection.utils.paths import feature_file  # noqa: E402
from tests.test_bigru import DIMS, fake_seq, rec  # noqa: E402

DIMS_C = {**DIMS, "mert_c": DIMS["mert"], "panns_c": DIMS["panns"]}


def raw_for(T=60, seed=0):
    rng = np.random.default_rng(seed)
    return {"mert": (rng.standard_normal((T, 3, DIMS["mert"])) + 5).astype(np.float16),
            "panns": (rng.standard_normal((T, DIMS["panns"])) - 2).astype(np.float16)}


def test_song_center_removes_the_video_mean_only():
    x = raw_for()["panns"]
    c = song_center(x)
    assert c.dtype == x.dtype and c.shape == x.shape
    assert np.abs(c.astype(np.float32).mean(0)).max() < 1e-2                 # moyenne du morceau retirée
    assert np.allclose(c.astype(np.float32).std(0), x.astype(np.float32).std(0), atol=1e-2)   # pas de réduction


def test_make_sequence_builds_centered_modalities_from_raw():
    raw = raw_for()
    seq = make_sequence("v.mp4", raw, ["mert", "panns", "mert_c", "panns_c"], None,
                        rec([(5.0, 15.0, "saxophone")]), song_norm=True)
    assert set(seq.feats) == {"mert", "panns", "mert_c", "panns_c"}
    expected = raw["mert"].astype(np.float32) - raw["mert"].astype(np.float32).mean(0, keepdims=True)
    # centré depuis la modalité BRUTE, même si song_norm modifie mert
    assert np.allclose(seq.feats["mert_c"].astype(np.float32), expected, atol=1e-2)
    assert not np.allclose(seq.feats["mert"].astype(np.float32), raw["mert"].astype(np.float32))   # song_norm actif


def test_load_raw_loads_audio_for_centered_modalities(tmp_path):
    rng = np.random.default_rng(0)
    save_features(feature_file(tmp_path, "mert/MERT-v1-95M", "v.mp4"),
                  {"emb": rng.standard_normal((10, 13, 4)).astype(np.float16)}, {})
    save_features(feature_file(tmp_path, "panns/Cnn14", "v.mp4"),
                  {"probs": rng.random((10, 5)).astype(np.float16), "emb": rng.standard_normal((10, 6)).astype(np.float16)},
                  {"labels": [f"c{i}" for i in range(5)]})
    out = load_raw(tmp_path, "v.mp4", ["mert_c", "panns_c"])
    assert out["mert"].shape == (10, 13, 4) and out["panns"].shape == (10, 6)
    assert "mert_c" in MODALITIES and "panns_c" in MODALITIES


def make_model_c(mods=("mert", "panns", "video", "mert_c", "panns_c"), **kw):
    torch.manual_seed(0)
    return SoloDetector(mods, len(FAMILIES), input_dims=DIMS_C, mert_layers=3, proj_dim=8, hidden=8, **kw)


def centered_seq(T, seed):
    s = fake_seq(T, seed)
    s.feats["mert_c"] = song_center(s.feats["mert"])
    s.feats["panns_c"] = song_center(s.feats["panns"])
    return s


def test_model_with_centered_modalities_forward_and_checkpoint(tmp_path):
    m = make_model_c().eval()
    assert m.mix_c is not None and m.mix is not None
    b = to_torch(sample_batch([centered_seq(50, 0), centered_seq(30, 1)], 4, 40, np.random.default_rng(0)), "cpu")
    solo, inst = m(b["feats"], b["lengths"])
    assert solo.shape == (4, 40) and inst.shape == (4, 40, len(FAMILIES)) and torch.isfinite(solo).all()
    save_checkpoint(tmp_path / "m.pt", m, families=list(FAMILIES))
    m2, _ = load_checkpoint(tmp_path / "m.pt")
    s = centered_seq(40, 3)
    assert m2.mix_c is not None and np.allclose(predict(m2, s, "cpu")[0], predict(m, s, "cpu")[0], atol=1e-6)


def test_model_without_centered_modalities_is_unchanged():
    torch.manual_seed(0)
    m = SoloDetector(("mert", "panns", "video"), len(FAMILIES), input_dims=DIMS, mert_layers=3, proj_dim=8, hidden=8)
    assert m.mix_c is None and "mert_c" not in m.proj
    assert m.config()["mert_layers"] == 3


def test_centered_mert_alone_and_logistic_features():
    m = make_model_c(mods=("panns", "mert_c"))
    assert m.mix is None and m.mix_c is not None and m.config()["mert_layers"] == 3
    X = window_features(centered_seq(20, 0))
    assert X.shape == (20, DIMS["mert"] + DIMS["panns"] + DIMS["video"] + DIMS["mert"] + DIMS["panns"])
