"""PANNs tests on random weights (without downloading the checkpoint)."""

import numpy as np
import pytest
import torch

from solodetection.features.audio.panns import (
    EMB_DIM,
    N_CLASSES,
    PANNS_SR,
    PannsConfig,
    PannsExtractor,
    _build_cnn14,
    context_clips,
)
from solodetection.features.store import load_features, save_features


@pytest.fixture(scope="module")
def extractor():
    torch.manual_seed(0)
    model = _build_cnn14()
    # Front-end non trivial pour que le log-mel ait du sens avec des poids aléatoires.
    with torch.no_grad():
        model.logmel_extractor.melW.uniform_(0, 1)
    return PannsExtractor.from_model(model, PannsConfig(context_s=1.0, batch_size=4))


def test_parameter_count_matches_paper():
    """Cnn14: 80.8 M parameters (Kong et al., 2020), excluding the STFT/mel front-end."""
    model = _build_cnn14()
    n = sum(p.numel() for k, p in model.named_parameters() if not k.startswith(("spectrogram", "logmel")))
    assert n == 80_753_615


def test_checkpoint_key_names():
    keys = set(_build_cnn14().state_dict())
    for k in ["spectrogram_extractor.stft.conv_real.weight", "logmel_extractor.melW", "bn0.running_var",
              "conv_block6.conv2.weight", "conv_block1.bn1.num_batches_tracked", "fc1.weight", "fc_audioset.bias"]:
        assert k in keys


def test_context_clips_are_centered():
    sr, window_s = 10, 0.5  # 5 échantillons par fenêtre
    wav = np.arange(1, 13, dtype=np.float32)  # 1,2 s -> 3 fenêtres
    clips = context_clips(wav, sr, window_s, context_s=1.0)  # 10 échantillons de contexte
    assert clips.shape == (3, 10)
    # fenêtre 0 : centre à l'échantillon 2.5 -> arrondi 2 -> [-3, 7) : 3 zéros puis 1..7
    np.testing.assert_array_equal(clips[0], [0, 0, 0, 1, 2, 3, 4, 5, 6, 7])
    # dernière fenêtre : centre 12.5 -> 12 -> [7, 17) : 8..12 puis zéros
    np.testing.assert_array_equal(clips[2], [8, 9, 10, 11, 12, 0, 0, 0, 0, 0])


def test_extract_shapes_and_ranges(extractor):
    rng = np.random.default_rng(0)
    wav = (0.1 * rng.standard_normal(int(3.2 * PANNS_SR))).astype(np.float32)
    out = extractor.extract(wav)
    assert out["probs"].shape == (7, N_CLASSES)
    assert out["emb"].shape == (7, EMB_DIM)
    probs = out["probs"].astype(np.float32)
    assert np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all()
    assert (out["emb"] >= 0).all()  # ReLU


def test_batching_does_not_change_results(extractor):
    rng = np.random.default_rng(1)
    wav = (0.1 * rng.standard_normal(int(2.6 * PANNS_SR))).astype(np.float32)
    a = extractor.extract(wav)["probs"]
    extractor.cfg.batch_size = 1
    b = extractor.extract(wav)["probs"]
    extractor.cfg.batch_size = 4
    np.testing.assert_allclose(a.astype(np.float32), b.astype(np.float32), atol=1e-3)


def test_store_roundtrip(tmp_path):
    arrays = {"probs": np.ones((2, 3), np.float16), "emb": np.zeros((2, 4), np.float16)}
    path = tmp_path / "x" / "f.npz"
    save_features(path, arrays, {"labels": ["Musique", "Applaudissements"]})
    loaded, meta = load_features(path)
    assert set(loaded) == {"probs", "emb"} and loaded["probs"].shape == (2, 3)
    assert meta["labels"][1] == "Applaudissements"
    assert not list(path.parent.glob("*.part.npz"))


def test_context_clips_partial_last_window():
    """Signal that ends in the middle of a window: the centre of the last window is after the end."""
    sr = 10
    wav = np.ones(32, dtype=np.float32)  # 3,2 s -> 7 fenêtres, dernier centre à 3,25 s
    clips = context_clips(wav, sr, 0.5, context_s=1.0)
    assert clips.shape == (7, 10)
    # dernier centre 32.5 -> 32 -> [27, 37) : 5 uns puis 5 zéros
    np.testing.assert_array_equal(clips[-1], [1] * 5 + [0] * 5)
