"""Tests of the TCN (models/temporal.py) and of the SoloDetector `temporal` option (synthetic data, CPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from solodetection.data.dataset import _pad  # noqa: E402
from solodetection.data.instruments import FAMILIES  # noqa: E402
from solodetection.models import SoloDetector  # noqa: E402
from solodetection.models.temporal import TCN, BiGRU, build_temporal  # noqa: E402
from solodetection.training.trainer import load_checkpoint, predict, save_checkpoint, to_torch, train  # noqa: E402
from .test_bigru import DIMS, fake_seq  # noqa: E402

SMALL_TCN = {"tcn_channels": 16, "tcn_kernel": 3, "tcn_dilations": [1, 2, 4]}


def make_tcn(**kw):
    torch.manual_seed(0)
    return SoloDetector(("mert", "panns", "video"), len(FAMILIES), input_dims=DIMS, mert_layers=3, proj_dim=8,
                        hidden=8, temporal="tcn", **{**SMALL_TCN, **kw})


def test_tcn_shapes_and_receptive_field():
    tcn = TCN(5, channels=12, kernel=3, dilations=(1, 2, 4), dropout=0.0).eval()
    assert tcn.receptive_field == 15 and tcn.out_dim == 12          # 1 + 2 x (1 + 2 + 4) windows
    x = torch.zeros(1, 60, 5)
    base = tcn(x, torch.tensor([60]))
    x[0, 30] = 5.0                                                   # impulse at t = 30
    diff = (tcn(x, torch.tensor([60])) - base).abs().sum(-1)[0]
    changed = torch.nonzero(diff > 1e-6).squeeze(1)
    assert changed.min() == 30 - 7 and changed.max() == 30 + 7       # ±7 windows, centered (non-causal)


def test_tcn_padding_is_zeroed_and_does_not_leak():
    tcn = TCN(5, channels=12, dilations=(1, 2, 4, 8), dropout=0.0).eval()
    x = torch.randn(2, 40, 5)
    out = tcn(x, torch.tensor([40, 25]))
    assert (out[1, 25:] == 0).all()                                  # padding set back to zero
    x2 = x.clone()
    x2[1, 25:] = 100.0                                               # the padding content does not matter
    assert torch.allclose(tcn(x2, torch.tensor([40, 25]))[1, :25], out[1, :25], atol=1e-5)
    alone = tcn(x[1:, :25], torch.tensor([25]))
    assert torch.allclose(alone[0], out[1, :25], atol=1e-5)


def test_detector_padding_does_not_change_predictions():
    m = make_tcn().eval()
    s_short, s_long = fake_seq(20, 0), fake_seq(50, 1)
    alone = predict(m, s_short, "cpu")[0]
    b = to_torch(_pad([(s_short, 0, 20), (s_long, 0, 50)]), "cpu")
    with torch.no_grad():
        batched = torch.sigmoid(m(b["feats"], b["lengths"])[0])[0, :20].numpy()
    assert np.allclose(alone, batched, atol=1e-5)
    solo, _ = m({**b["feats"], "video": None}, b["lengths"])        # video missing: no error
    assert torch.isfinite(solo).all()


def test_build_temporal_and_default_is_bigru():
    assert isinstance(build_temporal("bigru", 10, 8, 2, 0.1), BiGRU)
    assert isinstance(build_temporal("tcn", 10, 8, 2, 0.1), TCN)
    with pytest.raises(ValueError):
        build_temporal("lstm", 10, 8, 2, 0.1)
    with pytest.raises(ValueError):
        TCN(5, kernel=4)
    m = SoloDetector(("panns",), len(FAMILIES), input_dims={"panns": 6}, proj_dim=8, hidden=8)
    assert isinstance(m.temporal, BiGRU) and m.config()["temporal"] == "bigru"
    assert "tcn_channels" not in m.config()


def test_old_bigru_checkpoint_config_still_loads():
    """A checkpoint from before the `temporal` option (no "temporal" key) gives back a BiGRU."""
    cfg = {"modalities": ["panns"], "n_instruments": len(FAMILIES), "mert_layers": 13, "proj_dim": 8, "hidden": 8,
           "layers": 2, "dropout": 0.3, "modality_p": 0.3, "input_dims": {"panns": 6}}
    m = SoloDetector(**cfg)
    assert isinstance(m.temporal, BiGRU)
    assert {k: v for k, v in m.config().items() if k != "temporal"} == cfg


def test_tcn_learns_and_checkpoint_roundtrip(tmp_path):
    train_seqs = [fake_seq(80, s, solo=(10 + s, 40 + s), fam=s % 2) for s in range(8)]
    val_seqs = [fake_seq(80, 100 + s, solo=(20, 50), fam=s % 2) for s in range(2)]
    m = make_tcn(dropout=0.0, modality_p=0.0)
    info = train(m, train_seqs, val_seqs, {"crop_s": 30, "batch_size": 8, "steps_per_epoch": 10,
                                           "max_epochs": 15, "patience": 15, "lr": 3e-3, "select_on": "ap"},
                 "cpu", log=lambda *_: None)
    assert info["history"][info["best_epoch"] - 1]["val_ap"] > 0.9
    ps, _ = predict(m, val_seqs[0], "cpu")
    assert ps[25:45].mean() > ps[60:].mean() + 0.3                  # the solo stands out

    save_checkpoint(tmp_path / "m.pt", m, families=list(FAMILIES))
    m2, ck = load_checkpoint(tmp_path / "m.pt")
    assert ck["model_cfg"]["temporal"] == "tcn" and ck["model_cfg"]["tcn_dilations"] == [1, 2, 4]
    assert isinstance(m2.temporal, TCN)
    assert np.allclose(predict(m2, val_seqs[0], "cpu")[0], ps, atol=1e-6)
