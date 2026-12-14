"""Piste « frontières » : centre des trous courts gardé, poids des fenêtres hors solo près d'un solo."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from solodetection.data.annotations import Recording, Solo  # noqa: E402
from solodetection.data.dataset import full_batch, make_sequence, sample_batch  # noqa: E402
from solodetection.data.labels import boundary_weights, window_labels  # noqa: E402
from solodetection.training.trainer import compute_loss  # noqa: E402

T_OF = lambda n: (np.arange(n) + 0.5) * 0.5  # noqa: E731


def rec(solos):
    return Recording("k", "a", "t", 2000, "v.mp4", "v.wav", "2000-2009", "dev", 0,
                     solos=[Solo(a, b, "saxophone") for a, b in solos])


def test_short_gap_fully_masked_without_option():
    r = rec([(10.0, 20.0), (21.5, 30.0)])            # trou de 1,5 s < 2 x 1 s
    y, m = window_labels(r, 100, 0.5, 1.0)
    t = T_OF(100)
    gap = (t > 20) & (t < 21.5)
    assert not m[gap].any()                           # comme avant : tout le trou est ignoré


def test_short_gap_center_kept():
    r = rec([(10.0, 20.0), (21.5, 30.0)])
    y, m = window_labels(r, 100, 0.5, 1.0, keep_gap_centers=True)
    t = T_OF(100)
    kept = m & (t > 20) & (t < 21.5)
    assert kept.sum() == 1 and y[kept].sum() == 0     # une fenêtre « pas solo » au milieu du trou
    y0, m0 = window_labels(r, 100, 0.5, 1.0)
    assert (m & ~kept == m0).all() and (y == y0).all()  # rien d'autre ne change


def test_contiguous_solos_unchanged():
    r = rec([(10.0, 20.0), (20.0, 30.0)])
    assert (window_labels(r, 100, 0.5, 1.0, keep_gap_centers=True)[1] == window_labels(r, 100, 0.5, 1.0)[1]).all()


def test_boundary_weights():
    r = rec([(30.0, 60.0)])
    w = boundary_weights(r, 200, 0.5, near_s=10.0, weight=3.0)
    t = T_OF(200)
    assert (w[(t >= 20) & (t < 30)] == 3).all() and (w[(t >= 60) & (t < 70)] == 3).all()
    assert (w[(t >= 30) & (t < 60)] == 1).all()       # dans le solo : poids 1
    assert (w[t < 20] == 1).all() and (w[t >= 70] == 1).all()
    assert (boundary_weights(r, 200, 0.5, weight=1.0) == 1).all()


def test_sequence_and_batch_weights():
    raw = {"mert": np.zeros((200, 13, 768), np.float16)}
    r = rec([(30.0, 60.0), (61.0, 80.0)])
    base = make_sequence("v", raw, ["mert"], None, r)
    s = make_sequence("v", raw, ["mert"], None, r, gap_weight=3.0)
    assert base.weight is None and s.weight is not None and s.weight.max() == 3
    assert s.mask.sum() == base.mask.sum() + 1        # le centre du trou de 1 s
    b = sample_batch([s], 2, 50, np.random.default_rng(0))
    assert b["weight"].shape == b["y"].shape
    assert "weight" not in full_batch(base)           # validation : pas de poids


def test_weighted_loss():
    y = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    logit = torch.tensor([[2.0, -2.0, 2.0, 2.0]])     # erreur sur la 1re fenêtre seulement
    inst = torch.zeros(1, 4, 7)
    b = {"mask": torch.ones(1, 4, dtype=torch.bool), "y": y, "inst": torch.full((1, 4), -1)}
    cw = torch.ones(7)
    plain, _ = compute_loss(logit, inst, b, cw, 0.5)
    b1 = {**b, "weight": torch.ones(1, 4)}
    assert float(compute_loss(logit, inst, b1, cw, 0.5)[0]) == pytest.approx(float(plain))
    b3 = {**b, "weight": torch.tensor([[3.0, 1.0, 1.0, 1.0]])}
    assert float(compute_loss(logit, inst, b3, cw, 0.5)[0]) > float(plain)
