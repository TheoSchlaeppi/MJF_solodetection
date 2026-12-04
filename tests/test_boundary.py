"""Tests de la tête frontière : labels, modèle, loss, décodage, réglage (données synthétiques, CPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from solodetection.data.dataset import Sequence, sample_batch  # noqa: E402
from solodetection.data.instruments import FAMILIES  # noqa: E402
from solodetection.data.labels import boundary_times, window_boundaries, window_instruments, window_labels  # noqa: E402
from solodetection.inference.postprocess import DecodeParams, boundary_peaks, decode, tune_params  # noqa: E402
from solodetection.training.trainer import compute_loss, load_checkpoint, predict, save_checkpoint, to_torch, train  # noqa: E402
from tests.test_bigru import DIMS, make_model, rec  # noqa: E402

K = len(FAMILIES)


# --- labels -------------------------------------------------------------------------------------
def test_boundary_times_merge_chained_solos_and_drop_edges():
    r = rec([(0.2, 10.0, "saxophone"), (10.0, 20.0, "guitare"), (30.0, 40.0, "piano")])
    b = boundary_times(r, duration_s=40.5)
    # 0,2 s (début de vidéo) et 40 s (fin de vidéo) retirés ; 10/10 fusionnés en une seule frontière
    assert np.allclose(b, [10.0, 20.0, 30.0])


def test_window_boundaries_is_soft_and_peaks_on_boundaries():
    r = rec([(10.0, 20.0, "saxophone"), (20.0, 30.0, "guitare")])
    y = window_boundaries(r, n_windows=80)                 # 40 s
    t = (np.arange(80) + 0.5) * 0.5
    for b in (10.0, 20.0, 30.0):
        k = int(np.argmin(np.abs(t - b)))
        assert y[k] > 0.75                                  # centre de fenêtre à 0,25 s de la frontière
    assert 0.55 < y[np.argmin(np.abs(t - 20.75))] < 0.65   # à 0,75 s : exp(-0,5) ~ 0,61
    assert 0.2 < y[np.argmin(np.abs(t - 21.25))] < 0.3     # à 1,25 s : ~0,25
    assert y[np.argmin(np.abs(t - 15.25))] < 0.01          # milieu d'un solo : ~0
    assert y.dtype == np.float32 and 0 <= y.min() and y.max() <= 1


# --- modèle, loss, prédiction --------------------------------------------------------------------
def fake_chained(T, seed, cut=40, fams=(0, 0)) -> Sequence:
    """Deux solos enchaînés SANS pause (fenêtres 10..cut et cut..70), du même instrument par défaut.
    Le changement de soliste n'est visible que dans la 3e dimension de panns (un « nouveau timbre »)."""
    rng = np.random.default_rng(seed)
    feats = {"mert": rng.standard_normal((T, 3, DIMS["mert"])).astype(np.float16),
             "panns": rng.standard_normal((T, DIMS["panns"])).astype(np.float16),
             "video": rng.standard_normal((T, DIMS["video"])).astype(np.float32)}
    feats["panns"][10:70, 0] += 3                          # solo de 10 à 70
    feats["panns"][cut - 2:cut + 2, 2] += 4                # indice de changement autour de la coupure
    names = ["guitare", "saxophone"]
    r = rec([(5.0, cut * 0.5, names[fams[0]]), (cut * 0.5, 35.0, names[fams[1]])], f"c{seed}.mp4")
    y, mask = window_labels(r, T)
    s = Sequence(f"c{seed}.mp4", feats, y, mask, window_instruments(r, T), r)
    s.bound = window_boundaries(r, T)
    return s


def test_model_with_boundary_head_returns_three_outputs_and_old_returns_two():
    b = to_torch(sample_batch([fake_chained(90, 0)], 2, 60, np.random.default_rng(0)), "cpu")
    out = make_model(boundary_head=True).eval()(b["feats"], b["lengths"])
    assert len(out) == 3 and out[2].shape == out[0].shape
    assert len(make_model().eval()(b["feats"], b["lengths"])) == 2


def test_boundary_loss_ignores_padding_and_weights_positives():
    m = make_model(boundary_head=True)
    from solodetection.data.dataset import _pad
    s = fake_chained(90, 0)
    b = to_torch(_pad([(s, 0, 90), (s, 0, 50)]), "cpu")    # le 2e extrait est complété par du padding
    cw = torch.ones(K)
    loss, parts = compute_loss(m(b["feats"], b["lengths"]), b, cw, 0.5, 1.0, 10.0)
    assert "bnd" in parts and np.isfinite(parts["bnd"]) and torch.isfinite(loss)
    _, parts_nob = compute_loss(make_model()(b["feats"], b["lengths"]), b, cw, 0.5)
    assert "bnd" not in parts_nob


def test_checkpoint_roundtrip_keeps_boundary_head(tmp_path):
    m = make_model(boundary_head=True).eval()
    s = fake_chained(90, 0)
    out = predict(m, s, "cpu")
    assert len(out) == 3 and out[2].shape == (90,)
    save_checkpoint(tmp_path / "m.pt", m, families=list(FAMILIES))
    m2, _ = load_checkpoint(tmp_path / "m.pt")
    assert m2.bound_head is not None and np.allclose(predict(m2, s, "cpu")[2], out[2], atol=1e-6)


def test_training_learns_boundaries_of_chained_same_instrument_solos():
    train_seqs = [fake_chained(90, s, cut=35 + s) for s in range(8)]
    val_seqs = [fake_chained(90, 100 + s, cut=40) for s in range(2)]
    m = make_model(dropout=0.0, modality_p=0.0, boundary_head=True)
    info = train(m, train_seqs, val_seqs, {"crop_s": 40, "batch_size": 8, "steps_per_epoch": 10,
                                           "max_epochs": 25, "patience": 25, "lr": 3e-3},
                 "cpu", log=lambda *_: None)
    assert "val_bnd_ap" in info["history"][0]
    _, _, pb = predict(m, val_seqs[0], "cpu")
    assert pb[38:42].mean() > pb[50:65].mean() + 0.2       # la frontière entre les deux solos ressort


# --- décodage et réglage -------------------------------------------------------------------------
def chained_probs(T=200, cut=100):
    """Deux solos enchaînés (fenêtres 40..cut et cut..160), même instrument, p(solo) haut tout du long."""
    ps = np.full(T, 0.05)
    ps[40:160] = 0.95
    pi = np.full((T, K), 0.02)
    pi[:, 0] = 1 - 0.02 * (K - 1)
    pb = np.full(T, 0.02)
    for c in (40, cut, 160):
        pb[c - 1:c + 2] = 0.9
    return ps, pi, pb


def test_decode_splits_chained_solos_at_boundary_peak():
    ps, pi, pb = chained_probs()
    base = DecodeParams(threshold=0.5, smooth_s=1.0, min_solo_s=8.0, min_gap_s=4.0, inst_smooth_s=5.0)
    assert len(decode(ps, pi, 0.5, base)) == 1                         # sans frontière : un seul solo
    with_b = DecodeParams(**{**base.to_dict(), "bound_threshold": 0.5, "bound_min_dist_s": 8.0})
    segs = decode(ps, pi, 0.5, with_b, pb)
    assert [(s.start_s, s.end_s) for s in segs] == [(20.0, 50.0), (50.0, 80.0)]
    assert decode(ps, pi, 0.5, base, pb) == decode(ps, pi, 0.5, base)  # bound_threshold None : inchangé


def test_gap_with_boundary_is_not_filled():
    ps = np.full(200, 0.05)
    ps[40:98], ps[102:160] = 0.95, 0.95                                  # trou de 2 s entre deux solos
    pi = np.full((200, K), 1.0 / K)
    pb = np.full(200, 0.02)
    pb[99:101] = 0.9
    P = DecodeParams(threshold=0.5, smooth_s=1.0, min_solo_s=8.0, min_gap_s=5.0, inst_smooth_s=5.0)
    assert len(decode(ps, pi, 0.5, P)) == 1                              # trou comblé sans frontière
    Pb = DecodeParams(**{**P.to_dict(), "bound_threshold": 0.5})
    assert len(decode(ps, pi, 0.5, Pb, pb)) == 2


def test_tune_params_without_boundaries_matches_old_behaviour():
    """Régression : sans p(frontière), la 1re étape doit vraiment chercher (aucune combinaison sautée à tort)."""
    ps, pi, _ = chained_probs()
    gt = [(20.0, 80.0, 0)]
    grid = {"threshold": (0.3, 0.5), "smooth_s": (1.0,), "min_solo_s": (8.0,), "min_gap_s": (4.0,),
            "inst_smooth_s": (5.0,), "low": (None,), "min_part_s": (None,)}
    p, s = tune_params([(ps, pi, gt)], 0.5, grid)
    assert s and s["f1_inst"] == 1.0 and p.threshold in (0.3, 0.5) and p.bound_threshold is None


def test_boundary_peaks_min_distance():
    pb = np.zeros(100)
    pb[[20, 23, 60]] = [0.9, 0.8, 0.7]
    assert boundary_peaks(pb, 0.5, min_dist=8).tolist() == [20, 60]     # 23 trop proche de 20 (plus bas)


def test_tune_params_uses_boundaries_when_given():
    ps, pi, pb = chained_probs()
    gt = [(20.0, 50.0, 0), (50.0, 80.0, 0)]
    small = {"threshold": (0.5,), "smooth_s": (1.0,), "min_solo_s": (8.0,), "min_gap_s": (4.0,),
             "inst_smooth_s": (5.0,), "low": (None,), "min_part_s": (None,)}
    p_old, s_old = tune_params([(ps, pi, gt)], 0.5, small)
    # sans p(frontière) : une seule zone 20-80 s, qui recouvre au mieux UN des deux solos (IoU = 0,5)
    assert p_old.bound_threshold is None and s_old["tp"] <= 1 and s_old["f1_inst"] < 1.0
    p_new, s_new = tune_params([(ps, pi, gt, pb)], 0.5, {**small, "min_solo_s": (8.0,), "min_gap_s": (4.0,),
                                                          "min_part_s": (None,)})
    assert p_new.bound_threshold is not None and s_new["tp"] == 2 and s_new["f1_inst"] == 1.0
