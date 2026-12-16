"""Tests du BiGRU, du décodage en solos et des métriques (données synthétiques, CPU, quelques secondes)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from solodetection.baselines.zero_shot import zero_shot_family  # noqa: E402
from solodetection.data.annotations import Recording, Solo, load_recordings  # noqa: E402
from solodetection.data.dataset import Sequence, full_batch, gt_segments, sample_batch  # noqa: E402
from solodetection.data.instruments import FAMILIES, instrument_family  # noqa: E402
from solodetection.data.labels import window_instruments, window_labels  # noqa: E402
from solodetection.evaluation.metrics import aggregate_segments, average_precision, iou, match_segments  # noqa: E402
from solodetection.inference.postprocess import DecodeParams, Segment, decode, tune_params  # noqa: E402
from solodetection.models import SoloDetector  # noqa: E402
from solodetection.models.modality_dropout import modality_dropout  # noqa: E402
from solodetection.training.trainer import load_checkpoint, predict, save_checkpoint, to_torch, train  # noqa: E402

DIMS = {"mert": 8, "panns": 6, "video": 5}


def rec(solos, name="v.mp4") -> Recording:
    return Recording("k", "a", "t", 2000, name, name + ".wav", "2000-2009", "dev", 0,
                     solos=[Solo(a, b, inst) for a, b, inst in solos])


# --- instruments et labels -------------------------------------------------------------------
def test_instrument_families_cover_all_annotations():
    recs = load_recordings(REPO_ROOT / "annotations" / "solos_timecodes_split.csv")
    fam = {s.instrument: instrument_family(s.instrument) for r in recs for s in r.solos}
    assert fam["guitare électrique"] == "guitare" and fam["contrebasse"] == "basse"
    assert fam["piano / synthé"] == "claviers" and fam["saxophone; trompette"] == "saxophone"
    assert fam["bugle"] == "cuivres" and fam["congas"] == "batterie" and fam["flûte traversière"] == "autre"
    assert set(fam.values()) <= set(FAMILIES)


def test_window_instruments():
    r = rec([(2.0, 4.0, "saxophone"), (4.0, 6.0, "piano")])
    inst = window_instruments(r, 16)
    t = (np.arange(16) + 0.5) * 0.5
    assert (inst[(t >= 2) & (t < 4)] == FAMILIES.index("saxophone")).all()
    assert (inst[(t >= 4) & (t < 6)] == FAMILIES.index("claviers")).all()
    assert (inst[(t < 2) | (t >= 6)] == -1).all()


# --- décodage ---------------------------------------------------------------------------------
def probs_for(segments, T, K=len(FAMILIES), noise=0.0, seed=0):
    """p_solo / p_inst parfaits (+ bruit) pour des segments [(début_fenêtre, fin_fenêtre, famille)]."""
    rng = np.random.default_rng(seed)
    ps = np.full(T, 0.05)
    pi = np.full((T, K), 1.0 / K)
    for a, b, f in segments:
        ps[a:b] = 0.95
        pi[a:b] = 0.02
        pi[a:b, f] = 1 - 0.02 * (K - 1)
    return np.clip(ps + noise * rng.standard_normal(T), 0, 1), pi


def test_decode_splits_back_to_back_solos_by_instrument():
    # Sax 20-60 s puis guitare 60-100 s, sans pause : une seule zone « solo », deux instruments.
    ps, pi = probs_for([(40, 120, 1), (120, 200, 0)], T=300)
    segs = decode(ps, pi, 0.5, DecodeParams(smooth_s=1.0, min_solo_s=8.0, inst_smooth_s=5.0))
    assert [(s.family) for s in segs] == [1, 0]
    assert abs(segs[0].start_s - 20) <= 1 and abs(segs[0].end_s - 60) <= 3 and abs(segs[1].end_s - 100) <= 1


def test_decode_fills_gaps_and_drops_blips():
    ps, pi = probs_for([(20, 80, 2), (84, 140, 2), (200, 204, 2)], T=300)   # trou de 2 s, puis 2 s isolées
    segs = decode(ps, pi, 0.5, DecodeParams(smooth_s=1.0, min_solo_s=8.0, min_gap_s=4.0))
    assert len(segs) == 1 and segs[0].start_s == 10 and segs[0].end_s == 70


def test_decode_short_instrument_flicker_is_merged():
    ps, pi = probs_for([(0, 100, 1)], T=100)
    pi[50:54] = pi[0, ::-1]                                                 # 2 s « autre instrument »
    segs = decode(ps, pi, 0.5, DecodeParams(smooth_s=1.0, min_solo_s=8.0, inst_smooth_s=1.0))
    assert len(segs) == 1 and segs[0].family == 1


def test_decode_hysteresis_keeps_edges_and_drops_weak_bumps():
    ps = np.full(300, 0.05)
    ps[40:60] = 0.4; ps[60:100] = 0.8; ps[100:120] = 0.4      # solo 20-60 s, bords à 0,4
    ps[200:240] = 0.4                                          # bosse qui ne touche jamais 0,5
    pi = np.full((300, 3), 1 / 3)
    single = decode(ps, pi, 0.5, DecodeParams(threshold=0.5, smooth_s=1.0, min_solo_s=8.0))
    hyst = decode(ps, pi, 0.5, DecodeParams(threshold=0.5, low=0.3, smooth_s=1.0, min_solo_s=8.0))
    near = lambda segs, ref: len(segs) == len(ref) and all(  # noqa: E731  (lissage : ±1 s)
        abs(s.start_s - a) <= 1 and abs(s.end_s - b) <= 1 for s, (a, b) in zip(segs, ref))
    assert near(single, [(30, 50)])   # seuil unique : seulement le milieu
    assert near(hyst, [(20, 60)])     # hystérésis : bords récupérés, bosse à 0,4 ignorée
    # low = None : identique au seuil unique (anciens decode_params.json)
    assert decode(ps, pi, 0.5, DecodeParams(threshold=0.5, low=None, smooth_s=1.0, min_solo_s=8.0)) == single


def test_decode_min_part_s_keeps_short_solo_inside_zone():
    # guitare 40 s, sax 12 s, guitare 40 s sans pause : min_solo_s = 22 absorbe le sax, min_part_s = 8 non.
    ps, pi = probs_for([(0, 80, 0), (80, 104, 1), (104, 184, 0)], T=250)
    base = DecodeParams(smooth_s=1.0, min_solo_s=22.0, inst_smooth_s=1.0)
    assert [s.family for s in decode(ps, pi, 0.5, base)] == [0]
    split = decode(ps, pi, 0.5, DecodeParams(**{**base.to_dict(), "min_part_s": 8.0}))
    assert [s.family for s in split] == [0, 1, 0] and abs(split[1].start_s - 40) <= 1 and abs(split[1].end_s - 52) <= 1


def test_tune_params_finds_good_threshold():
    preds = []
    for k in range(3):
        ps, pi = probs_for([(40, 160, k)], T=300, noise=0.1, seed=k)
        preds.append((ps, pi, [(20.0, 80.0, k)]))
    params, scores = tune_params(preds, 0.5, {"threshold": (0.3, 0.5), "smooth_s": (4.0,), "min_solo_s": (8.0,),
                                              "min_gap_s": (5.0,), "inst_smooth_s": (5.0,)})
    assert scores["f1"] == 1.0 and scores["f1_inst"] == 1.0


# --- métriques --------------------------------------------------------------------------------
def test_segment_matching():
    assert iou((0, 10), (5, 15)) == 5 / 15
    pred = [Segment(0, 10, 1, 0.9, []), Segment(20, 30, 2, 0.9, []), Segment(50, 52, 0, 0.9, [])]
    gt = [(1, 10, 1), (20, 31, 0), (70, 80, 3)]
    st = match_segments(pred, gt)
    assert st["tp"] == 2 and st["tp_inst"] == 1
    agg = aggregate_segments([st])
    assert agg["precision"] == 2 / 3 and agg["recall"] == 2 / 3 and agg["onset_err_median_s"] == 0.5


def test_average_precision():
    assert average_precision(np.array([0.9, 0.8, 0.1]), np.array([1, 1, 0])) == 1.0
    assert abs(average_precision(np.array([0.9, 0.8, 0.1]), np.array([0, 1, 1])) - (0.5 + 2 / 3) / 2) < 1e-9


def test_zero_shot_picks_the_family_that_rises():
    T = 100
    audio = np.full((T, len(FAMILIES)), 0.2)
    audio[:, 2] = 0.8                     # le piano accompagne tout le morceau : toujours fort
    audio[40:60, 1] = 0.6                 # le sax monte pendant le solo
    assert zero_shot_family(audio, None, slice(40, 60)) == 1


# --- modèle et entraînement -------------------------------------------------------------------
def make_model(mods=("mert", "panns", "video"), **kw):
    torch.manual_seed(0)
    return SoloDetector(mods, len(FAMILIES), input_dims=DIMS, mert_layers=3, proj_dim=8, hidden=8, **kw)


def fake_seq(T, seed, solo=(10, 30), fam=1) -> Sequence:
    """Solo de la fenêtre solo[0] à solo[1] ; le signal est dans la 1re dimension de panns."""
    rng = np.random.default_rng(seed)
    feats = {"mert": rng.standard_normal((T, 3, DIMS["mert"])).astype(np.float16),
             "panns": rng.standard_normal((T, DIMS["panns"])).astype(np.float16),
             "video": rng.standard_normal((T, DIMS["video"])).astype(np.float32)}
    feats["panns"][solo[0]:solo[1], 0] += 3
    feats["panns"][solo[0]:solo[1], 1 + fam % 5] += 3
    r = rec([(solo[0] * 0.5, solo[1] * 0.5, ["guitare", "saxophone"][fam])], f"v{seed}.mp4")
    y, mask = window_labels(r, T)
    return Sequence(f"v{seed}.mp4", feats, y, mask, window_instruments(r, T), r)


def test_forward_shapes_and_missing_modality():
    m = make_model().eval()
    b = to_torch(sample_batch([fake_seq(50, 0), fake_seq(30, 1)], 4, 40, np.random.default_rng(0)), "cpu")
    solo, inst = m(b["feats"], b["lengths"])
    assert solo.shape == (4, 40) and inst.shape == (4, 40, len(FAMILIES))
    solo2, _ = m({**b["feats"], "video": None}, b["lengths"])          # vidéo absente : pas d'erreur
    assert torch.isfinite(solo2).all()


def test_padding_does_not_change_predictions():
    m = make_model().eval()
    s_short, s_long = fake_seq(20, 0), fake_seq(50, 1)
    alone = predict(m, s_short, "cpu")[0]
    from solodetection.data.dataset import _pad
    b = to_torch(_pad([(s_short, 0, 20), (s_long, 0, 50)]), "cpu")
    with torch.no_grad():
        batched = torch.sigmoid(m(b["feats"], b["lengths"])[0])[0, :20].numpy()
    assert np.allclose(alone, batched, atol=1e-5)


def test_modality_dropout_keeps_one():
    torch.manual_seed(0)
    feats = [torch.ones(500, 2, 3) for _ in range(3)]
    out = modality_dropout(feats, p=0.9, training=True)
    kept = torch.stack([o[:, 0, 0] for o in out], dim=1)
    assert (kept.sum(1) >= 1).all() and (kept.sum(1) < 3).any()
    assert all(torch.equal(a, b) for a, b in zip(modality_dropout(feats, 0.9, False), feats))


def test_training_learns_and_checkpoint_roundtrip(tmp_path):
    train_seqs = [fake_seq(80, s, solo=(10 + s, 40 + s), fam=s % 2) for s in range(8)]
    val_seqs = [fake_seq(80, 100 + s, solo=(20, 50), fam=s % 2) for s in range(2)]
    m = make_model(dropout=0.0, modality_p=0.0)
    info = train(m, train_seqs, val_seqs, {"crop_s": 30, "batch_size": 8, "steps_per_epoch": 10,
                                           "max_epochs": 15, "patience": 15, "lr": 3e-3, "select_on": "ap"},
                 "cpu", log=lambda *_: None)
    hist = info["history"]
    assert info["select_on"] == "ap"
    best = hist[info["best_epoch"] - 1]
    assert best["val_ap"] == max(h["val_ap"] for h in hist[: info["best_epoch"]])   # époque gardée = meilleure AP
    assert best["val_ap"] > 0.9 and 0 <= best["val_inst_bacc"] <= 1
    ps, pi = predict(m, val_seqs[0], "cpu")
    assert ps[25:45].mean() > ps[60:].mean() + 0.3                      # le solo ressort

    save_checkpoint(tmp_path / "m.pt", m, families=list(FAMILIES))
    m2, ck = load_checkpoint(tmp_path / "m.pt")
    assert ck["families"] == list(FAMILIES)
    assert np.allclose(predict(m2, val_seqs[0], "cpu")[0], ps, atol=1e-6)


def test_selection_on_loss_still_available():
    seqs = [fake_seq(60, s) for s in range(3)]
    info = train(make_model(), seqs, seqs[:1], {"crop_s": 20, "batch_size": 4, "steps_per_epoch": 2,
                                                "max_epochs": 3, "select_on": "loss"}, "cpu", log=lambda *_: None)
    hist = info["history"]
    assert info["best_score"] == -min(h["val_loss"] for h in hist)


def test_audio_context_relative_to_song():
    from solodetection.baselines.zero_shot import AUDIOSET_CLASSES
    from solodetection.features.audio.context import N_FEATURES, NAMES, VOICE, audio_context

    labels = [c for fam in FAMILIES for c in AUDIOSET_CLASSES[fam]] + list(VOICE) + ["Music"]
    T = 200
    probs = np.full((T, len(labels)), 0.1)
    probs[:, labels.index("Piano")] = 0.8                 # piano fort tout le morceau
    probs[80:120, labels.index("Saxophone")] = 0.6        # le sax monte pendant le solo
    probs[:80, labels.index("Singing")] = 0.9             # chant au début seulement
    X = audio_context(probs, labels)
    assert X.shape == (T, N_FEATURES) and len(NAMES) == N_FEATURES == 21 and X.dtype == np.float32
    col = NAMES.index
    assert X[100, col("rel_saxophone")] > 1.5 and X[10, col("rel_saxophone")] < 0   # actif 20 % du temps : z = 2
    assert abs(X[100, col("rel_claviers")]) < 1e-6        # constant sur le morceau : z = 0, pas « fort »
    assert X[10, col("voice_singing")] == np.float32(0.9) and X[100, col("rel_singing")] < 0


def test_model_with_context_modality_has_no_input_layernorm():
    m = SoloDetector(["panns", "panns_ctx"], len(FAMILIES), input_dims={"panns": 6}, proj_dim=8, hidden=8)
    assert isinstance(m.proj["panns_ctx"].net[0], torch.nn.Identity)
    assert isinstance(m.proj["panns"].net[0], torch.nn.LayerNorm)
    assert m.config()["input_dims"]["panns_ctx"] == 21
    x = {"panns": torch.randn(2, 30, 6), "panns_ctx": torch.randn(2, 30, 21)}
    solo, inst = m(x, torch.tensor([30, 20]))
    assert solo.shape == (2, 30) and inst.shape == (2, 30, len(FAMILIES))


def test_position_features_and_pos_modality():
    from solodetection.data.dataset import make_sequence, position_features, sample_batch

    p = position_features(600, 0.5)                      # vidéo de 300 s
    assert p.shape == (600, 4) and p.dtype == np.float32
    assert p[0, 0] == np.float32(0.25 / 30) and p[0, 1] == 1.0     # début : loin de la fin
    assert p[-1, 1] == np.float32(0.25 / 30) and p[-1, 0] == 1.0   # fin : loin du début
    assert p[119, 0] == 1.0                                         # 59,75 s > 30 s : saturé
    assert np.isclose(p[119, 2], 59.75 / 120)                      # horizon 120 s : pas encore saturé
    assert position_features(0).shape == (0, 4)

    rng = np.random.default_rng(0)
    raw = {"panns": rng.standard_normal((50, 6)).astype(np.float32),
           "panns_probs": rng.random((48, 5)).astype(np.float32)}  # 2 fenêtres de moins : coupe à 48
    s = make_sequence("v", raw, ["panns", "pos"], None, rec([(5.0, 10.0, "piano")]))
    assert list(s.feats) == ["panns", "pos"] and len(s) == 48
    assert np.array_equal(s.feats["pos"], position_features(48))
    # un extrait garde la position dans la vidéo ENTIÈRE (pas « début d'extrait = début de vidéo »)
    b = sample_batch([s], 4, crop=10, rng=np.random.default_rng(3))
    first = b["feats"]["pos"][:, 0, 0]
    assert (first > 0.25 / 30).any()

    m = SoloDetector(["panns", "pos"], len(FAMILIES), input_dims={"panns": 6}, proj_dim=8, hidden=8)
    assert isinstance(m.proj["pos"].net[0], torch.nn.Identity) and m.config()["input_dims"]["pos"] == 4
    solo, inst = m({"panns": torch.randn(2, 30, 6), "pos": torch.rand(2, 30, 4)}, torch.tensor([30, 20]))
    assert solo.shape == (2, 30)


def test_gt_segments_and_full_batch():
    r = rec([(30.0, 40.0, "piano"), (5.0, 10.0, "saxophone")])
    assert gt_segments(r) == [(5.0, 10.0, 1), (30.0, 40.0, 2)]
    b = full_batch(fake_seq(33, 0))
    assert b["feats"]["mert"].shape == (1, 33, 3, DIMS["mert"]) and b["lengths"].tolist() == [33]


# --- baseline régression logistique ----------------------------------------------------------
def test_logistic_baseline_learns_solo_and_instrument():
    from solodetection.baselines.logistic import fit_logistic, window_features

    rng = np.random.default_rng(0)
    K, seqs = len(FAMILIES), []
    for v in range(6):
        T, y, inst = 200, np.zeros(200, np.uint8), np.full(200, -1, np.int64)
        y[60:140] = 1; inst[60:140] = v % 2                      # solo, famille 0 ou 1
        mert = rng.standard_normal((T, 13, DIMS["mert"])).astype(np.float16)
        panns = rng.standard_normal((T, DIMS["panns"])).astype(np.float32)
        mert[y == 1, :, 0] += 2.0                                # signal « solo » dans MERT
        panns[inst >= 0, 0] += np.where(inst[inst >= 0] == 0, 2.0, -2.0)   # signal instrument
        seqs.append(Sequence(f"v{v}", {"mert": mert, "panns": panns}, y, np.ones(T, bool), inst))
    assert window_features(seqs[0]).shape == (200, DIMS["mert"] + DIMS["panns"])
    assert window_features(seqs[0], context_s=8.0).shape == (200, 2 * (DIMS["mert"] + DIMS["panns"]))
    for ctx in (0.0, 8.0):
        model = fit_logistic(seqs[:4], K, context_s=ctx, C=1.0)
        for s in seqs[4:]:
            ps, pi = model.predict(s)
            assert ps.shape == (200,) and pi.shape == (200, K) and np.allclose(pi.sum(1), 1, atol=1e-5)
            assert average_precision(ps, s.y) > 0.9
            assert (pi[s.inst >= 0].mean(0).argmax()) == s.inst[100]
            assert pi[:, 2:].max() == 0                          # familles absentes du train : 0


def test_song_norm_centers_audio_per_video_only():
    from solodetection.data.dataset import make_sequence, song_normalize

    rng = np.random.default_rng(1)
    T = 50
    raw = {"mert": (5 + 3 * rng.standard_normal((T, 13, 4))).astype(np.float16),
           "panns": (2 + rng.standard_normal((T, 6))).astype(np.float32),
           "panns_ctx": rng.standard_normal((T, 21)).astype(np.float32)}
    x = song_normalize(raw["panns"])
    assert x.dtype == np.float32 and np.allclose(x.mean(0), 0, atol=1e-5) and np.allclose(x.std(0), 1, atol=1e-2)
    assert song_normalize(raw["mert"]).dtype == np.float16
    assert np.allclose(song_normalize(np.ones((T, 3), np.float32)), 0)           # dimension constante : pas de NaN
    s = make_sequence("v", raw, ["mert", "panns", "panns_ctx"], None, song_norm=True)
    assert abs(float(s.feats["mert"].astype(np.float32).mean())) < 1e-2
    assert np.array_equal(s.feats["panns_ctx"], raw["panns_ctx"])               # déjà relatif : inchangé
    s0 = make_sequence("v", raw, ["panns"], None)
    assert np.array_equal(s0.feats["panns"], raw["panns"])                       # défaut : inchangé


def test_start_crops():
    from solodetection.data.dataset import make_sequence, sample_batch

    rng = np.random.default_rng(0)
    s = make_sequence("v", {"panns": rng.standard_normal((400, 6)).astype(np.float32)}, ["panns", "pos"], None,
                      rec([(5.0, 10.0, "piano")]))
    starts = lambda b: b["feats"]["pos"][:, 0, 0]                    # 1re fenêtre de chaque extrait
    first = np.float32(0.25 / 30)
    b0 = sample_batch([s], 200, crop=20, rng=np.random.default_rng(1))
    assert (starts(b0) == first).mean() < 0.05                      # tirage uniforme : presque jamais au début
    b1 = sample_batch([s], 200, crop=20, rng=np.random.default_rng(1), start_p=0.5)
    assert 0.35 < (starts(b1) == first).mean() < 0.65
    assert (sample_batch([s], 8, crop=20, rng=np.random.default_rng(1), start_p=1.0)["feats"]["pos"][:, 0, 0]
            == first).all()
    # start_p = 0 : exactement les mêmes extraits qu'avant l'option
    old = sample_batch([s], 8, crop=20, rng=np.random.default_rng(5))
    new = sample_batch([s], 8, crop=20, rng=np.random.default_rng(5), start_p=0.0)
    assert np.array_equal(old["feats"]["pos"], new["feats"]["pos"])
