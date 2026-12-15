import numpy as np

from solodetection.inference.postprocess import DecodeParams
from solodetection.inference.segment_scorer import (Candidate, candidates, label, segment_features, select,
                                                    to_segments)

W = 0.5


def _probs(T=400, solos=((100, 200),), k=7, fam=0):
    p = np.full(T, 0.05)
    inst = np.full((T, k), 1.0 / k)
    for a, b in solos:
        p[a:b] = 0.9
        inst[a:b] = 0.01
        inst[a:b, fam] = 1 - 0.01 * (k - 1)
    return p, inst


def test_select_keeps_best_non_overlapping_set():
    # un long candidat contre deux moitiés mieux notées : les deux moitiés gagnent
    cands = [Candidate(0, 100), Candidate(0, 50), Candidate(50, 100)]
    keep = select(cands, np.array([0.7, 0.6, 0.6]), 0.3, W)
    assert keep == [1, 2]
    # le long candidat très bien noté gagne contre deux moitiés faibles
    keep = select(cands, np.array([0.95, 0.4, 0.4]), 0.3, W)
    assert keep == [0]


def test_select_threshold_and_tolerance():
    cands = [Candidate(0, 40), Candidate(39, 80), Candidate(200, 220)]
    assert select(cands, np.array([0.8, 0.8, 0.2]), 0.5, W) == [0, 1]     # 1 fenêtre de chevauchement tolérée
    assert select(cands, np.array([0.8, 0.8, 0.2]), 0.5, W, overlap_tol_s=0.0) in ([0], [1])
    assert select(cands, np.array([0.1, 0.1, 0.1]), 0.5, W) == []


def test_to_segments_cuts_overlap_in_the_middle():
    cands = [Candidate(0, 42), Candidate(38, 80)]
    p, inst = _probs(100, ((0, 80),))
    segs = to_segments(cands, [0, 1], np.array([0.9, 0.9]), inst, W)
    assert segs[0].end_s == segs[1].start_s == 20.0


def test_candidates_find_the_solo_and_merge_duplicates():
    p, inst = _probs()
    params = [DecodeParams(threshold=t, smooth_s=1.0, min_solo_s=4.0, min_gap_s=2.0) for t in (0.3, 0.5, 0.7)]
    cands = candidates(p, inst, W, params=params)
    assert len(cands) == 1 and cands[0].votes == 3
    assert label(cands[0], [(50.0, 100.0, 0)], W) == 1
    assert label(cands[0], [(150.0, 190.0, 0)], W) == 0


def test_segment_features_are_sensible():
    p, inst = _probs(solos=((100, 200),))
    good = segment_features(Candidate(100, 200), p, inst, W)
    shifted = segment_features(Candidate(150, 250), p, inst, W)
    assert good["duree_s"] == 50.0 and good["p_moy"] > 0.85 and good["inst_stable"] == 1.0
    assert good["contraste"] > shifted["contraste"]
    assert good["pente_debut"] > 0.5 and good["pente_fin"] > 0.5
    # deux instruments dans le même candidat : la différence entre les moitiés monte
    p2, inst2 = _probs(solos=((100, 150),), fam=0)
    _, inst_b = _probs(solos=((150, 200),), fam=1)
    inst2[150:200], p2[150:200] = inst_b[150:200], 0.9
    fused = segment_features(Candidate(100, 200), p2, inst2, W)
    assert fused["inst_moitie_diff"] > 1.0 > good["inst_moitie_diff"]


def test_segment_features_with_context_keys_are_stable():
    p, inst = _probs()
    rng = np.random.default_rng(0)
    ctx = {"mert": rng.normal(size=(400, 16)), "panns": rng.random((400, 14)),
           "video": rng.random((400, 2)), "video_keys": ["main_area", "zoom_rate"]}
    a = segment_features(Candidate(100, 200), p, inst, W, ctx)
    b = segment_features(Candidate(0, 10), p, inst, W, ctx)
    assert list(a) == list(b) and all(np.isfinite(list(a.values())))
