"""Semi-HMM: Viterbi compared with an exhaustive search, and simple musical cases."""

import itertools

import numpy as np
import pytest

from solodetection.inference.semi_hmm import (
    PARAMS_FILE, SemiHMMParams, decode_semi_hmm, fit_prior, load_semi_hmm, save_semi_hmm, viterbi,
)

K = 3
VIDEOS = [([(20, 70, 0), (70, 130, 1), (160, 200, 2)], 300.0), ([(30, 90, 1), (120, 170, 0)], 260.0)]


@pytest.fixture
def prior():
    return fit_prior(VIDEOS, K)


def make(spans, T=400, hi=0.9, lo=0.05):
    """spans: [(start, end, family)] in 0.5 s windows."""
    ps, pi = np.full(T, lo), np.full((T, K), 1 / K)
    for a, b, k in spans:
        ps[a:b] = hi
        pi[a:b] = 0.05
        pi[a:b, k] = 0.9
    return ps, pi


def test_prior(prior):
    assert prior.chain == pytest.approx(2 / 7)           # 1 enchaînement sur 5 solos, lissé
    assert prior.family.sum() == pytest.approx(1)
    assert np.allclose(prior.follow.sum(1), 1)
    assert 40 < np.exp(prior.log_mean) < 60
    with pytest.raises(ValueError):
        fit_prior([([], 100.0)], K)


def score(path, e0, e1, prior, cost):
    """Score of a segmentation [(a, b, state)], state -1 = outside solo (a single step per outside-solo element)."""
    h, prev, s = prior.rate_per_s, -1, 0.0
    for a, b, k in path:
        if k < 0:
            s += e0[a] + (np.log1p(-h) if prev < 0 else np.log1p(-prior.chain))
        else:
            s += (np.log(h * prior.family[k]) if prev < 0 else np.log(prior.chain * prior.follow[prev, k]))
            z = (np.log(b - a) - prior.log_mean) / prior.log_std
            s += e1[a:b, k].sum() - 0.5 * z * z - np.log((b - a) * prior.log_std * np.sqrt(2 * np.pi)) - cost
        prev = k
    return s


def paths(a, T):
    if a == T:
        yield []
        return
    for b, k in [(a + 1, -1)] + list(itertools.product(range(a + 1, T + 1), range(2))):
        for rest in paths(b, T):
            yield [(a, b, k)] + rest


def test_viterbi_matches_brute_force():
    rng = np.random.default_rng(0)
    pr = fit_prior([([(0, 2, 0), (2, 5, 1), (8, 10, 0)], 14.0)], 2)
    every = list(paths(0, 6))
    n_solos = 0
    for _ in range(15):
        e0, e1 = rng.normal(0, 2, 6), rng.normal(0, 2, (6, 2))
        best = max(score(p, e0, e1, pr, 0.3) for p in every)
        got = viterbi(e0, e1, pr, 1.0, 0.3)
        inside = {t for a, b, _ in got for t in range(a, b)}
        path = sorted(got + [(t, t + 1, -1) for t in range(6) if t not in inside])
        # On compare les scores : deux découpages différents peuvent être optimaux à égalité.
        assert score(path, e0, e1, pr, 0.3) == pytest.approx(best)
        n_solos += len(got)
    assert n_solos > 0


def test_single_solo_and_silence(prior):
    segs = decode_semi_hmm(*make([(100, 220, 1)]), prior)
    assert [(s.start_s, s.end_s, s.family) for s in segs] == [(50, 110, 1)]
    assert decode_semi_hmm(*make([]), prior) == []
    assert decode_semi_hmm(np.zeros(0), np.zeros((0, K)), prior) == []


def test_chained_solos_split_at_instrument_change(prior):
    segs = decode_semi_hmm(*make([(80, 180, 0), (180, 300, 1)]), prior)
    assert [(s.start_s, s.end_s, s.family) for s in segs] == [(40, 90, 0), (90, 150, 1)]


def test_short_glitches_are_ignored(prior):
    ps, pi = make([(100, 220, 1)])
    ps[150:154] = 0.1                 # trou de 2 s dans le solo
    pi[180:184] = [0.9, 0.05, 0.05]   # instrument qui clignote 2 s
    ps[300:304] = 0.9                 # fausse alerte de 2 s
    segs = decode_semi_hmm(ps, pi, prior)
    assert [(s.start_s, s.end_s, s.family) for s in segs] == [(50, 110, 1)]


def test_odd_length_and_solo_until_the_end(prior):
    ps, pi = make([(301, 401, 2)], T=401)
    segs = decode_semi_hmm(ps, pi, prior, SemiHMMParams(evidence=0.5))
    assert len(segs) == 1 and segs[0].family == 2 and segs[0].end_s == 200.5


def test_save_load_gives_same_decoding(prior, tmp_path):
    params = SemiHMMParams(evidence=0.5, bias=1.5, inst_weight=1.5, solo_cost=7.0)
    save_semi_hmm(tmp_path / "p.json", params, prior)
    params2, prior2 = load_semi_hmm(tmp_path / "p.json")
    ps, pi = make([(80, 180, 0), (180, 300, 1)])
    assert params2 == params
    assert decode_semi_hmm(ps, pi, prior2, params2) == decode_semi_hmm(ps, pi, prior, params) != []


def test_ensemble_picks_decoder(prior, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from solodetection.inference import predictor

    (tmp_path / "fold0").mkdir()
    (tmp_path / "fold0/model.pt").touch()
    ck = {"families": list("abc"), "window_s": 0.5, "decode_params": {"min_solo_s": 4.0}}
    monkeypatch.setattr(predictor, "load_checkpoint", lambda p, d: (SimpleNamespace(modalities=["mert"]), ck))
    assert predictor.Ensemble(tmp_path).decoder == "regles"
    with pytest.raises(FileNotFoundError):
        predictor.Ensemble(tmp_path, decoder="semi_hmm")
    save_semi_hmm(tmp_path / PARAMS_FILE, SemiHMMParams(), prior)
    ens = predictor.Ensemble(tmp_path)
    assert ens.decoder == "semi_hmm"
    ps, pi = make([(100, 220, 1)])
    assert ens.segments(ps, pi) == decode_semi_hmm(ps, pi, prior)
    assert predictor.Ensemble(tmp_path, decoder="regles").decoder == "regles"
