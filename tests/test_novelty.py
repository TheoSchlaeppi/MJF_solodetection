"""Nouveauté de Foote et bonus d'enchaînement du semi-HMM."""

import numpy as np

from solodetection.inference.novelty import foote_novelty, normalize_novelty, pool
from solodetection.inference.semi_hmm import SoloPrior, decode_semi_hmm, emissions, SemiHMMParams, viterbi


def _two_blocks(T1=40, T2=40, D=16, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=D), rng.normal(size=D)
    return np.vstack([a + noise * rng.normal(size=(T1, D)), b + noise * rng.normal(size=(T2, D))])


def test_peak_at_change():
    nov = foote_novelty(_two_blocks(), half=8)
    assert len(nov) == 81
    assert int(np.argmax(nov)) == 40


def test_band_matches_full_ssm():
    """Le calcul par bande donne la même chose que la matrice d'auto-similarité complète."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 5))
    L = 4
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    xp = np.vstack([np.repeat(xn[:1], L, 0), xn, np.repeat(xn[-1:], L, 0)])
    S = xp @ xp.T
    g = np.exp(-0.5 * ((np.arange(L) + 0.5) / (0.5 * L)) ** 2)
    ref = []
    for b in range(31):
        c = b + L
        left, right = np.arange(c - 1, c - 1 - L, -1), np.arange(c, c + L)
        W = np.outer(g, g)
        v = (W * S[np.ix_(left, left)]).sum() + (W * S[np.ix_(right, right)]).sum() - 2 * (W * S[np.ix_(left, right)]).sum()
        ref.append(max(v, 0) / g.sum() ** 2)
    np.testing.assert_allclose(foote_novelty(x, L), ref, atol=1e-5)


def test_constant_is_zero_and_normalize():
    nov = foote_novelty(np.ones((20, 3)), half=3)
    assert np.allclose(nov, 0)
    assert np.allclose(normalize_novelty(nov), 0)
    n = normalize_novelty(np.array([0.0, 1.0, 2.0, 4.0]), q=100)
    assert n.max() == 1.0 and n.min() == 0.0


def test_pool():
    np.testing.assert_allclose(pool(np.arange(5.0)[:, None], 2)[:, 0], [0.5, 2.5, 4.0])


def _prior():
    K = 2
    return SoloPrior(log_mean=np.log(40.0), log_std=0.5, rate_per_s=0.01, chain=0.3,
                     family=np.full(K, 0.5), follow=np.full((K, K), 0.5))


def test_chain_bonus_splits_same_family():
    """Deux solos de la même famille collés : sans bonus un seul solo, avec un bonus fort à la frontière, deux."""
    T = 80
    p_solo = np.full(T, 0.95)
    p_inst = np.tile([0.9, 0.1], (T, 1))
    P = SemiHMMParams(evidence=0.5)
    e0, e1 = emissions(p_solo, p_inst, P)
    plain = viterbi(e0, e1, _prior(), step_s=1.0)
    bonus = np.zeros(T + 1)
    bonus[40] = 20.0
    split = viterbi(e0, e1, _prior(), step_s=1.0, chain_bonus=bonus)
    assert len(plain) == 1
    assert [(a, b) for a, b, _ in split] == [(0, 40), (40, 80)]


def test_zero_weight_is_unchanged():
    rng = np.random.default_rng(3)
    p_solo = rng.uniform(size=200)
    p_inst = rng.dirichlet(np.ones(2), size=200)
    nov = rng.uniform(size=101)
    a = decode_semi_hmm(p_solo, p_inst, _prior())
    b = decode_semi_hmm(p_solo, p_inst, _prior(), novelty=nov, novelty_weight=0.0)
    assert [(s.start_s, s.end_s, s.family) for s in a] == [(s.start_s, s.end_s, s.family) for s in b]
