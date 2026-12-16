"""Nouveauté de Foote (bornes candidates du juge XGBoost)."""

import numpy as np

from solodetection.inference.novelty import foote_novelty, normalize_novelty, pool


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
