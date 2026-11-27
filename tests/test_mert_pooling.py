"""Tests de l'agrégation MERT par fenêtre, sur données synthétiques (sans modèle ni dataset)."""

import numpy as np

from solodetection.features.audio.mert import MERT_HOP, MERT_SR, finalize_windows, pool_frames_to_windows
from solodetection.features.windowing import n_windows


def test_n_windows():
    assert n_windows(10.0, 0.5) == 20
    assert n_windows(10.1, 0.5) == 21
    assert n_windows(0.1, 0.5) == 1


def test_chunks_with_context_match_single_pass():
    """Découper en morceaux avec contexte doit donner les mêmes moyennes qu'un passage unique."""
    duration, window_s, L, D = 7.3, 0.5, 2, 3
    n_frames = int(duration * MERT_SR / MERT_HOP)
    times = (np.arange(n_frames) + 0.5) * MERT_HOP / MERT_SR
    frames = np.stack([np.stack([times * (l + 1) + d for d in range(D)], -1) for l in range(L)], 1)
    n_win = n_windows(duration, window_s)

    ref_s, ref_c = np.zeros((n_win, L, D)), np.zeros(n_win, dtype=int)
    pool_frames_to_windows(frames, times, 0.0, duration, ref_s, ref_c, window_s)

    s, c = np.zeros((n_win, L, D)), np.zeros(n_win, dtype=int)
    chunk, ctx = 2.0, 0.7
    start = 0.0
    while start < duration:
        end = min(start + chunk, duration)
        seg = (times >= start - ctx) & (times < end + ctx)
        pool_frames_to_windows(frames[seg], times[seg], start, end, s, c, window_s)
        start = end

    np.testing.assert_array_equal(c, ref_c)
    np.testing.assert_allclose(finalize_windows(s, c), finalize_windows(ref_s, ref_c))


def test_window_mean_value():
    times = np.array([0.1, 0.2, 0.6, 1.4])
    frames = np.array([1.0, 3.0, 5.0, 7.0])[:, None, None]
    s, c = np.zeros((3, 1, 1)), np.zeros(3, dtype=int)
    pool_frames_to_windows(frames, times, 0.0, 1.5, s, c, 0.5)
    out = finalize_windows(s, c)[:, 0, 0]
    # fenêtre 0 : moyenne(1, 3) ; fenêtre 1 : 5 ; fenêtre 2 : 7
    np.testing.assert_allclose(out, [2.0, 5.0, 7.0])


def test_empty_window_is_forward_filled():
    s = np.array([[[4.0]], [[0.0]]])
    c = np.array([2, 0])
    np.testing.assert_allclose(finalize_windows(s, c)[:, 0, 0], [2.0, 2.0])
