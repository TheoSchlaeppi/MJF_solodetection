import math

from solodetection.evaluation.boundaries import error_profile, hit_rate, match_boundaries, prf, signed_errors


def test_match_is_one_to_one_closest_first():
    # two predictions near the same annotation: only the closest counts
    assert match_boundaries([10.0, 11.0], [10.5, 30.0], 3.0) in ([(0, 0)], [(1, 0)])
    assert match_boundaries([10.0, 12.0], [11.9, 30.0], 3.0) == [(1, 0)]
    assert match_boundaries([10.0], [13.5], 3.0) == []


def test_closest_first_beats_greedy_order():
    # 20 -> 22.5 (2.5) and 24 -> 22.5 (1.5): 24 takes 22.5, 20 takes 18 (2.0)
    m = sorted(match_boundaries([20.0, 24.0], [18.0, 22.5], 3.0))
    assert m == [(0, 0), (1, 1)]


def test_prf_over_videos():
    s = prf([hit_rate([10.0, 50.0], [11.0], 3.0), hit_rate([], [5.0], 3.0)])
    assert (s["tp"], s["n_pred"], s["n_ref"]) == (1, 2, 2)
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["f1"] == 0.5
    assert math.isnan(prf([hit_rate([], [], 3.0)])["f1"])


def test_signed_errors_and_profile():
    e = signed_errors([100.0, 208.0], [99.0, 200.0, 400.0])
    assert e == [1.0, 8.0, None]
    p = error_profile(e + [-6.0], tol=3.0)
    assert (p["n"], p["ok"], p["late"], p["early"], p["none"]) == (4, 1, 1, 1, 1)
    assert p["median_signed_s"] == 1.0
