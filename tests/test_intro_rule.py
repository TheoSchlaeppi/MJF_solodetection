"""Intro/solo rule: a solo predicted at the very beginning (<= 15 s) that touches no annotated solo is not a false
alarm in the "with intros" score. The strict score does not change."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from solodetection.evaluation.metrics import (  # noqa: E402
    INTRO_START_S, aggregate_segments, is_intro_solo, match_segments,
)


def seg(a, b, fam=0):
    return SimpleNamespace(start_s=a, end_s=b, family=fam)


def test_threshold():
    assert INTRO_START_S == 15.0
    assert is_intro_solo(0.0) and is_intro_solo(15.0) and not is_intro_solo(15.5)


def test_intro_not_counted_strict_unchanged():
    gt = [(60.0, 100.0, 0)]
    pred = [seg(0, 24), seg(60, 100), seg(200, 230)]
    st = match_segments(pred, gt)
    assert st["n_pred"] == 3 and st["tp"] == 1 and st["n_intro"] == 1      # strict: 3 predicted
    a = aggregate_segments([st])
    assert a["precision"] == pytest.approx(1 / 3)                            # strict unchanged
    assert a["precision_intro"] == pytest.approx(1 / 2)                      # the intro does not count
    assert a["f1_inst_intro"] == pytest.approx(2 / (2 + 1))                  # tp 1, n_pred 2, n_gt 1
    assert a["f1_inst"] == pytest.approx(2 / (3 + 1))


def test_long_prediction_starting_early_is_excused():
    # no duration limit: only the start matters (the excused count is shown)
    assert match_segments([seg(7, 120)], [(300.0, 360.0, 0)])["n_intro"] == 1


def test_late_start_is_a_false_alarm():
    assert match_segments([seg(16, 40)], [])["n_intro"] == 0


def test_touching_annotated_solo_stays_error():
    # starts at the beginning but overlaps an annotated solo without matching it (badly split): still an error
    st = match_segments([seg(0, 100)], [(30.0, 45.0, 0)])
    assert st["tp"] == 0 and st["n_intro"] == 0


def test_matched_solo_at_start_is_true_positive():
    st = match_segments([seg(0, 40)], [(0.0, 42.0, 0)])
    assert st["tp"] == 1 and st["n_intro"] == 0


def test_missed_solo_at_start_still_missed():
    # one-way rule: a real solo at the start that is not found stays a missed solo
    a = aggregate_segments([match_segments([], [(0.0, 30.0, 0)])])
    assert a["recall"] == 0 and a["f1_intro"] == 0


def test_old_stats_without_n_intro():
    a = aggregate_segments([{"tp": 1, "tp_inst": 1, "n_pred": 2, "n_gt": 2, "onset_err": [], "offset_err": []}])
    assert a["n_intro"] == 0 and a["f1_intro"] == a["f1"]
