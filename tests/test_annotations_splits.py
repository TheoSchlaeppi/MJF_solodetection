"""Tests de lecture du CSV d'annotations et du découpage train/val/test."""

import pytest

from solodetection.data.annotations import Recording, load_recordings, timecode_to_seconds
from solodetection.data.splits import dev_folds, split_recordings
from solodetection.utils.paths import feature_file, repo_path

HEADER = ('"recording_key","recording_artist","recording_title","recording_year","recording_instrument",'
          '"recording_tc_in","recording_tc_out","recording_comment","video_filename","audio_filename",'
          '"period","split","fold"\n')


def _row(key, tc_in, tc_out, split, fold, inst="piano"):
    return (f'"{key}","A","T","1985","{inst}","{tc_in}","{tc_out}","","{key}.mp4","{key}.mp4.wav",'
            f'"1970-1989","{split}","{fold}"\n')


@pytest.fixture
def csv_path(tmp_path):
    p = tmp_path / "split.csv"
    p.write_text(
        "﻿" + HEADER
        + _row("k1", "00:00:10:00", "00:00:20:12", "dev", 0)
        + _row("k1", "00:01:00:00", "00:01:30:00", "dev", 0, "saxophone")
        + _row("k2", "00:00:05:00", "00:00:15:00", "dev", 1)
        + _row("k3", "00:00:00:00", "00:00:30:00", "test", ""),
        encoding="utf-8",
    )
    return p


def test_timecode_to_seconds():
    assert timecode_to_seconds("00:01:02:00") == 62
    assert timecode_to_seconds("01:00:00:12") == pytest.approx(3600.48)
    assert timecode_to_seconds("00:00:05") == 5


def test_load_groups_solos_by_file(csv_path):
    recs = load_recordings(csv_path)
    assert [r.recording_key for r in recs] == ["k1", "k2", "k3"]
    k1 = recs[0]
    assert len(k1.solos) == 2 and k1.solos[1].instrument == "saxophone"
    assert k1.solos[0].end_s == pytest.approx(20.48)
    assert recs[2].split == "test" and recs[2].fold is None


def test_split_by_fold(csv_path):
    recs = load_recordings(csv_path)
    assert dev_folds(recs) == [0, 1]
    s = split_recordings(recs, val_fold=1)
    assert [r.recording_key for r in s["train"]] == ["k1"]
    assert [r.recording_key for r in s["val"]] == ["k2"]
    assert [r.recording_key for r in s["test"]] == ["k3"]
    final = split_recordings(recs, val_fold=None)
    assert len(final["train"]) == 2 and final["val"] == []
    with pytest.raises(ValueError):
        split_recordings(recs, val_fold=7)


def test_excluded_videos_are_in_no_split():
    def rec(name, split, fold):
        return Recording(name, "a", "t", 2000, name, name + ".wav", "2000-2009", split, fold)

    recs = [rec("a", "dev", 0), rec("b", "dev", 1), rec("c", "exclu", 1), rec("d", "test", None)]
    for fold in (0, 1, None):
        out = split_recordings(recs, fold)
        assert sorted(r.video_filename for rs in out.values() for r in rs) == ["a", "b", "d"]


def test_feature_file_name(tmp_path):
    assert feature_file(tmp_path, "mert/MERT-v1-95M", "a b.mp4.wav") == tmp_path / "mert/MERT-v1-95M/a b.mp4.npz"


def test_real_split_csv_has_no_leakage():
    """Le CSV du repo : chaque concert dans un seul groupe, test séparé du dev."""
    path = repo_path("annotations/solos_timecodes_split.csv")
    if not path.exists():
        pytest.skip("CSV de split absent")
    recs = load_recordings(path)
    groups = {}
    for r in recs:
        groups.setdefault(r.recording_key, set()).add((r.split, r.fold))
    assert all(len(g) == 1 for g in groups.values())
    assert all(s.end_s > s.start_s for r in recs for s in r.solos)
