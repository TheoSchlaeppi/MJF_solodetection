"""Association des noms du CSV aux fichiers audio, y compris avec des accents encodés différemment."""

import importlib.util
import unicodedata

from solodetection.utils.paths import repo_path

_spec = importlib.util.spec_from_file_location("extract_audio_features", repo_path("scripts/extract_audio_features.py"))
eaf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eaf)


def test_matches_nfd_filenames_and_subfolders(tmp_path):
    name = "André «Dédé» Ceccarelli - D’Angelo.mp4.wav"
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / unicodedata.normalize("NFD", name)).write_bytes(b"")
    (tmp_path / "plain.wav").write_bytes(b"")
    found, missing = eaf.find_audio_files(tmp_path, [name, "plain.wav", "absent.wav"])
    assert set(found) == {name, "plain.wav"}
    assert missing == ["absent.wav"]


def test_missing_dir(tmp_path):
    found, missing = eaf.find_audio_files(tmp_path / "nope", ["a.wav"])
    assert found == {} and missing == ["a.wav"]
