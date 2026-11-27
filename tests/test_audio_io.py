"""Chargement audio via ffmpeg, y compris des fichiers que libsndfile refuse."""

import shutil
import subprocess

import numpy as np
import pytest

from solodetection.features.audio.io import load_audio, load_audio_ffmpeg

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")


def _make(path, codec_args, seconds=3, rate=44100, channels=2):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y",
         "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={rate}:duration={seconds}",
         "-ac", str(channels), *codec_args, str(path)],
        check=True,
    )


def test_aac_disguised_as_wav(tmp_path):
    """Un fichier AAC/MP4 nommé .mp4.wav : libsndfile échoue, ffmpeg le décode."""
    import soundfile as sf

    path = tmp_path / "concert.mp4.wav"
    _make(path, ["-c:a", "aac", "-f", "mp4"])
    with pytest.raises(Exception):
        sf.SoundFile(path)
    wav = load_audio(path, 24_000)
    assert wav.dtype == np.float32 and wav.ndim == 1
    assert abs(len(wav) / 24_000 - 3.0) < 0.1
    assert 0.1 < np.abs(wav).max() <= 1.0


def test_plain_wav_resampled_to_mono(tmp_path):
    path = tmp_path / "plain.wav"
    _make(path, ["-c:a", "pcm_s16le"], seconds=2, rate=48000)
    wav = load_audio_ffmpeg(path, 32_000)
    assert len(wav) == pytest.approx(64_000, abs=100)


def test_unreadable_file_raises(tmp_path):
    path = tmp_path / "garbage.wav"
    path.write_bytes(b"not audio at all")
    with pytest.raises(RuntimeError):
        load_audio_ffmpeg(path, 24_000)


def test_decoding_errors_are_not_silent(tmp_path):
    """Un fichier AAC dont le flux est corrompu : ffmpeg sort parfois avec 0, on doit quand même échouer."""
    path = tmp_path / "corrupt.aac"
    _make(path, ["-c:a", "aac", "-f", "adts"], seconds=3)
    data = bytearray(path.read_bytes())
    rng = np.random.default_rng(0)
    for i in rng.integers(200, len(data), size=400):
        data[i] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(RuntimeError):
        load_audio_ffmpeg(path, 24_000)


def test_audio_track_of_a_video(tmp_path):
    """L'audio est lu directement dans une vidéo .mp4 (piste vidéo ignorée)."""
    path = tmp_path / "concert.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y",
         "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=2",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
         "-c:v", "mpeg4", "-c:a", "aac", "-ac", "2", "-shortest", str(path)],
        check=True,
    )
    wav = load_audio(path, 24_000)
    assert abs(len(wav) / 24_000 - 2.0) < 0.1
    assert np.abs(wav).max() > 0.1
