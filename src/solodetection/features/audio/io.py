"""Audio loading shared by all extractors (MERT at 24 kHz, PANNs at 32 kHz, ...).

Decoding uses ffmpeg when it is installed: it reads WAV files with non-standard headers (which
libsndfile rejects: "Malformed 'fmt ' chunk") and any format hidden behind the extension. All files
thus go through the same decoding and resampling. Without ffmpeg, we fall back to librosa.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np


def load_audio_ffmpeg(path: str | Path, sr: int) -> np.ndarray:
    """Decodes to mono float32 at `sr` Hz with ffmpeg."""
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    # ffmpeg can exit with code 0 after decoding errors and produce noise:
    # with -v error, any message on stderr is an error, so the file is rejected.
    errors = proc.stderr.decode(errors="replace").strip()
    if proc.returncode != 0 or errors:
        lines = errors.splitlines()
        shown = "\n".join(lines[:10]) + (f"\n... ({len(lines) - 10} more lines)" if len(lines) > 10 else "")
        raise RuntimeError(f"ffmpeg could not decode {path} cleanly:\n{shown}")
    wav = np.frombuffer(proc.stdout, dtype=np.float32)
    if wav.size == 0:
        raise RuntimeError(f"ffmpeg produced no samples for {path}")
    return wav.copy()


def load_audio_librosa(path: str | Path, sr: int) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(str(path), sr=sr, mono=True)
    return wav.astype(np.float32)


def load_audio(path: str | Path, sr: int) -> np.ndarray:
    """Mono float32 audio at `sr` Hz (ffmpeg if available, otherwise librosa)."""
    if shutil.which("ffmpeg"):
        return load_audio_ffmpeg(path, sr)
    return load_audio_librosa(path, sr)
