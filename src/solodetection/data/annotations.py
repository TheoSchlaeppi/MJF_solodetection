"""Reading of the timecode CSV (annotations/solos_timecodes_split.csv).

One CSV row = one solo. Rows are grouped by video/audio file to build a `Recording`:
its solos (in seconds) and its split group (test/dev split, cross-validation fold, period).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_FPS = 25.0  # images/s des timecodes HH:MM:SS:FF (PAL)


def timecode_to_seconds(tc: str, fps: float = DEFAULT_FPS) -> float:
    """'HH:MM:SS:FF' (or 'HH:MM:SS') -> seconds."""
    parts = [int(p) for p in tc.strip().replace("-", ":").split(":")]
    h, m, s = parts[:3]
    frames = parts[3] if len(parts) > 3 else 0
    return h * 3600 + m * 60 + s + frames / fps


@dataclass
class Solo:
    start_s: float
    end_s: float
    instrument: str


@dataclass
class Recording:
    recording_key: str
    artist: str
    title: str
    year: int
    video_filename: str
    audio_filename: str
    period: str
    split: str  # "test", "dev", "train" (données ajoutées, toujours en train) ou "exclu"
    fold: int | None  # fold de validation croisée (None pour le test)
    solos: list[Solo] = field(default_factory=list)


def load_recordings(csv_path: str | Path, fps: float = DEFAULT_FPS) -> list[Recording]:
    """One `Recording` per audio file, in order of appearance in the CSV."""
    recs: dict[str, Recording] = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["audio_filename"]
            if key not in recs:
                fold = row.get("fold", "").strip()
                recs[key] = Recording(
                    recording_key=row["recording_key"],
                    artist=row["recording_artist"],
                    title=row["recording_title"],
                    year=int(row["recording_year"]),
                    video_filename=row["video_filename"],
                    audio_filename=row["audio_filename"],
                    period=row.get("period", ""),
                    split=row.get("split", "").strip(),
                    fold=int(fold) if fold else None,
                )
            if not row["recording_tc_in"].strip():   # vidéo sans solo : une ligne sans timecodes
                continue
            recs[key].solos.append(
                Solo(
                    start_s=timecode_to_seconds(row["recording_tc_in"], fps),
                    end_s=timecode_to_seconds(row["recording_tc_out"], fps),
                    instrument=row["recording_instrument"],
                )
            )
    return list(recs.values())
