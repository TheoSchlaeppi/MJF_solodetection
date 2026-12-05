"""Lecture du CSV de timecodes (annotations/solos_timecodes_split.csv).

Une ligne du CSV = un solo. On regroupe les lignes par fichier vidéo/audio pour
obtenir une `Recording` : ses solos (en secondes) et son groupe de découpage
(split test/dev, fold de validation croisée, période).

Une vidéo SANS solo est décrite par une seule ligne aux timecodes vides
(recording_tc_in et recording_tc_out) : elle donne une `Recording` sans solo, qui
compte en entraînement et en évaluation (toute détection y est un faux positif).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_FPS = 25.0  # images/s des timecodes HH:MM:SS:FF (PAL)


def timecode_to_seconds(tc: str, fps: float = DEFAULT_FPS) -> float:
    """'HH:MM:SS:FF' (ou 'HH:MM:SS') -> secondes."""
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
    split: str  # "test" ou "dev"
    fold: int | None  # fold de validation croisée (None pour le test)
    solos: list[Solo] = field(default_factory=list)


def load_recordings(csv_path: str | Path, fps: float = DEFAULT_FPS) -> list[Recording]:
    """Une `Recording` par fichier audio, dans l'ordre d'apparition du CSV."""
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
            if not row["recording_tc_in"].strip() and not row["recording_tc_out"].strip():
                continue   # vidéo sans solo
            recs[key].solos.append(
                Solo(
                    start_s=timecode_to_seconds(row["recording_tc_in"], fps),
                    end_s=timecode_to_seconds(row["recording_tc_out"], fps),
                    instrument=row["recording_instrument"],
                )
            )
    return list(recs.values())
