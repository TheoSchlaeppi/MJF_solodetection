"""NPR Music Tiny Desk concerts -> candidates to annotate (pure logic, tested; CLI: scripts/tinydesk_candidates.py).

Goal: add to TRAINING short solos inside songs (soul, R&B, funk, pop, rock), the kind the model misses on Montreux.
Tiny Desk concerts never go to validation or test: the score is still measured on Montreux only.

A concert is kept if:
1. it is a Tiny Desk concert filmed at the NPR office ("Artist: Tiny Desk Concert", "Artist: NPR Music Tiny Desk
   Concert"), not a "(Home)" version filmed elsewhere during Covid, nor Meets / globalFEST / Contest...;
2. its duration is reasonable;
3. the artist's style has solos (MusicBrainz tags), or the artist is in the list of concerts known for their solos
   (annotations/tinydesk_known.tsv), which always has the last word.

Each kept concert gets a priority: known concerts first (by group A to D of the list), then "songs" (soul, R&B, funk,
pop, rock, blues...), then instrumental jazz, which the model already handles.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# "Artist: Tiny Desk Concert", "Artist: NPR Music Tiny Desk Concert", "... From The Archives", "Holiday".
OFFICE = re.compile(r"^(?P<artist>.+?)\s*:\s*(?:npr\s+(?:music\s+)?)?(?:holiday\s+)?tiny desk concerts?"
                    r"(?:\s+from the archives)?\s*$", re.I)
HOME = re.compile(r"tiny desk \(home\)", re.I)

# MusicBrainz tags (lowercase). A tag counts if it CONTAINS one of these words: "jazz fusion" -> jazz.
SOLO_STYLES = ("jazz", "fusion", "rock", "blues", "funk", "soul", "latin", "salsa", "bossa", "samba", "gospel",
               "reggae", "afrobeat", "world", "metal", "prog", "boogie", "swing", "bebop", "country", "flamenco",
               "brazil", "mpb", "r&b", "rhythm and blues", "guitar", "big band")
NO_SOLO_STYLES = ("hip hop", "hip-hop", "rap", "trap", "electronic", "electronica", "electro", "techno", "house",
                  "edm", "dubstep", "drum and bass", "idm", "ambient", "downtempo", "trip hop", "grime", "drill",
                  "synthpop", "synth-pop")
# Songs with a band first, instrumental jazz second.
SONG_STYLES = ("soul", "r&b", "rhythm and blues", "funk", "pop", "rock", "blues", "gospel", "disco", "afrobeat",
               "reggae", "latin", "salsa", "country", "americana", "folk rock", "go-go", "motown", "neo soul")
JAZZ_STYLES = ("jazz", "fusion", "bebop", "big band", "swing", "hard bop", "post-bop", "free jazz")

KNOWN_GROUPS = {"A": "soul/funk/R&B songs", "B": "rock/blues guitar", "C": "rare families", "D": "instrumental jazz"}


@dataclass
class Known:
    """One line of annotations/tinydesk_known.tsv."""
    artist: str
    status: str          # confirmed (solo cited in a review) / probable (judging by the band)
    instrument: str
    group: str           # A, B, C, D (KNOWN_GROUPS)
    source: str = ""


@dataclass
class TDCandidate:
    video_id: str
    title: str
    duration_s: float | None
    artist: str = ""
    kind: str = ""                     # office / home / other
    style: str = "unknown"             # with_solos / no_solos / unknown
    genre: str = ""                    # song / jazz / "" (from the tags)
    tags: list[str] = field(default_factory=list)
    known: Known | None = None
    keep: bool = False
    priority: str = ""                 # 1-known-A ... 1-known-D, 2-song, 3-jazz, 4-other
    reason: str = ""                   # why the concert is dropped (empty if kept)
    warning: str = ""                  # kept, but to check (artist in the Montreux test set...)

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


def normalize(name: str) -> str:
    """"The Dixie Dregs" / "DIXIE DREGS" -> "dixie dregs" (accents, punctuation and a leading "the" removed)."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return re.sub(r"^the ", "", s)


def parse_title(title: str) -> tuple[str, str]:
    """Video title -> (artist, kind); kind = office / home / other."""
    if HOME.search(title):
        m = re.match(r"^(.+?)\s*:", title)
        return (m.group(1).strip() if m else ""), "home"
    m = OFFICE.match(title.strip())
    if not m:
        return "", "other"
    return m.group("artist").strip(), "office"


def style_from_tags(tags: dict[str, int]) -> str:
    """MusicBrainz tags {tag: votes} -> with_solos / no_solos / unknown (majority of votes)."""
    yes = sum(v for t, v in tags.items() if any(s in t for s in SOLO_STYLES))
    no = sum(v for t, v in tags.items() if any(s in t for s in NO_SOLO_STYLES))
    if yes == no == 0:
        return "unknown"
    return "with_solos" if yes > no else "no_solos"


def genre_from_tags(tags: dict[str, int]) -> str:
    """Tags {tag: votes} -> song / jazz / "" (majority of votes)."""
    song = sum(v for t, v in tags.items() if any(s in t for s in SONG_STYLES))
    jazz = sum(v for t, v in tags.items() if any(s in t for s in JAZZ_STYLES))
    if song == jazz == 0:
        return ""
    return "song" if song >= jazz else "jazz"


def montreux_test_artists(recordings) -> set[str]:
    """Normalized artists of the Montreux TEST set: a Tiny Desk concert by one of them is flagged."""
    return {normalize(r.artist) for r in recordings if r.split == "test"}


def _contains(short: str, long: str) -> bool:
    """"cory henry" is in "cory henry the funk apostles" (word by word, in this direction only: "tank" must not
    match "tank and the bangas")."""
    return bool(short) and f" {short} " in f" {long} "


def match_known(artist: str, known: list[Known]) -> Known | None:
    """Artist of the title -> entry of the known-concerts list (the longest name contained in it).

    Only the main artist counts: "The Roots feat. Bilal" is not Bilal's concert."""
    a = normalize(re.split(r"\s+(?:feat\.?|featuring|ft\.)\s+", artist, maxsplit=1, flags=re.I)[0])
    hits = [k for k in known if _contains(normalize(k.artist), a)]
    return max(hits, key=lambda k: len(k.artist)) if hits else None


def decide(c: TDCandidate, test_artists: set[str], min_s: float, max_s: float, keep_unknown_style: bool,
           keep_home: bool = False) -> TDCandidate:
    """Fills keep / priority / reason / warning. The first reason that applies is given."""
    if c.kind == "other" or not c.artist:
        c.reason = "not a Tiny Desk concert"
    elif c.kind == "home" and not keep_home:
        c.reason = "Tiny Desk (Home): filmed elsewhere, image too different"
    elif c.duration_s is not None and c.duration_s < min_s:
        c.reason = f"too short (< {min_s / 60:.0f} min)"
    elif c.duration_s is not None and c.duration_s > max_s:
        c.reason = f"too long (> {max_s / 60:.0f} min)"
    elif c.known is None and c.style == "no_solos":
        c.reason = "style without solos (" + ", ".join(c.tags[:4]) + ")"
    elif c.known is None and c.style == "unknown" and not keep_unknown_style:
        c.reason = "unknown style: to classify in the styles file"
    else:
        c.keep = True
    if c.known is not None:
        c.priority = f"1-known-{c.known.group}"
    elif c.genre == "song":
        c.priority = "2-song"
    elif c.genre == "jazz":
        c.priority = "3-jazz"
    else:
        c.priority = "4-other"
    if c.keep and any(_contains(t, normalize(c.artist)) or _contains(normalize(c.artist), t) for t in test_artists):
        c.warning = "artist in the Montreux TEST set: drop or report"
    return c


def dedupe_artists(cands: list[TDCandidate], max_per_artist: int | None) -> None:
    """At most max_per_artist kept concerts per artist (in list order, most recent first)."""
    if not max_per_artist:
        return
    seen: dict[str, int] = {}
    for c in cands:
        if not c.keep:
            continue
        a = normalize(c.artist)
        if seen.get(a, 0) >= max_per_artist:
            c.keep, c.reason = False, f"already {max_per_artist} concert(s) by this artist"
            continue
        seen[a] = seen.get(a, 0) + 1
