"""Vidéos de la chaîne YouTube du festival -> candidats à annoter (logique pure, testée ; CLI : scripts/youtube_candidates.py).

Une vidéo est gardée si :
1. c'est un morceau live (« Artiste - Morceau (Live) | Montreux Jazz Festival 1986 », « ... (Live at Montreux 2003) »),
   pas une interview, un reportage, une bande-annonce, une session hors festival... ;
2. sa durée est raisonnable (pas un teaser de 30 s, pas un concert de 2 h sauf si on le demande) ;
3. le style de l'artiste a des solos (jazz, rock, blues, funk...), pas rap / électro (tags MusicBrainz, ou fichier
   de styles écrit à la main, qui a toujours le dernier mot) ;
4. ce n'est PAS un concert déjà dans le dataset (même artiste, même année) : il finirait dans un autre fold, ou pire
   dans le train alors que le même concert est dans le test.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

YEAR_MIN, YEAR_MAX = 1967, 2030

# Vidéos qui ne sont pas un morceau joué au festival.
NOT_A_SONG = re.compile(
    r"interview|trailer|teaser|report\b|aftermovie|after movie|lesson|recording at|rendez-vous|a ride with|"
    r"music in the park|competition|announcement|award|talent|residency|artists foundation|autumn of music|"
    r"spotlight|caf[ée] sessions?|live the lab|showcase|streaming|making of|backstage|behind the|documentary|"
    r"podcast|masterclass|workshop|jam session at|best of|highlights|day \d|^montreux jazz festival \| \d{4}$",
    re.I)
LIVE = re.compile(r"\blive\b|montreux jazz festival \d{4}", re.I)   # « (Live) » ou « | Montreux Jazz Festival 2017 »
FULL_CONCERT = re.compile(r"full (live|concert|show)", re.I)
MONTREUX_YEARS = re.compile(r"^the montreux years\s*:\s*", re.I)   # série d'albums : souvent une image fixe
YEAR = re.compile(r"(?<!\d)(19[6-9]\d|20[0-3]\d)(?!\d)")
DASH = re.compile(r"\s+[-–—]\s+")

# Tags MusicBrainz (en minuscules). Un tag compte s'il CONTIENT un de ces mots : « jazz fusion » -> jazz.
SOLO_STYLES = ("jazz", "fusion", "rock", "blues", "funk", "soul", "latin", "salsa", "bossa", "samba", "gospel",
               "reggae", "afrobeat", "world", "metal", "prog", "boogie", "swing", "bebop", "country", "flamenco",
               "brazil", "mpb", "r&b", "rhythm and blues", "guitar", "big band")
NO_SOLO_STYLES = ("hip hop", "hip-hop", "rap", "trap", "electronic", "electronica", "electro", "techno", "house",
                  "edm", "dubstep", "drum and bass", "idm", "ambient", "downtempo", "trip hop", "grime", "drill",
                  "synthpop", "synth-pop")


@dataclass
class Candidate:
    video_id: str
    title: str
    duration_s: float | None
    artist: str = ""
    song: str = ""
    year: int | None = None
    period: str = "inconnue"
    kind: str = ""                     # morceau / concert / montreux_years / autre
    style: str = "inconnu"             # avec_solos / sans_solos / inconnu
    tags: list[str] = field(default_factory=list)
    keep: bool = False
    reason: str = ""                   # pourquoi la vidéo est écartée (vide si gardée)
    warning: str = ""                  # gardée, mais à regarder (artiste du test...)

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


def normalize(name: str) -> str:
    """« The Dixie Dregs » / « DIXIE DREGS » -> « dixie dregs » (accents, ponctuation et « the » retirés)."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return re.sub(r"^the ", "", s)


def period_of(year: int | None) -> str:
    """Mêmes périodes que le split (scripts/make_splits.ps1)."""
    if year is None:
        return "inconnue"
    if year < 1990:
        return "1970-1989"
    if year < 2000:
        return "1990-1999"
    if year < 2010:
        return "2000-2009"
    return "2010-2029"


def parse_title(title: str) -> tuple[str, str, int | None, str]:
    """Titre YouTube -> (artiste, morceau, année, type).

    Formats vus sur la chaîne : « Artiste - Morceau (Live) | Montreux Jazz Festival 1986 »,
    « Artiste - Morceau (Live at Montreux 2003) », « Montreux Jazz Festival 2017 | Artiste - Morceau (Live) »,
    « The Montreux Years: Artiste – Morceau (Live at Montreux 1981) », « Artiste (Full Live) | ... 2017 ».
    """
    years = [int(y) for y in YEAR.findall(title) if YEAR_MIN <= int(y) <= YEAR_MAX]
    year = years[-1] if years else None
    if NOT_A_SONG.search(title):
        return "", "", year, "autre"
    kind = "montreux_years" if MONTREUX_YEARS.search(title) else "concert" if FULL_CONCERT.search(title) else "morceau"
    if kind != "concert" and not LIVE.search(title):
        return "", "", year, "autre"
    text = MONTREUX_YEARS.sub("", title)
    parts = [p.strip() for p in text.split("|")]
    parts = [p for p in parts if not re.fullmatch(r"(mjf|montreux jazz festival)( \d{4})?", p, re.I)] or parts
    main = next((p for p in parts if DASH.search(p)), parts[0])
    main = re.sub(r"\([^()]*\blive\b[^()]*\)?|\blive at montreux.*$|\bfull live\b|\blive\b", "", main, flags=re.I)
    pieces = DASH.split(main, maxsplit=1)
    artist = pieces[0].strip(" -–—")
    song = pieces[1].strip(" -–—") if len(pieces) > 1 else ""
    return artist, song, year, kind


def style_from_tags(tags: dict[str, int]) -> str:
    """Tags MusicBrainz {tag: votes} -> avec_solos / sans_solos / inconnu (majorité des votes)."""
    yes = sum(v for t, v in tags.items() if any(s in t for s in SOLO_STYLES))
    no = sum(v for t, v in tags.items() if any(s in t for s in NO_SOLO_STYLES))
    if yes == no == 0:
        return "inconnu"
    return "avec_solos" if yes > no else "sans_solos"


def known_concerts(recordings) -> tuple[dict[tuple[str, int], str], set[str]]:
    """Dataset actuel -> ({(artiste normalisé, année): split}, artistes normalisés du test)."""
    concerts, test_artists = {}, set()
    for r in recordings:
        a = normalize(r.artist)
        prev = concerts.get((a, r.year))
        concerts[(a, r.year)] = "test" if "test" in (prev, r.split) else r.split
        if r.split == "test":
            test_artists.add(a)
    return concerts, test_artists


def _same_artist(a: str, b: str) -> bool:
    """« don burrows » et « don burrows quartet » : même groupe (un nom contient l'autre, mot à mot)."""
    if not a or not b:
        return False
    return a == b or f" {a} " in f" {b} " or f" {b} " in f" {a} "


def decide(c: Candidate, concerts: dict, test_artists: set[str], min_s: float, max_s: float,
           keep_montreux_years: bool, keep_unknown_style: bool) -> Candidate:
    """Remplit keep / reason / warning. Ordre des raisons : la première qui s'applique est donnée."""
    a = normalize(c.artist)
    if c.kind == "autre" or not a:
        c.reason = "pas un morceau live du festival"
    elif c.kind == "montreux_years" and not keep_montreux_years:
        c.reason = "série The Montreux Years : souvent l'audio seul sur une image fixe"
    elif c.duration_s is not None and c.duration_s < min_s:
        c.reason = f"trop court (< {min_s:.0f} s)"
    elif c.duration_s is not None and c.duration_s > max_s:
        c.reason = f"trop long (> {max_s / 60:.0f} min, concert entier ?)"
    elif c.style == "sans_solos":
        c.reason = "style sans solos (" + ", ".join(c.tags[:4]) + ")"
    elif c.style == "inconnu" and not keep_unknown_style:
        c.reason = "style inconnu : à classer dans le fichier de styles"
    elif c.year is not None and any(_same_artist(a, ka) and c.year == ky for ka, ky in concerts):
        split = next(s for (ka, ky), s in concerts.items() if _same_artist(a, ka) and c.year == ky)
        c.reason = f"concert déjà dans le dataset ({split})"
    else:
        c.keep = True
        if any(_same_artist(a, t) for t in test_artists):
            c.warning = "artiste présent dans le TEST (autre concert) : à garder hors du test"
        if c.year is None:
            c.warning = (c.warning + " ; " if c.warning else "") + "année inconnue : vérifier que ce n'est pas un concert du dataset"
    return c


def balance(cands: list[Candidate], per_period: int | None, max_per_artist: int | None, seed: int = 42) -> None:
    """Parmi les gardés : au plus max_per_artist vidéos par artiste et per_period par période (tirage aléatoire
    reproductible). Les vidéos retirées gardent keep = False avec la raison."""
    import random

    rng = random.Random(seed)
    kept = [c for c in cands if c.keep]
    rng.shuffle(kept)
    by_artist: dict[str, int] = {}
    by_period: dict[str, int] = {}
    for c in kept:
        a = normalize(c.artist)
        if max_per_artist and by_artist.get(a, 0) >= max_per_artist:
            c.keep, c.reason = False, f"déjà {max_per_artist} vidéos de cet artiste"
            continue
        if per_period and by_period.get(c.period, 0) >= per_period:
            c.keep, c.reason = False, f"période {c.period} déjà pleine ({per_period})"
            continue
        by_artist[a] = by_artist.get(a, 0) + 1
        by_period[c.period] = by_period.get(c.period, 0) + 1
