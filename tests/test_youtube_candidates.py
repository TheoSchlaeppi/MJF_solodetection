"""Lecture des titres YouTube du festival et règles de choix des vidéos à annoter."""

from types import SimpleNamespace

import pytest

from solodetection.data.youtube_candidates import (Candidate, balance, decide, known_concerts, normalize,
                                                   parse_title, period_of, style_from_tags)


@pytest.mark.parametrize("title, expected", [
    ("Al Di Meola - Vertigo Shadow (Live) | Montreux Jazz Festival 1986", ("Al Di Meola", "Vertigo Shadow", 1986, "morceau")),
    ("Wayne Shorter - Footprints (Live At Montreux 1991)", ("Wayne Shorter", "Footprints", 1991, "morceau")),
    ("Montreux Jazz Festival 2017 | Ry X - Sweat (Live)", ("Ry X", "Sweat", 2017, "morceau")),
    ("Marvin Gaye - What's Going On (Live At Montreux1980)", ("Marvin Gaye", "What's Going On", 1980, "morceau")),
    ("The Montreux Years: McCoy Tyner – Latino Suite (Live at Montreux 1986)",
     ("McCoy Tyner", "Latino Suite", 1986, "montreux_years")),
    ("Ry X (Full Live) | Montreux Jazz Festival 2017", ("Ry X", "", 2017, "concert")),
    ("Montreux Jazz Festival 2017 | Chilly Gonzales - Othello", ("Chilly Gonzales", "Othello", 2017, "morceau")),
    ("Brian May & Kerry Ellis - No One But You (The Candlelight Concerts -- Live At Montreux 2013)",
     ("Brian May & Kerry Ellis", "No One But You", 2013, "morceau")),
])
def test_parse_live_songs(title, expected):
    assert parse_title(title) == expected


@pytest.mark.parametrize("title", [
    "Interview - Joe Bonamassa | Montreux Jazz Festival 2011",
    "July 11 - Report - Montreux Jazz Festival 2009",
    "Trailer Montreux Jazz Café",
    "Montreux Jazz Festival | 1975",
    "PRIYA RAGU - LIGHTHOUSE | MJF Spotlight Live",
    "Auk Nova Live at Autumn of Music 2022 | Montreux Jazz Artists Foundation",
    "Rendez-vous in Montreux with Take 6",
    "Nasser",
])
def test_not_songs(title):
    assert parse_title(title)[3] == "autre"


def test_normalize_and_period():
    assert normalize("The Dixie Dregs") == normalize("DIXIE DREGS") == "dixie dregs"
    assert normalize("María José") == "maria jose"
    assert [period_of(y) for y in (1967, 1989, 1995, 2005, 2026, None)] == [
        "1970-1989", "1970-1989", "1990-1999", "2000-2009", "2010-2029", "inconnue"]


def test_style():
    assert style_from_tags({"jazz fusion": 3, "electronic": 1}) == "avec_solos"
    assert style_from_tags({"hip hop": 5, "jazz": 1}) == "sans_solos"
    assert style_from_tags({"singer-songwriter": 2}) == "inconnu"


def _rec(artist, year, split):
    return SimpleNamespace(artist=artist, year=year, split=split)


def _cand(artist, year, style="avec_solos", duration=400, kind="morceau"):
    return Candidate("x", "t", duration, artist, "s", year, period_of(year), kind, style)


def test_decide_rules():
    concerts, test_artists = known_concerts([_rec("Don Burrows Quartet", 1972, "dev"), _rec("Sade", 1984, "test"),
                                             _rec("Sade", 1984, "dev")])
    args = (concerts, test_artists, 120, 1200, False, False)
    assert decide(_cand("Don Burrows", 1972), *args).reason == "concert déjà dans le dataset (dev)"
    assert decide(_cand("SADE", 1984), *args).reason == "concert déjà dans le dataset (test)"
    c = decide(_cand("Sade", 1993), *args)
    assert c.keep and "TEST" in c.warning
    assert decide(_cand("Moby", 2026, style="sans_solos"), *args).reason.startswith("style sans solos")
    assert decide(_cand("X", 2026, style="inconnu"), *args).reason.startswith("style inconnu")
    assert decide(_cand("X", 2026, duration=60), *args).reason.startswith("trop court")
    assert decide(_cand("X", 2017, duration=3745, kind="concert"), *args).reason.startswith("trop long")
    assert decide(_cand("X", 1981, kind="montreux_years"), *args).reason.startswith("série The Montreux Years")
    assert decide(_cand("Al Di Meola", 1986), *args).keep


def test_balance():
    cands = [_cand(f"A{i % 3}", 2020) for i in range(9)] + [_cand("B", 1980)]
    for c in cands:
        c.keep = True
    balance(cands, per_period=4, max_per_artist=2)
    kept = [c for c in cands if c.keep]
    assert sum(c.period == "2010-2029" for c in kept) == 4
    assert any(c.artist == "B" for c in kept)
    assert max(sum(c.artist == a for c in kept) for a in ("A0", "A1", "A2")) <= 2
