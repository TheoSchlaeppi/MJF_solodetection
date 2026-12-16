from solodetection.data.tinydesk_candidates import (Known, TDCandidate, decide, dedupe_artists, genre_from_tags,
                                                    match_known, normalize, parse_title, style_from_tags)

KNOWN = [Known("Cory Henry", "confirmed", "keyboards", "A"), Known("Tank and the Bangas", "probable", "sax", "A"),
         Known("Anderson .Paak", "probable", "drums", "A")]


def test_parse_title_formats():
    assert parse_title("Brownout: NPR Music Tiny Desk Concert") == ("Brownout", "office")
    assert parse_title("Olivia Dean: Tiny Desk Concert") == ("Olivia Dean", "office")
    assert parse_title("Gary Clark Jr.: NPR Music Tiny Desk Concert") == ("Gary Clark Jr.", "office")
    assert parse_title("X: NPR Music Tiny Desk Concert From The Archives") == ("X", "office")
    assert parse_title("Cory Henry: Tiny Desk (Home) Concert") == ("Cory Henry", "home")
    assert parse_title("X: Tiny Desk Meets globalFEST 2023")[1] == "other"
    assert parse_title("Meet the 2025 Tiny Desk Contest Community")[1] == "other"
    assert parse_title("Lizzo: 'Coconut Oil' SXSW 2017")[1] == "other"


def test_normalize():
    assert normalize("The Dixie Dregs") == normalize("DIXIE  DREGS") == "dixie dregs"
    assert normalize("Angélique Kidjo") == "angelique kidjo"


def test_match_known_one_direction():
    assert match_known("Cory Henry & The Funk Apostles", KNOWN).artist == "Cory Henry"
    assert match_known("Anderson .Paak & The Free Nationals", KNOWN).artist == "Anderson .Paak"
    assert match_known("The Free Nationals Feat. Anderson .Paak, Chronixx & India Shawn", KNOWN) is None   # guest
    assert match_known("Tank", KNOWN) is None          # the singer Tank is not Tank and the Bangas
    assert match_known("Laurie Anderson", KNOWN) is None


def test_style_and_genre_from_tags():
    assert style_from_tags({"jazz": 2, "hip hop": 1}) == "with_solos"
    assert style_from_tags({"techno": 3}) == "no_solos"
    assert style_from_tags({}) == "unknown"
    assert genre_from_tags({"soul": 3, "jazz": 1}) == "song"
    assert genre_from_tags({"jazz fusion": 2, "funk": 1}) == "jazz"
    assert genre_from_tags({"folk": 1}) == ""


def _c(**kw):
    base = dict(video_id="id", title="t", duration_s=900, artist="A", kind="office", style="with_solos")
    base.update(kw)
    return TDCandidate(**base)


def test_decide_rules_and_priority():
    assert decide(_c(kind="home"), set(), 360, 2700, False).reason.startswith("Tiny Desk (Home)")
    assert decide(_c(duration_s=100), set(), 360, 2700, False).reason.startswith("too short")
    assert decide(_c(style="no_solos"), set(), 360, 2700, False).keep is False
    assert decide(_c(style="unknown"), set(), 360, 2700, False).keep is False
    k = decide(_c(style="no_solos", known=KNOWN[0]), set(), 360, 2700, False)   # the list has the last word
    assert k.keep and k.priority == "1-known-A"
    assert decide(_c(genre="song"), set(), 360, 2700, False).priority == "2-song"
    assert decide(_c(genre="jazz"), set(), 360, 2700, False).priority == "3-jazz"
    assert decide(_c(artist="B.B. King"), {"b b king"}, 360, 2700, False).warning


def test_dedupe_artists():
    cs = [decide(_c(video_id=str(i)), set(), 360, 2700, False) for i in range(3)]
    dedupe_artists(cs, 1)
    assert [c.keep for c in cs] == [True, False, False]
