"""CLI : lister la chaîne YouTube du festival et choisir les morceaux live à annoter. NE TÉLÉCHARGE AUCUNE VIDÉO.

Étapes (règles dans src/solodetection/data/youtube_candidates.py) :
1. liste des vidéos de la chaîne (titres, durées) avec yt-dlp, sans télécharger ;
2. artiste, morceau, année et période lus dans le titre ; interviews, reportages, teasers... écartés ;
3. style de chaque artiste : tags MusicBrainz (1 requête par artiste et par seconde, mises en cache), sauf si le
   fichier de styles (--styles) le donne. Rap / électro écartés ;
4. concerts déjà dans annotations/solos_timecodes_split.csv (même artiste, même année) écartés ;
5. option : au plus N vidéos par période et M par artiste, pour équilibrer les époques.

Écrit dans outputs/youtube/ (ignoré par git) :
- candidats.tsv : TOUTES les vidéos, avec la décision et sa raison, à relire ;
- ids_retenus.txt : une URL par vidéo gardée, pour yt-dlp -a ;
- styles_a_completer.tsv : artistes au style inconnu, à recopier dans le fichier de styles avec
  avec_solos / sans_solos, puis relancer.

    .venv\\Scripts\\python.exe scripts/youtube_candidates.py
    .venv\\Scripts\\python.exe scripts/youtube_candidates.py --per-period 60 --max-per-artist 3 --styles annotations/youtube_styles.tsv

Ensuite, après accord de l'encadrant (conditions de YouTube, droits du festival) :
    yt-dlp -a outputs/youtube/ids_retenus.txt -f "bv*[height<=720]+ba/b" --merge-output-format mp4 ^
        -o "<MJF_DATA_ROOT>/raw/youtube/%(title)s - %(id)s.%(ext)s" --download-archive outputs/youtube/deja_faits.txt ^
        --sleep-interval 5 --max-sleep-interval 15
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.youtube_candidates import (Candidate, balance, decide, known_concerts, normalize,  # noqa: E402
                                                   parse_title, period_of, style_from_tags)
from solodetection.utils.paths import repo_path  # noqa: E402

CHANNEL = "https://www.youtube.com/user/montreuxjazzvideos/videos"
OUT_DIR = "outputs/youtube"
MB_URL = "https://musicbrainz.org/ws/2/artist/"
MB_AGENT = "mjf-solodetection/0.1 (student research project)"   # MusicBrainz demande un nom de client


def list_channel(url: str, cache: Path, refresh: bool) -> list[dict]:
    """Vidéos de la chaîne (id, titre, durée), sans téléchargement. Liste gardée en cache (--refresh pour la refaire)."""
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    try:
        import yt_dlp
    except ImportError:
        raise SystemExit("yt-dlp manquant : uv pip install --python .venv\\Scripts\\python.exe yt-dlp")
    print(f"Liste de {url} (titres seulement) ...", flush=True)
    with yt_dlp.YoutubeDL({"extract_flat": True, "quiet": True, "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    videos = [{"id": e["id"], "title": e.get("title") or "", "duration": e.get("duration")}
              for e in info.get("entries") or [] if e and e.get("id")]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(videos, ensure_ascii=False, indent=1), encoding="utf-8")
    return videos


def musicbrainz_tags(artists: list[str], cache_file: Path, offline: bool) -> dict[str, dict[str, int]]:
    """Artiste -> {tag: votes} du meilleur résultat MusicBrainz (score >= 90), {} si rien. Cache sur disque."""
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    todo = [a for a in artists if a not in cache]
    if todo and not offline:
        import requests

        print(f"MusicBrainz : {len(todo)} artistes (~{len(todo) * 1.5 / 60:.0f} min, 1 requête / s) ...", flush=True)
        for i, artist in enumerate(todo, 1):
            try:
                for attempt in range(4):   # 503 = MusicBrainz limite le débit : on attend et on réessaie
                    r = requests.get(MB_URL, params={"query": f'artist:"{artist}"', "fmt": "json", "limit": 1},
                                     headers={"User-Agent": MB_AGENT}, timeout=20)
                    if r.status_code != 503:
                        break
                    time.sleep(3 * (attempt + 1))
                r.raise_for_status()
                hits = r.json().get("artists") or []
                best = hits[0] if hits and int(hits[0].get("score", 0)) >= 90 else None
                cache[artist] = {t["name"].lower(): int(t.get("count", 1)) for t in (best or {}).get("tags", [])}
            except Exception as exc:   # réseau, quota : l'artiste reste « inconnu », réessayé au prochain lancement
                print(f"  {artist} : {exc}", file=sys.stderr)
            if i % 25 == 0 or i == len(todo):
                cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"  {i}/{len(todo)}", flush=True)
            time.sleep(1.5)
    return {a: cache.get(a, {}) for a in artists}


def read_styles(path: Path | None) -> dict[str, str]:
    """Fichier tabulé « artiste<TAB>avec_solos|sans_solos » (lignes # ignorées) -> {artiste normalisé: style}."""
    if path is None:
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        artist, _, style = line.partition("\t")
        style = style.strip()
        if style not in ("avec_solos", "sans_solos"):
            raise SystemExit(f"{path} : style « {style} » pour {artist} (attendu avec_solos ou sans_solos)")
        out[normalize(artist)] = style
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--channel", default=CHANNEL, help="URL de l'onglet vidéos de la chaîne")
    p.add_argument("--refresh", action="store_true", help="refaire la liste de la chaîne (sinon : cache)")
    p.add_argument("--styles", type=Path, help="fichier artiste<TAB>avec_solos|sans_solos, prioritaire sur MusicBrainz")
    p.add_argument("--offline", action="store_true", help="pas de requête MusicBrainz (cache seulement)")
    p.add_argument("--min-s", type=float, default=120.0, help="durée minimale (s)")
    p.add_argument("--max-min", type=float, default=20.0, help="durée maximale (min) ; 180 pour les concerts entiers")
    p.add_argument("--keep-unknown-style", action="store_true", help="garder les artistes au style inconnu")
    p.add_argument("--keep-montreux-years", action="store_true", help="garder la série The Montreux Years")
    p.add_argument("--per-period", type=int, default=None, help="au plus N vidéos par période")
    p.add_argument("--max-per-artist", type=int, default=3, help="au plus N vidéos par artiste (0 = sans limite)")
    args = p.parse_args()

    out = repo_path(OUT_DIR)
    videos = list_channel(args.channel, out / "chaine.json", args.refresh)
    cands = []
    for v in videos:
        artist, song, year, kind = parse_title(v["title"])
        cands.append(Candidate(v["id"], v["title"], v["duration"], artist, song, year, period_of(year), kind))

    artists = sorted({c.artist for c in cands if c.artist})
    manual = read_styles(args.styles)
    tags = musicbrainz_tags([a for a in artists if normalize(a) not in manual], out / "musicbrainz_cache.json",
                            args.offline)
    for c in cands:
        if not c.artist:
            continue
        if normalize(c.artist) in manual:
            c.style, c.tags = manual[normalize(c.artist)], ["(fichier de styles)"]
        else:
            t = tags.get(c.artist, {})
            c.style, c.tags = style_from_tags(t), sorted(t, key=t.get, reverse=True)

    concerts, test_artists = known_concerts(load_recordings(repo_path("annotations/solos_timecodes_split.csv")))
    for c in cands:
        decide(c, concerts, test_artists, args.min_s, args.max_min * 60, args.keep_montreux_years,
               args.keep_unknown_style)
    balance(cands, args.per_period, args.max_per_artist or None)

    cands.sort(key=lambda c: (not c.keep, c.period, c.year or 0, c.artist.lower()))
    with open(out / "candidats.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["garder", "raison", "attention", "periode", "annee", "artiste", "morceau", "duree_s", "type",
                    "style", "tags", "titre", "url"])
        for c in cands:
            w.writerow(["oui" if c.keep else "non", c.reason, c.warning, c.period, c.year or "", c.artist, c.song,
                        c.duration_s or "", c.kind, c.style, ", ".join(c.tags[:6]), c.title, c.url])
    kept = [c for c in cands if c.keep]
    (out / "ids_retenus.txt").write_text("".join(c.url + "\n" for c in kept), encoding="utf-8")
    unknown = sorted({c.artist for c in cands if c.style == "inconnu" and c.kind != "autre" and c.artist})
    (out / "styles_a_completer.tsv").write_text(
        "# artiste<TAB>avec_solos ou sans_solos, à recopier dans le fichier --styles\n"
        + "".join(f"{a}\t\n" for a in unknown), encoding="utf-8")

    print(f"\n{len(videos)} vidéos sur la chaîne, {len(kept)} gardées.")
    print("Gardées par période :", dict(sorted(Counter(c.period for c in kept).items())))
    print("Raisons d'écarter :")
    for reason, n in Counter(c.reason.split(" (")[0] for c in cands if not c.keep).most_common():
        print(f"  {n:4d}  {reason}")
    n_warn = sum(bool(c.warning) for c in kept)
    print(f"{n_warn} gardées avec un avertissement (colonne « attention »), {len(unknown)} artistes au style inconnu.")
    print(f"Écrit : {out / 'candidats.tsv'}, ids_retenus.txt, styles_a_completer.tsv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
