"""CLI: list the NPR Music channel and choose the Tiny Desk concerts to annotate. DOWNLOADS NO VIDEO.

Rules in src/solodetection/data/tinydesk_candidates.py.

1. list of the channel's videos (titles, durations) with yt-dlp, without downloading;
2. concerts filmed at the NPR office only: "(Home)", Meets, globalFEST, Contest... dropped;
3. artist's style: MusicBrainz tags, or a styles file (--styles); rap / electronic dropped;
4. concerts known for their solos (annotations/tinydesk_known.tsv) always kept, at the top of the list;
5. priority: known (A to D), then songs (soul, R&B, funk, pop, rock...), then jazz.

Writes to outputs/tinydesk/ (ignored by git):
- candidates.tsv: ALL videos, with the decision, the priority and the reason;
- kept_ids.txt: one URL per kept concert, in priority order;
- known_ids.txt: same, only the concerts of annotations/tinydesk_known.tsv;
- styles_to_fill.tsv: artists with an unknown style.

    .venv\\python.exe scripts/tinydesk_candidates.py
    .venv\\python.exe scripts/tinydesk_candidates.py --offline        # without MusicBrainz (cache only)

These concerts go to TRAINING only (never to validation or test). Download only after the supervisor agrees
(YouTube terms, NPR rights).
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

try:   # system certificates (Windows): useful behind a proxy or an antivirus that inspects HTTPS
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.tinydesk_candidates import (KNOWN_GROUPS, Known, TDCandidate, decide,  # noqa: E402
                                                    dedupe_artists, genre_from_tags, match_known,
                                                    montreux_test_artists, normalize, parse_title, style_from_tags)
from solodetection.utils.paths import repo_path  # noqa: E402

CHANNEL = "https://www.youtube.com/@nprmusic/videos"
OUT_DIR = "outputs/tinydesk"
KNOWN_FILE = "annotations/tinydesk_known.tsv"
MB_URL = "https://musicbrainz.org/ws/2/artist/"
MB_AGENT = "mjf-solodetection/0.1 (student research project)"   # MusicBrainz asks for a client name


def list_channel(url: str, cache: Path, refresh: bool) -> list[dict]:
    """Channel videos (id, title, duration), no download. The list is cached (--refresh to redo it)."""
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    try:
        import yt_dlp
    except ImportError:
        raise SystemExit("yt-dlp missing: uv pip install --python .venv\\Scripts\\python.exe yt-dlp")
    print(f"Listing {url} (titles only) ...", flush=True)
    with yt_dlp.YoutubeDL({"extract_flat": True, "quiet": True, "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    videos = [{"id": e["id"], "title": e.get("title") or "", "duration": e.get("duration")}
              for e in info.get("entries") or [] if e and e.get("id")]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(videos, ensure_ascii=False, indent=1), encoding="utf-8")
    return videos


def musicbrainz_tags(artists: list[str], cache_file: Path, offline: bool) -> dict[str, dict[str, int]]:
    """Artist -> {tag: votes} of the best MusicBrainz match (score >= 90), {} if none. Cached on disk."""
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    todo = [a for a in artists if a not in cache]
    if todo and not offline:
        import requests

        print(f"MusicBrainz: {len(todo)} artists (~{len(todo) * 1.5 / 60:.0f} min, 1 request / s) ...", flush=True)
        for i, artist in enumerate(todo, 1):
            try:
                for attempt in range(4):   # 503 = MusicBrainz rate limit: wait and retry
                    r = requests.get(MB_URL, params={"query": f'artist:"{artist}"', "fmt": "json", "limit": 1},
                                     headers={"User-Agent": MB_AGENT}, timeout=20)
                    if r.status_code != 503:
                        break
                    time.sleep(3 * (attempt + 1))
                r.raise_for_status()
                hits = r.json().get("artists") or []
                best = hits[0] if hits and int(hits[0].get("score", 0)) >= 90 else None
                cache[artist] = {t["name"].lower(): int(t.get("count", 1)) for t in (best or {}).get("tags", [])}
            except Exception as exc:   # network, quota: the artist stays "unknown", retried on the next run
                print(f"  {artist}: {exc}", file=sys.stderr)
            if i % 25 == 0 or i == len(todo):
                cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"  {i}/{len(todo)}", flush=True)
            time.sleep(1.5)
    return {a: cache.get(a, {}) for a in artists}


def read_styles(path: Path | None) -> dict[str, str]:
    """Tab-separated file "artist<TAB>with_solos|no_solos" (# lines ignored) -> {normalized artist: style}."""
    if path is None:
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        artist, _, style = line.partition("\t")
        style = style.strip()
        if style not in ("with_solos", "no_solos"):
            raise SystemExit(f"{path}: style '{style}' for {artist} (expected with_solos or no_solos)")
        out[normalize(artist)] = style
    return out


def read_known(path: Path) -> list[Known]:
    out = []
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    for row in csv.DictReader(lines, delimiter="\t"):
        if row["group"] not in KNOWN_GROUPS:
            raise SystemExit(f"{path}: group '{row['group']}' for {row['artist']} (expected {list(KNOWN_GROUPS)})")
        out.append(Known(row["artist"], row["status"], row["instrument"] or "", row["group"], row["source"] or ""))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--channel", default=CHANNEL, help="URL of the channel's videos tab")
    p.add_argument("--refresh", action="store_true", help="redo the channel list (otherwise: cache)")
    p.add_argument("--styles", type=Path, help="file artist<TAB>with_solos|no_solos, takes precedence over MusicBrainz")
    p.add_argument("--known", type=Path, default=repo_path(KNOWN_FILE), help="concerts known for their solos")
    p.add_argument("--offline", action="store_true", help="no MusicBrainz request (cache only)")
    p.add_argument("--min-min", type=float, default=6.0, help="minimum duration (min)")
    p.add_argument("--max-min", type=float, default=45.0, help="maximum duration (min)")
    p.add_argument("--keep-unknown-style", action="store_true", help="keep artists with an unknown style")
    p.add_argument("--keep-home", action="store_true", help="keep Tiny Desk (Home) concerts")
    p.add_argument("--max-per-artist", type=int, default=1, help="at most N concerts per artist (0 = no limit)")
    args = p.parse_args()

    out = repo_path(OUT_DIR)
    videos = list_channel(args.channel, out / "channel.json", args.refresh)
    known = read_known(args.known)
    cands = []
    for v in videos:
        artist, kind = parse_title(v["title"])
        c = TDCandidate(v["id"], v["title"], v["duration"], artist, kind)
        c.known = match_known(artist, known) if kind != "other" else None
        cands.append(c)

    # Styles: only for office concerts (no need to query MusicBrainz for the rest).
    artists = sorted({c.artist for c in cands if c.artist and c.kind == "office"})
    manual = read_styles(args.styles)
    mb_cache = out / "musicbrainz_cache.json"
    mb_cache.parent.mkdir(parents=True, exist_ok=True)
    tags = musicbrainz_tags([a for a in artists if normalize(a) not in manual], mb_cache, args.offline)
    for c in cands:
        if not c.artist:
            continue
        t = tags.get(c.artist, {})
        c.tags, c.genre = sorted(t, key=t.get, reverse=True), genre_from_tags(t)
        if normalize(c.artist) in manual:
            c.style, c.tags = manual[normalize(c.artist)], ["(styles file)"] + c.tags
        else:
            c.style = style_from_tags(t)

    test_artists = montreux_test_artists(load_recordings(repo_path("annotations/solos_timecodes_split.csv")))
    for c in cands:
        decide(c, test_artists, args.min_min * 60, args.max_min * 60, args.keep_unknown_style, args.keep_home)
    dedupe_artists(cands, args.max_per_artist or None)

    cands.sort(key=lambda c: (not c.keep, c.priority, c.artist.lower()))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "candidates.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["keep", "priority", "known", "known_instrument", "reason", "warning", "artist", "duration_min",
                    "kind", "style", "genre", "tags", "title", "url", "known_source"])
        for c in cands:
            k = c.known
            w.writerow(["yes" if c.keep else "no", c.priority, k.status if k else "", k.instrument if k else "",
                        c.reason, c.warning, c.artist, f"{c.duration_s / 60:.1f}" if c.duration_s else "", c.kind,
                        c.style, c.genre, ", ".join(c.tags[:6]), c.title, c.url, k.source if k else ""])
    kept = [c for c in cands if c.keep]
    (out / "kept_ids.txt").write_text("".join(c.url + "\n" for c in kept), encoding="utf-8")
    (out / "known_ids.txt").write_text("".join(c.url + "\n" for c in kept if c.known), encoding="utf-8")
    unknown = sorted({c.artist for c in cands if c.style == "unknown" and c.kind == "office" and c.artist})
    (out / "styles_to_fill.tsv").write_text(
        "# artist<TAB>with_solos or no_solos, to copy into the --styles file\n"
        + "".join(f"{a}\t\n" for a in unknown), encoding="utf-8")

    office = sum(c.kind == "office" for c in cands)
    print(f"\n{len(videos)} videos on the channel, {office} Tiny Desk concerts at the office, {len(kept)} kept.")
    print("Kept by priority:", dict(sorted(Counter(c.priority for c in kept).items())))
    found = {normalize(c.known.artist) for c in cands if c.known and c.kind == "office"}
    missing = [k.artist for k in known if normalize(k.artist) not in found]
    print(f"Known concerts: {len(known) - len(missing)}/{len(known)} found at the office"
          + (f"; missing or only as (Home): {', '.join(missing)}" if missing else ""))
    print("Reasons for dropping:")
    for reason, n in Counter(c.reason.split(" (")[0] for c in cands if not c.keep).most_common():
        print(f"  {n:4d}  {reason}")
    print(f"{sum(bool(c.warning) for c in kept)} kept with a warning, {len(unknown)} artists with an unknown style.")
    print(f"Written: {out / 'candidates.tsv'}, kept_ids.txt, styles_to_fill.tsv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
