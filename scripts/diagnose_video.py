"""CLI : la caméra montre-t-elle le soliste ? Diagnostic des features vidéo brutes (sans entraînement).

Au MJF, la réalisation montre souvent le soliste (gros plan, changement de plan à l'entrée du solo). On vérifie,
sur les 76 vidéos de dev, avec les 24 features vidéo brutes (data/features/video_v2) :

1. Instrument vu à l'image : pendant un solo annoté, la famille CLIP la plus probable de la personne principale
   (inst_*) est-elle celle du soliste ? Par famille, par durée, et pour les solos que le modèle rate
   (causes de <run>/diagnostic.json, scripts/diagnose_errors.py).
2. Cadrage : la personne principale est-elle plus grande (gros plan) pendant les solos ?
3. Changements de plan : y a-t-il plus de cuts près des débuts / fins de solo que par hasard ?
4. Changements de soliste : entre deux solos consécutifs d'instruments différents (trou <= 3 s), l'instrument vu
   à l'image change-t-il ? En particulier pour les solos fusionnés par le modèle.

La famille « autre » n'existe pas à l'image (CLIP : saxophone, cuivres, guitare, basse, claviers, batterie).

    .venv\\Scripts\\python.exe scripts/diagnose_video.py --run outputs/runs/bigru_mert_panns_video
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.dataset import load_raw, video_feature_names  # noqa: E402
from solodetection.data.instruments import family_index, FAMILIES  # noqa: E402
from solodetection.utils.config import load_config  # noqa: E402
from solodetection.utils.paths import features_root, repo_path  # noqa: E402

WINDOW_S = 0.5
VIDEO_FAMS = ("saxophone", "cuivres", "guitare", "basse", "claviers", "batterie")
DUR_BINS = ((0, 30), (30, 60), (60, 120), (120, np.inf))
CUT_TOL_S = 2.0


def seg_windows(a: float, b: float, n: int) -> slice:
    return slice(int(a / WINDOW_S), min(n, int(np.ceil(b / WINDOW_S))))


def video_family(X: np.ndarray, col: dict, sl: slice) -> tuple[str | None, float, np.ndarray]:
    """Famille vue à l'image sur un intervalle : argmax de la moyenne des inst_* sur les fenêtres où CLIP a vu
    quelqu'un. (famille ou None, part des fenêtres utilisables, moyenne des 6 probabilités)."""
    P = X[sl][:, [col[f"inst_{f}"] for f in VIDEO_FAMS]]
    ok = P.sum(1) > 0.05
    if not ok.any():
        return None, 0.0, np.zeros(len(VIDEO_FAMS))
    m = P[ok].mean(0)
    return VIDEO_FAMS[int(m.argmax())], float(ok.mean()), m


def pct(a, b) -> str:
    return f"{a}/{b} ({100 * a / b:.0f} %)" if b else "0/0"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=None, help="run avec diagnostic.json (causes des solos ratés), facultatif")
    args = p.parse_args()

    cfg = load_config(repo_path("configs/default.yaml"))
    feat_dir = features_root(cfg["data"]["features_dir"])
    video_input = cfg["data"].get("video_features", "video_v2")
    recs = [r for r in load_recordings(repo_path("annotations/solos_timecodes_split.csv")) if r.split == "dev"]
    names = video_feature_names(feat_dir, recs[0].video_filename, video_input)
    col = {n: i for i, n in enumerate(names)}

    causes = {}
    if args.run:
        diag = json.loads((Path(args.run) / "diagnostic.json").read_text(encoding="utf-8"))
        causes = {(s["video"], round(s["start_s"], 1)): s["cause"] for s in diag["solos"]}

    solos, trans = [], []
    area_in, area_out, n_cut, n_win = [], [], 0, 0
    cut_hits = {"début": [0, 0], "fin": [0, 0]}
    for r in recs:
        X = load_raw(feat_dir, r.video_filename, ["video"], video_input, WINDOW_S)["video_raw"]
        T = len(X)
        t = (np.arange(T) + 0.5) * WINDOW_S
        cuts = X[:, col["cut_in_window"]] > 0.5
        n_cut += int(cuts.sum())
        n_win += T
        inside = np.zeros(T, bool)
        sol = sorted(r.solos, key=lambda s: s.start_s)
        for s in sol:
            inside |= (t >= s.start_s) & (t < s.end_s)
        area = X[:, col["main_area"]]
        area_in.append(area[inside])
        area_out.append(area[~inside])
        for s in sol:
            for key, b in (("début", s.start_s), ("fin", s.end_s)):
                if b < CUT_TOL_S or b > T * WINDOW_S - CUT_TOL_S:
                    continue
                cut_hits[key][1] += 1
                cut_hits[key][0] += bool(cuts[np.abs(t - b) <= CUT_TOL_S].any())
            fam = FAMILIES[family_index(s.instrument)]
            vf, cover, m = video_family(X, col, seg_windows(s.start_s, s.end_s, T))
            # contraste : la famille du soliste est-elle plus visible pendant le solo qu'en dehors ?
            p_out = p_before = None
            if fam in VIDEO_FAMS:
                j = VIDEO_FAMS.index(fam)
                P = X[:, [col[f"inst_{f}"] for f in VIDEO_FAMS]]
                ok = (P.sum(1) > 0.05) & ~inside
                p_out = float(P[ok, j].mean()) if ok.any() else None
                # juste avant le solo (30 s, hors solo) : l'image change-t-elle quand le solo commence ?
                before = ok & (t >= s.start_s - 30) & (t < s.start_s)
                p_before = float(P[before, j].mean()) if before.sum() >= 10 else None
            solos.append({"video": r.video_filename, "start": s.start_s, "end": s.end_s, "dur": s.end_s - s.start_s,
                          "family": fam, "instrument": s.instrument, "video_family": vf, "cover": cover,
                          "p_true_in": float(m[VIDEO_FAMS.index(fam)]) if fam in VIDEO_FAMS and vf else None,
                          "p_true_out": p_out, "p_true_before": p_before,
                          "cause": causes.get((r.video_filename, round(s.start_s, 1)))})
        for a, b in zip(sol, sol[1:]):
            fa, fb = FAMILIES[family_index(a.instrument)], FAMILIES[family_index(b.instrument)]
            if fa == fb or b.start_s - a.end_s > 3.0:
                continue
            va = video_family(X, col, seg_windows(a.start_s, a.end_s, T))[0]
            vb = video_family(X, col, seg_windows(b.start_s, b.end_s, T))[0]
            near = bool(cuts[(t >= a.end_s - CUT_TOL_S) & (t <= b.start_s + CUT_TOL_S)].any())
            trans.append({"video": r.video_filename, "a": (a.start_s, a.end_s, a.instrument, fa),
                          "b": (b.start_s, b.end_s, b.instrument, fb), "va": va, "vb": vb, "cut": near,
                          "fused": "fusionné" in (causes.get((r.video_filename, round(a.start_s, 1))),
                                                  causes.get((r.video_filename, round(b.start_s, 1))))})

    print(f"{len(recs)} vidéos de dev, {len(solos)} solos annotés\n")
    print("1. Instrument vu à l'image pendant le solo (famille CLIP la plus probable de la personne principale)")
    vis = [s for s in solos if s["family"] in VIDEO_FAMS]
    seen = [s for s in vis if s["video_family"]]
    ok = [s for s in seen if s["video_family"] == s["family"]]
    print(f"   juste : {pct(len(ok), len(seen))} des solos où CLIP voit quelqu'un "
          f"({len(vis) - len(seen)} sans personne vue ; {len(solos) - len(vis)} solos « autre », absents à l'image)")
    print("   par famille :")
    for f in VIDEO_FAMS:
        b = [s for s in seen if s["family"] == f]
        conf = defaultdict(int)
        for s in b:
            if s["video_family"] != f:
                conf[s["video_family"]] += 1
        top = ", ".join(f"{k} {v}" for k, v in sorted(conf.items(), key=lambda kv: -kv[1])[:2])
        print(f"     {f:10s} {pct(sum(s['video_family'] == f for s in b), len(b)):14s} confondu avec : {top}")
    print("   par durée :")
    for lo, hi in DUR_BINS:
        b = [s for s in seen if lo <= s["dur"] < hi]
        print(f"     {lo:.0f}-{'∞' if hi == np.inf else f'{hi:.0f}'} s : {pct(sum(s['video_family'] == s['family'] for s in b), len(b))}")
    con = [s for s in seen if s["p_true_out"] is not None]
    up = sum(s["p_true_in"] > s["p_true_out"] for s in con)
    print(f"   la famille du soliste est plus visible PENDANT le solo qu'en dehors : {pct(up, len(con))} "
          f"(p moyen {np.mean([s['p_true_in'] for s in con]):.2f} pendant, "
          f"{np.mean([s['p_true_out'] for s in con]):.2f} en dehors)")
    bef = [s for s in seen if s["p_true_before"] is not None]
    print(f"   ... plus visible PENDANT le solo que dans les 30 s juste AVANT : "
          f"{pct(sum(s['p_true_in'] > s['p_true_before'] + 0.1 for s in bef), len(bef))} (de plus de 0,1 ; "
          f"p moyen {np.mean([s['p_true_in'] for s in bef]):.2f} pendant, {np.mean([s['p_true_before'] for s in bef]):.2f} avant)")
    if causes:
        print("   selon ce que fait le modèle (diagnostic.json) :")
        print(f"     {'':28s} {'vu juste':>14s}  {'plus visible que hors solo':>26s}  {'plus visible qu avant (+0,1)':>28s}")
        by = defaultdict(list)
        for s in seen:
            by[s["cause"]].append(s)
        for c, b in sorted(by.items(), key=lambda kv: -len(kv[1])):
            cb = [s for s in b if s["p_true_out"] is not None]
            bb = [s for s in b if s["p_true_before"] is not None]
            print(f"     {str(c):28s} {pct(sum(s['video_family'] == s['family'] for s in b), len(b)):>14s}  "
                  f"{pct(sum(s['p_true_in'] > s['p_true_out'] for s in cb), len(cb)):>26s}  "
                  f"{pct(sum(s['p_true_in'] > s['p_true_before'] + 0.1 for s in bb), len(bb)):>28s}")
        miss = [s for s in vis if s["cause"] and s["cause"].startswith("pas détecté")]
        if miss:
            print("   solos pas détectés par le modèle : ce que montre l'image")
            for s in sorted(miss, key=lambda s: s["video"]):
                pb = "-" if s["p_true_before"] is None else f"{s['p_true_before']:.2f}"
                pi = "-" if s["p_true_in"] is None else f"{s['p_true_in']:.2f}"
                print(f"     {Path(s['video']).stem[:40]:40s} {s['start']:5.0f} s {s['dur']:4.0f} s {s['family']:9s} "
                      f"image {str(s['video_family']):9s} p(soliste) avant {pb} pendant {pi}")

    ai, ao = np.concatenate(area_in), np.concatenate(area_out)
    print(f"\n2. Cadrage : taille de la personne principale {ai.mean():.2f} pendant les solos, {ao.mean():.2f} en dehors"
          f" (médianes {np.median(ai):.2f} / {np.median(ao):.2f})")

    rate = n_cut / n_win
    chance = 1 - (1 - rate) ** (2 * CUT_TOL_S / WINDOW_S + 1)
    print(f"\n3. Changements de plan : {n_cut} fenêtres avec un cut sur {n_win} ({n_cut / (n_win * WINDOW_S / 60):.2f} par "
          f"minute). Cut à ±{CUT_TOL_S:.0f} s d'une borne de solo :")
    for k, (h, n) in cut_hits.items():
        print(f"     {k:6s} {pct(h, n)}   (par hasard : {100 * chance:.0f} %)")

    print(f"\n4. Changements de soliste (deux solos d'instruments différents, trou <= 3 s) : {len(trans)}")
    ch = [x for x in trans if x["va"] and x["vb"]]
    print(f"   l'instrument vu à l'image change : {pct(sum(x['va'] != x['vb'] for x in ch), len(ch))} ; "
          f"les deux justes : {pct(sum(x['va'] == x['a'][3] and x['vb'] == x['b'][3] for x in ch), len(ch))} ; "
          f"cut à la transition : {pct(sum(x['cut'] for x in trans), len(trans))}")
    for x in trans:
        flag = "FUSIONNÉ par le modèle" if x["fused"] else ""
        print(f"     {Path(x['video']).stem[:42]:42s} {x['a'][2][:14]:14s} -> {x['b'][2][:14]:14s} | image "
              f"{str(x['va']):9s} -> {str(x['vb']):9s} | cut {'oui' if x['cut'] else 'non'}  {flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
