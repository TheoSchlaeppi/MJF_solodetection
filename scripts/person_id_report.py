"""Diagnostic rapide (avant tout entraînement) : les identités visage + corps changent-elles là où un solo
en remplace un autre ?

Ne lit que les vecteurs de scripts/extract_person_id.py (data/features/person_id/arcface_dinov2/) et les
annotations : aucune vidéo. Les identités sont regroupées ici (person_id.cluster_identities, mêmes réglages
que la modalité pid), donc les seuils se testent sans relancer l'extraction.

Fenêtres de --window-s secondes (20 par défaut) :
  - PAIRE        fin du solo 1 / début du solo 2, deux solos consécutifs du même instrument (écart <= 20 s) :
                 le cas que l'audio ne sait pas couper ;
  - AUTRE INSTR  idem, instruments différents (presque toujours deux musiciens) ;
  - MILIEU SOLO  les deux moitiés autour du milieu d'un même solo (le même musicien) : un changement
                 d'identité ici est une fausse alerte.
Pour chacune : l'identité majoritaire change-t-elle d'un côté à l'autre ? Le vrai juge reste l'entraînement
avec la modalité pid (scripts/train.py --modalities mert,panns,video,pid).

    .venv/bin/python scripts/person_id_report.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.dataset import PID_DIR, gt_segments  # noqa: E402
from solodetection.features.video.person_id import cluster_identities, dominant_identity  # noqa: E402
from solodetection.utils.paths import features_root, repo_path  # noqa: E402

REPORT = REPO_ROOT / "outputs" / "pilot_identity" / "person_id_report.csv"
PAIR_GAP_S = 20.0
ORDER = ["PAIRE", "AUTRE INSTR", "MILIEU SOLO"]


def mmss(s: float) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def transition_windows(gt: list[tuple[float, float, int]], L: float = 20.0, max_gap_s: float = PAIR_GAP_S):
    """[(groupe, fenêtre1, fenêtre2)] pour un enregistrement (gt = gt_segments, trié)."""
    out = []
    for a, b in zip(gt, gt[1:]):
        if 0 <= b[0] - a[1] <= max_gap_s:
            out.append(("PAIRE" if a[2] == b[2] else "AUTRE INSTR",
                        (max(a[0], a[1] - L), a[1]), (b[0], min(b[1], b[0] + L))))
    for s in gt:
        if s[1] - s[0] >= 2 * L:
            m = (s[0] + s[1]) / 2
            out.append(("MILIEU SOLO", (m - L, m), (m, m + L)))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vec-dir", default=str(features_root() / PID_DIR))
    p.add_argument("--window-s", type=float, default=20.0)
    p.add_argument("--face-thr", type=float, default=0.4, help="similarité de visage pour une même identité")
    p.add_argument("--body-thr", type=float, default=0.5, help="similarité de corps pour rattacher une image")
    p.add_argument("--min-n", type=int, default=3)
    args = p.parse_args()

    vec_dir = Path(args.vec_dir)
    rows = []
    print(f"{'vidéo':40s} {'images':>6s} {'visage':>6s} {'identités (taille)':30s} {'identifiées':>11s}")
    for r in load_recordings(repo_path("annotations/solos_timecodes_split.csv")):
        f = vec_dir / (Path(r.video_filename).stem + ".npz")
        if r.split != "dev" or not r.solos or not f.is_file():
            continue
        z = np.load(f)
        t, ok = z["time_s"].astype(np.float64), z["face_ok"]
        lab, _ = cluster_identities(z["face_emb"], ok, z["body_emb"], face_thr=args.face_thr,
                                    body_thr=args.body_thr)
        sizes = np.bincount(lab[lab >= 0]) if (lab >= 0).any() else np.array([], int)
        print(f"{r.artist[:40]:40s} {len(t):6d} {ok.mean() * 100:5.0f}% "
              f"{(str(len(sizes)) + ' ' + str(sizes[:6].tolist()))[:30]:30s} {(lab >= 0).mean() * 100:10.0f}%")
        for g, w1, w2 in transition_windows(gt_segments(r), L=args.window_s):
            d1, s1, n1 = dominant_identity(lab, (t >= w1[0]) & (t < w1[1]), args.min_n)
            d2, s2, n2 = dominant_identity(lab, (t >= w2[0]) & (t < w2[1]), args.min_n)
            rows.append({"group": g, "artist": r.artist, "seg1": f"{mmss(w1[0])}-{mmss(w1[1])}",
                         "seg2": f"{mmss(w2[0])}-{mmss(w2[1])}", "id1": d1, "share1": round(s1, 2), "n1": n1,
                         "id2": d2, "share2": round(s2, 2), "n2": n2,
                         "change": "" if min(d1, d2) < 0 else int(d1 != d2)})
    if not rows:
        print(f"Aucun vecteur dans {vec_dir} (lancer d'abord scripts/extract_person_id.py).")
        return 1

    print(f"\nFenêtres de {args.window_s:g} s | id = identité majoritaire (part) de chaque côté")
    print(f"{'groupe':12s} {'artiste':28s} {'fenêtre 1':>11s} {'fenêtre 2':>11s} {'id1 (part)':>11s} "
          f"{'id2 (part)':>11s} {'change':>6s}")
    for d in sorted(rows, key=lambda d: (ORDER.index(d["group"]), d["artist"])):
        print(f"{d['group']:12s} {d['artist'][:28]:28s} {d['seg1']:>11s} {d['seg2']:>11s} "
              f"{d['id1']:>4d} ({d['share1']:.2f}) {d['id2']:>4d} ({d['share2']:.2f}) {str(d['change']):>6s}")

    print("\nRésumé : l'identité change d'un côté à l'autre")
    for g in ORDER:
        ds = [d for d in rows if d["group"] == g]
        ch = [d["change"] for d in ds if d["change"] != ""]
        if ds:
            print(f"  {g:12s} {sum(ch)}/{len(ch)} décidables ({len(ds) - len(ch)} sans identité d'un côté)")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\nDétail : {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
