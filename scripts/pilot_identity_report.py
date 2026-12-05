"""Pilote « qui joue ? » (2/2) : l'image distingue-t-elle deux solos enchaînés du même instrument ?

Ne lit que les embeddings de scripts/pilot_person_embeddings.py (data/features/person_clip/ViT-B-32/) et le CSV
d'annotations : aucune vidéo.

Trois groupes de paires de segments, mesurés de la même façon (identity.segment_separation) :
  - PAIRE      : deux solos consécutifs de la même famille d'instrument (écart <= 20 s), la cible ;
  - MOITIÉS    : les deux moitiés d'un même solo (>= 20 s), même musicien : témoin « pareil » ;
  - AUTRE INSTR: deux solos consécutifs d'instruments différents : témoin « différent ».
Si les PAIRES ressemblent aux AUTRE INSTR (acc haute, across bas) et pas aux MOITIÉS, l'embedding de la
personne peut aider à couper les solos enchaînés.

    .venv/bin/python scripts/pilot_identity_report.py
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
from solodetection.data.dataset import gt_segments  # noqa: E402
from solodetection.features.video.identity import segment_separation  # noqa: E402
from solodetection.utils.paths import features_root, repo_path  # noqa: E402

EMB_DIR = features_root() / "person_clip" / "ViT-B-32"
REPORT_DIR = REPO_ROOT / "outputs" / "pilot_identity"
PAIR_GAP_S = 20.0
HALF_MIN_S = 20.0


def segment_pairs(gt: list[tuple[float, float, int]], max_gap_s: float = PAIR_GAP_S,
                  half_min_s: float = HALF_MIN_S) -> list[tuple[str, tuple, tuple]]:
    """(groupe, seg1, seg2) pour un enregistrement ; gt = gt_segments (début, fin, famille), trié."""
    out = []
    for a, b in zip(gt, gt[1:]):
        if 0 <= b[0] - a[1] <= max_gap_s:
            out.append(("PAIRE" if a[2] == b[2] else "AUTRE INSTR", (a[0], a[1]), (b[0], b[1])))
    for s, e, _ in gt:
        if e - s >= half_min_s:
            m = (s + e) / 2
            out.append(("MOITIÉS", (s, m), (m, e)))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--emb-dir", default=str(EMB_DIR))
    p.add_argument("--min-n", type=int, default=4, help="images minimum par segment")
    args = p.parse_args()
    emb_dir = Path(args.emb_dir)

    rows, missing = [], []
    for r in load_recordings(repo_path("annotations/solos_timecodes_split.csv")):
        if r.split != "dev" or not r.solos:
            continue
        f = emb_dir / (Path(r.video_filename).stem + ".npz")
        if not f.is_file():
            continue
        z = np.load(f)
        t, E = z["time_s"].astype(np.float64), z["emb"]
        for group, s1, s2 in segment_pairs(gt_segments(r)):
            res = segment_separation(t, E, s1, s2, min_n=args.min_n)
            if res is None:
                missing.append((r.artist, group, s1, s2))
                continue
            rows.append({"video": Path(r.video_filename).stem, "artist": r.artist, "group": group,
                         "seg1": f"{s1[0]:.0f}-{s1[1]:.0f}", "seg2": f"{s2[0]:.0f}-{s2[1]:.0f}", **res})

    if not rows:
        print(f"Aucun embedding exploitable dans {emb_dir} (lancer d'abord scripts/pilot_person_embeddings.py).")
        return 1

    print(f"{'groupe':12s} {'artiste':28s} {'seg1':>9s} {'seg2':>9s} {'n1':>4s} {'n2':>4s} "
          f"{'within1':>7s} {'within2':>7s} {'across':>7s} {'acc':>5s}")
    order = {"PAIRE": 0, "AUTRE INSTR": 1, "MOITIÉS": 2}
    for d in sorted(rows, key=lambda d: (order[d["group"]], d["artist"])):
        print(f"{d['group']:12s} {d['artist'][:28]:28s} {d['seg1']:>9s} {d['seg2']:>9s} {d['n1']:4d} {d['n2']:4d} "
              f"{d['within1']:7.3f} {d['within2']:7.3f} {d['across']:7.3f} {d['acc']:5.2f}")

    print("\nRésumé (médianes) — écart = moyenne(within1, within2) - across : grand = personnes différentes")
    for g in order:
        ds = [d for d in rows if d["group"] == g]
        if not ds:
            continue
        gap = [(d["within1"] + d["within2"]) / 2 - d["across"] for d in ds]
        acc = np.array([d["acc"] for d in ds])
        print(f"  {g:12s} n={len(ds):3d} | acc {np.median(acc):.2f} (>= 0.8 : {int((acc >= 0.8).sum())}/{len(ds)}) "
              f"| écart {np.median(gap):.3f}")
    if missing:
        print(f"\n{len(missing)} paire(s) ignorée(s) : moins de {args.min_n} images de la personne principale.")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "report.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nDétail : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
