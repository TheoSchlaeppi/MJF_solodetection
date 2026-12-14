"""CLI : comparer des configurations entraînées avec PLUSIEURS graines (moyenne ± écart-type).

Un entraînement seul ne suffit pas : le même modèle réentraîné varie de 0,08 à 0,11 en F1 (voir README).
On compare donc des GROUPES de runs (une configuration = plusieurs graines).

Chiffres lus dans chaque run :
    semihmm_report.json -> F1 avec instrument « fold par fold » (réglages choisis sur 4 folds, évalués sur le
                           5e), pour les règles ET le semi-HMM : le chiffre honnête à comparer ;
    cv_report.json      -> AP des fenêtres (p(solo)).

Exemple (depuis la racine du repo) :
    python scripts/compare_runs.py base="outputs/runs/bigru_mert_panns_video_seed*" \
                                   centre="outputs/runs/bigru_mert_panns_video_mert_c_panns_c_seed*"
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np


def read_run(run: Path) -> dict | None:
    cv, hmm = run / "cv_report.json", run / "semihmm_report.json"
    if not cv.exists() or not hmm.exists():
        return None
    c, h = json.loads(cv.read_text(encoding="utf-8")), json.loads(hmm.read_text(encoding="utf-8"))
    return {"run": run.name, "ap": c["frame"]["ap"],
            "regles": h["regles"]["nested"]["f1_inst"], "semi_hmm": h["semi_hmm"]["nested"]["f1_inst"]}


def fmt(v: list[float]) -> str:
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("groups", nargs="+", help='nom="motif de dossiers" (ex. base="outputs/runs/*_seed*")')
    args = p.parse_args()

    groups = {}
    for g in args.groups:
        if "=" not in g:
            raise SystemExit(f"Format attendu nom=motif, reçu : {g}")
        name, pattern = g.split("=", 1)
        rows = [r for r in (read_run(Path(d)) for d in sorted(glob.glob(pattern))) if r]
        if not rows:
            print(f"{name} : aucun run complet pour {pattern} (cv_report.json + semihmm_report.json)")
            continue
        groups[name] = rows

    for name, rows in groups.items():
        print(f"\n== {name} ({len(rows)} run(s))")
        for r in rows:
            print(f"   {r['run']:55s} F1 inst règles {r['regles']:.3f} | semi-HMM {r['semi_hmm']:.3f} | AP {r['ap']:.3f}")
        print(f"   {'MOYENNE':55s} F1 inst règles {fmt([r['regles'] for r in rows])} | "
              f"semi-HMM {fmt([r['semi_hmm'] for r in rows])} | AP {fmt([r['ap'] for r in rows])}")

    names = list(groups)
    if len(names) >= 2:
        a, b = names[0], names[1]
        print(f"\nÉcart {b} - {a} (moyennes) :")
        for k in ("regles", "semi_hmm", "ap"):
            d = np.mean([r[k] for r in groups[b]]) - np.mean([r[k] for r in groups[a]])
            print(f"   {k:9s} {d:+.3f}")
        print("Avec 3 graines par groupe, un écart plus petit que les écarts-types ne permet pas de conclure.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
