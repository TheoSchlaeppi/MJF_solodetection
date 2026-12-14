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
import re
import sys
from pathlib import Path

import numpy as np


def read_run(run: Path) -> dict | None:
    cv, hmm = run / "cv_report.json", run / "semihmm_report.json"
    if not cv.exists() or not hmm.exists():
        return None
    c, h = json.loads(cv.read_text(encoding="utf-8")), json.loads(hmm.read_text(encoding="utf-8"))
    return {"run": run.name, "ap": c["frame"]["ap"],
            "regles": h["regles"]["nested"]["f1_inst"], "semi_hmm": h["semi_hmm"]["nested"]["f1_inst"],
            # règle intro/solo (README) : absente des rapports semi-HMM antérieurs -> relancer eval_semihmm.py
            "semi_hmm_intro": h["semi_hmm"]["nested"].get("f1_inst_intro", float("nan")),
            "n_intro": h["semi_hmm"]["nested"].get("n_intro", float("nan")), **read_diagnostic(run)}


def read_diagnostic(run: Path) -> dict:
    """Causes des erreurs (scripts/diagnose_errors.py), si le run en a une : solos fusionnés, mal découpés,
    fausses alarmes qui touchent un solo annoté."""
    f = run / "diagnostic.json"
    if not f.exists():
        return {}
    d = json.loads(f.read_text(encoding="utf-8"))
    c, fa = d["causes"], d["false_alarms"]
    return {"trouves": c.get("trouvé", 0), "pas_entendus": c.get("pas détecté : pas entendu", 0),
            "fusionnes": c.get("fusionné", 0), "mal_decoupes": c.get("mal découpé", 0),
            "fa_touche": fa.get("touche un solo annoté", 0), "fa_total": sum(fa.values())}


DIAG = (("trouves", "solos trouvés (bon instr.)"), ("pas_entendus", "solos pas entendus"),
        ("fusionnes", "solos fusionnés"), ("mal_decoupes", "solos mal découpés"),
        ("fa_touche", "FA qui touchent un solo"), ("fa_total", "fausses alarmes (total)"))


def seed_of(run_name: str) -> int | None:
    m = re.search(r"seed(\d+)", run_name)
    return int(m.group(1)) if m else None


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
            print(f"   {r['run']:55s} F1 inst règles {r['regles']:.3f} | semi-HMM {r['semi_hmm']:.3f} | AP {r['ap']:.3f}"
                  f" | semi-HMM + intro/solo {r['semi_hmm_intro']:.3f} ({r['n_intro']} non comptés)")
        print(f"   {'MOYENNE':55s} F1 inst règles {fmt([r['regles'] for r in rows])} | "
              f"semi-HMM {fmt([r['semi_hmm'] for r in rows])} | AP {fmt([r['ap'] for r in rows])}"
              f" | semi-HMM + intro/solo {fmt([r['semi_hmm_intro'] for r in rows])}")

    names = list(groups)
    if len(names) >= 2:
        a, b = names[0], names[1]
        print(f"\nÉcart {b} - {a} (moyennes) :")
        for k in ("regles", "semi_hmm", "ap", "semi_hmm_intro"):
            d = np.mean([r[k] for r in groups[b]]) - np.mean([r[k] for r in groups[a]])
            print(f"   {k:14s} {d:+.3f}")
        # à graine égale : seule comparaison juste quand les groupes n'ont pas les mêmes graines (test sur 1 graine)
        by_seed = [{seed_of(r["run"]): r for r in groups[g]} for g in (a, b)]
        common = sorted(set(by_seed[0]) & set(by_seed[1]) - {None})
        if common:
            print(f"\nÀ graine égale ({b} - {a}), graines {common} :")
            for s in common:
                ra, rb = by_seed[0][s], by_seed[1][s]
                line = " | ".join(f"{k} {rb[k] - ra[k]:+.3f}" for k in ("regles", "semi_hmm", "ap"))
                print(f"   graine {s} : {line}")
            have = [s for s in common if "trouves" in by_seed[0][s] and "trouves" in by_seed[1][s]]
            if have:
                print(f"Causes des erreurs à graine égale (semi-HMM fold par fold, scripts/diagnose_errors.py), "
                      f"graines {have} :")
                for k, label in DIAG:
                    va = [by_seed[0][s][k] for s in have]
                    vb = [by_seed[1][s][k] for s in have]
                    print(f"   {label:28s} {a} {np.mean(va):5.1f} | {b} {np.mean(vb):5.1f} | "
                          f"écart {np.mean(vb) - np.mean(va):+.1f}")
        print("Avec 3 graines par groupe, un écart plus petit que les écarts-types ne permet pas de conclure ; "
              "avec 1 graine, seule la comparaison à graine égale compte.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
