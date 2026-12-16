"""CLI: compare configurations trained with SEVERAL seeds (mean ± std).

A single training is not enough: the same model retrained varies by 0.08 to 0.11 in F1 (see README).
So GROUPS of runs are compared (one configuration = several seeds).

Figures read in each run:
    semihmm_report.json -> "fold by fold" F1 with instrument (settings chosen on 4 folds, evaluated on the
                           5th), for the rules AND the semi-HMM: the honest figure to compare;
    cv_report.json      -> window AP (p(solo)).

Example (from the repo root):
    python scripts/compare_runs.py bigru="outputs/runs/bigru_mert_panns_video_seed*" \
                                   tcn="outputs/runs/tcn_mert_panns_video_seed*"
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
            "regles": h["regles"]["nested"]["f1_inst"], "semi_hmm": h["semi_hmm"]["nested"]["f1_inst"],
            # intro/solo rule (README): missing from older semi-HMM reports -> rerun eval_semihmm.py
            "semi_hmm_intro": h["semi_hmm"]["nested"].get("f1_inst_intro", float("nan")),
            "n_intro": h["semi_hmm"]["nested"].get("n_intro", float("nan")), **read_diagnostic(run)}


def read_diagnostic(run: Path) -> dict:
    """Error causes (scripts/diagnose_errors.py), if the run has them: fused solos, badly cut solos,
    false alarms that touch an annotated solo."""
    f = run / "diagnostic.json"
    if not f.exists():
        return {}
    d = json.loads(f.read_text(encoding="utf-8"))
    c, fa = d["causes"], d["false_alarms"]
    return {"merged": c.get("merged", c.get("fusionné", 0)), "badly_split": c.get("badly split", c.get("mal découpé", 0)),
            "fa_overlap": fa.get("overlaps annotated solo", fa.get("touche un solo annoté", 0))}


def fmt(v: list[float]) -> str:
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("groups", nargs="+", help='name="folder pattern" (e.g. base="outputs/runs/*_seed*")')
    args = p.parse_args()

    groups = {}
    for g in args.groups:
        if "=" not in g:
            raise SystemExit(f"Expected format name=pattern, got: {g}")
        name, pattern = g.split("=", 1)
        rows = [r for r in (read_run(Path(d)) for d in sorted(glob.glob(pattern))) if r]
        if not rows:
            print(f"{name}: no complete run for {pattern} (cv_report.json + semihmm_report.json)")
            continue
        groups[name] = rows

    for name, rows in groups.items():
        print(f"\n== {name} ({len(rows)} run(s))")
        for r in rows:
            print(f"   {r['run']:55s} F1 inst rules {r['regles']:.3f} | semi-HMM {r['semi_hmm']:.3f} | AP {r['ap']:.3f}"
                  f" | semi-HMM + intro/solo {r['semi_hmm_intro']:.3f} ({r['n_intro']} not counted)")
        print(f"   {'MEAN':55s} F1 inst rules {fmt([r['regles'] for r in rows])} | "
              f"semi-HMM {fmt([r['semi_hmm'] for r in rows])} | AP {fmt([r['ap'] for r in rows])}"
              f" | semi-HMM + intro/solo {fmt([r['semi_hmm_intro'] for r in rows])}")

    names = list(groups)
    if len(names) >= 2:
        a, b = names[0], names[1]
        print(f"\nDifference {b} - {a} (means):")
        for k in ("regles", "semi_hmm", "ap", "semi_hmm_intro"):
            d = np.mean([r[k] for r in groups[b]]) - np.mean([r[k] for r in groups[a]])
            print(f"   {k:14s} {d:+.3f}")
        diag = ("merged", "badly_split", "fa_overlap")
        if all(k in r for g in (a, b) for r in groups[g] for k in diag):
            print("Boundary errors (semi-HMM fold by fold, mean per run; scripts/diagnose_errors.py):")
            for k, label in zip(diag, ("merged solos", "badly split solos", "FA overlapping a solo")):
                ma, mb = (np.mean([r[k] for r in groups[g]]) for g in (a, b))
                print(f"   {label:24s} {a} {ma:5.1f} | {b} {mb:5.1f} | diff {mb - ma:+.1f}")
        print("With 3 seeds per group, a difference smaller than the standard deviations is inconclusive.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
