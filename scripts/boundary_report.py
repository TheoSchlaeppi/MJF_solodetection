"""CLI: solo boundaries within ± 0.5 / 3 / 5 s (JSD method), starts and ends separately, semi-HMM fold by fold.

Rereads <run>/fold*/val_preds.npz and <run>/semihmm_report.json (run eval_semihmm.py first); touches no video and
no feature.

1. Precision / recall / F1 of starts and ends at each tolerance (one-to-one matching of boundaries).
2. For each ANNOTATED start (end): is the closest predicted boundary right (± 3 s), early, late, or missing
   (nothing within ± 30 s)? "Start late" = the beginning of the solo is missed.
3. The same on found solos only (IoU >= 0.5): what is left to gain by moving the boundaries.
Annotated solos that start within the first second ("free" boundaries, the JSD warns about them) are counted
apart.

    .venv\\python.exe scripts/boundary_report.py --run outputs/runs/bigru_mert_panns_video

Writes <run>/boundary_report.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from eval_semihmm import load_items, run_decoder  # noqa: E402
from solodetection.evaluation.boundaries import (TOLERANCES_S, error_profile, hit_rate, prf,  # noqa: E402
                                                 signed_errors)
from solodetection.evaluation.metrics import aggregate_segments, iou, match_segments  # noqa: E402
from solodetection.inference.semi_hmm import SemiHMMParams  # noqa: E402

FREE_START_S = 1.0   # an annotated solo starting before this: "free" start (start of the video)


def found_pairs(pred, gt) -> list[tuple[int, int]]:
    """IoU >= 0.5 matching, one-to-one, largest IoU first (like metrics.match_segments)."""
    pairs = sorted(((iou((p.start_s, p.end_s), g[:2]), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)),
                   reverse=True)
    used_p, used_g, out = set(), set(), []
    for v, i, j in pairs:
        if v < 0.5:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            out.append((i, j))
    return out


def fmt_profile(name: str, p: dict) -> str:
    n = max(p["n"], 1)
    return (f"  {name:26s} {p['n']:4d} | right {p['ok']:3d} ({100 * p['ok'] / n:3.0f} %) | "
            f"early {p['early']:3d} ({100 * p['early'] / n:3.0f} %) | late {p['late']:3d} "
            f"({100 * p['late'] / n:3.0f} %) | nothing within ± 30 s {p['none']:3d} | signed median "
            f"{p['median_signed_s']:+5.1f} s, absolute {p['median_abs_s']:4.1f} s")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder (outputs/runs/<name>)")
    p.add_argument("--tol", type=float, default=3.0, help="tolerance for right / early / late (s)")
    args = p.parse_args()
    run = Path(args.run)
    rep_file = run / "semihmm_report.json"
    if not rep_file.exists():
        raise SystemExit(f"{rep_file} missing: run scripts/eval_semihmm.py --run {run} first")
    rep = json.loads(rep_file.read_text(encoding="utf-8"))
    params = {int(f): SemiHMMParams(**v) for f, v in rep["semi_hmm"]["nested_params"].items()}
    items = load_items(run)
    preds = [run_decoder(it, params[it["fold"]]) for it in items]
    seg = aggregate_segments([match_segments(pr, it["gt"]) for it, pr in zip(items, preds)])

    out: dict = {"run": run.name, "tol_profile_s": args.tol, "segment_f1_inst": seg["f1_inst"]}
    print(f"{run.name}: {len(items)} videos, {seg['n_gt']} annotated solos, {seg['n_pred']} predicted, "
          f"{seg['tp']} found at IoU >= 0.5 (F1 inst {seg['f1_inst']:.3f})")

    print("\n1. Boundaries only, one-to-one matching (precision / recall / F1)")
    print(f"  {'':8s} " + "  ".join(f"{'± ' + format(t, 'g') + ' s':>20s}" for t in TOLERANCES_S))
    out["hit_rate"] = {}
    for kind, k in (("starts", 0), ("ends", 1)):
        row = {}
        for t in TOLERANCES_S:
            row[t] = prf([hit_rate([s.start_s if k == 0 else s.end_s for s in pr], [g[k] for g in it["gt"]], t)
                          for it, pr in zip(items, preds)])
        out["hit_rate"][kind] = {str(t): v for t, v in row.items()}
        print(f"  {kind:8s} " + "  ".join(f"{v['precision']:.2f} / {v['recall']:.2f} / {v['f1']:.2f}".rjust(20)
                                          for v in row.values()))

    print(f"\n2. Each annotated boundary against the closest predicted boundary (right = ± {args.tol:g} s)")
    out["profile"] = {}
    for kind, k in (("starts", 0), ("ends", 1)):
        all_e, free_e, rest_e = [], [], []
        for it, pr in zip(items, preds):
            e = signed_errors([s.start_s if k == 0 else s.end_s for s in pr], [g[k] for g in it["gt"]])
            for g, x in zip(it["gt"], e):
                all_e.append(x)
                (free_e if g[0] <= FREE_START_S else rest_e).append(x)
        prof = {"all": error_profile(all_e, args.tol),
                f"solo at 0:00 (<= {FREE_START_S:g} s)": error_profile(free_e, args.tol),
                "others": error_profile(rest_e, args.tol)}
        out["profile"][kind] = prof
        print(f" {kind}")
        for name, v in prof.items():
            print(fmt_profile(name, v))

    print("\n3. Found solos (IoU >= 0.5) only: signed gap of their boundaries")
    out["found"] = {}
    on, off = [], []
    for it, pr in zip(items, preds):
        for i, j in found_pairs(pr, it["gt"]):
            on.append(pr[i].start_s - it["gt"][j][0])
            off.append(pr[i].end_s - it["gt"][j][1])
    for kind, e in (("starts", on), ("ends", off)):
        v = error_profile(e, args.tol)
        out["found"][kind] = v
        print(fmt_profile(kind, v))

    (run / "boundary_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nWritten: {run / 'boundary_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
