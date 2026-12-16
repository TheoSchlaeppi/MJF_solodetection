"""CLI : diagnostic complet des erreurs d'un run (semi-HMM, réglages choisis fold par fold).

Relit <run>/fold*/val_preds.npz et <run>/semihmm_report.json (lancer eval_semihmm.py avant), puis :

1. Chaque solo ANNOTÉ reçoit UNE cause, dans cet ordre :
   trouvé            apparié (IoU >= 0,5) avec le bon instrument
   mauvais instr.    apparié, mais mauvais instrument
   fusionné          une prédiction couvre >= 50 % de lui ET d'un autre solo annoté
   mal découpé       touché par une prédiction, mais IoU < 0,5
   pas détecté       aucune prédiction ne le touche ; selon ce que le réseau voit (fenêtres p(solo) >= 0,5) :
     - entendu (>= 50 % des fenêtres)   -> le DÉCODAGE l'a supprimé
     - à moitié (20-50 %)
     - pas entendu (< 20 %)              -> le MODÈLE ne l'entend pas
   Puis par durée et par famille d'instrument.
2. Chaque solo PRÉDIT non apparié (fausse alarme) : au début (règle intro/solo), touche un solo annoté (déborde,
   mal découpé), ou isolé ; avec sa durée et sa confiance.
3. Sensibilité du décodage : mêmes réglages, pénalité par solo (solo_cost) changée. Diagnostic seulement (pas fold par
   fold) : dit si le décodage peut récupérer les solos courts, et à quel prix en fausses alarmes.

    .venv\\Scripts\\python.exe scripts/diagnose_errors.py --run outputs/runs/bigru_mert_panns_video

Écrit <run>/diagnostic.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from eval_semihmm import WINDOW_S, load_items, run_decoder  # noqa: E402
from solodetection.data.instruments import FAMILIES  # noqa: E402
from solodetection.evaluation.metrics import INTRO_START_S, aggregate_segments, iou, match_segments  # noqa: E402
from solodetection.inference.semi_hmm import SemiHMMParams  # noqa: E402

DUR_BINS = ((0, 15), (15, 22), (22, 30), (30, 60), (60, 120), (120, np.inf))
CAUSES = ("trouvé", "mauvais instr.", "fusionné", "mal découpé",
          "pas détecté : entendu", "pas détecté : à moitié", "pas détecté : pas entendu")


def overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def window_slice(a: float, b: float, n: int) -> slice:
    return slice(int(a / WINDOW_S), min(n, int(np.ceil(b / WINDOW_S))))


def matching(pred, gt):
    pairs = sorted(((iou((p.start_s, p.end_s), g[:2]), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)),
                   reverse=True)
    p2g = {}
    for v, i, j in pairs:
        if v < 0.5:
            break
        if i not in p2g and j not in p2g.values():
            p2g[i] = j
    return p2g


def diagnose(items, preds) -> tuple[list[dict], list[dict]]:
    solos, fps = [], []
    for it, pred in zip(items, preds):
        gt, ps = it["gt"], it["p_solo"]
        p2g = matching(pred, gt)
        g2p = {j: i for i, j in p2g.items()}
        covers = [[j for j, g in enumerate(gt) if overlap(p.start_s, p.end_s, g[0], g[1]) >= 0.5 * (g[1] - g[0])]
                  for p in pred]
        for j, (a, b, fam) in enumerate(gt):
            w = ps[window_slice(a, b, len(ps))]
            heard = float((w >= 0.5).mean()) if len(w) else 0.0
            if j in g2p:
                cause = "trouvé" if pred[g2p[j]].family == fam else "mauvais instr."
            elif any(j in c and len(c) > 1 for c in covers):
                cause = "fusionné"
            elif any(overlap(p.start_s, p.end_s, a, b) > 0 for p in pred):
                cause = "mal découpé"
            else:
                cause = ("pas détecté : entendu" if heard >= 0.5 else
                         "pas détecté : à moitié" if heard >= 0.2 else "pas détecté : pas entendu")
            solos.append({"video": it["name"], "start_s": a, "end_s": b, "dur": b - a, "family": FAMILIES[fam],
                          "cause": cause, "heard": heard, "p_mean": float(w.mean()) if len(w) else 0.0})
        for i, p in enumerate(pred):
            if i in p2g:
                continue
            touches = any(overlap(p.start_s, p.end_s, g[0], g[1]) > 0 for g in gt)
            kind = ("touche un solo annoté" if touches else
                    "début (intro/solo)" if p.start_s <= INTRO_START_S else "isolé")
            w = ps[window_slice(p.start_s, p.end_s, len(ps))]
            fps.append({"video": it["name"], "start_s": p.start_s, "end_s": p.end_s, "dur": p.end_s - p.start_s,
                        "kind": kind, "family": FAMILIES[p.family], "p_mean": float(w.mean()) if len(w) else 0.0})
    return solos, fps


def print_table(title: str, rows: list[tuple[str, list]], cols: tuple[str, ...]):
    print(f"\n{title}")
    w = max(len(r[0]) for r in rows)
    print(f"  {'':{w}s}  " + "  ".join(f"{c[:11]:>11s}" for c in cols))
    for name, vals in rows:
        print(f"  {name:{w}s}  " + "  ".join(f"{v:>11}" for v in vals))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="dossier du run (outputs/runs/<nom>)")
    args = p.parse_args()
    run = Path(args.run)
    rep_file = run / "semihmm_report.json"
    if not rep_file.exists():
        raise SystemExit(f"{rep_file} absent : lancer d'abord scripts/eval_semihmm.py --run {run}")
    rep = json.loads(rep_file.read_text(encoding="utf-8"))
    params = {int(f): SemiHMMParams(**v) for f, v in rep["semi_hmm"]["nested_params"].items()}
    items = load_items(run)
    preds = [run_decoder(it, params[it["fold"]]) for it in items]
    solos, fps = diagnose(items, preds)
    seg = aggregate_segments([match_segments(pr, it["gt"]) for it, pr in zip(items, preds)])

    n = len(solos)
    print(f"{run.name} : {len(items)} vidéos, {n} solos annotés, {sum(len(x) for x in preds)} prédits "
          f"(semi-HMM fold par fold, F1 inst {seg['f1_inst']:.3f})")

    c = Counter(s["cause"] for s in solos)
    print("\n1. Solos annotés : une cause chacun")
    for k in CAUSES:
        print(f"  {k:28s} {c[k]:4d}  ({100 * c[k] / n:4.1f} %)")

    def bucket(lo, hi):
        return [s for s in solos if lo <= s["dur"] < hi]
    rows = []
    for lo, hi in DUR_BINS:
        b = bucket(lo, hi)
        cb = Counter(s["cause"] for s in b)
        rows.append((f"{lo:.0f}-{'∞' if hi == np.inf else f'{hi:.0f}'} s ({len(b)})", [cb[k] for k in CAUSES]))
    print_table("   par durée du solo (nombre de solos)", rows, CAUSES)
    rows = []
    for f in FAMILIES:
        b = [s for s in solos if s["family"] == f]
        cb = Counter(s["cause"] for s in b)
        rows.append((f"{f} ({len(b)})", [cb[k] for k in CAUSES]))
    print_table("   par famille", rows, CAUSES)

    print("\n   « pas détecté » : ce que voit le réseau (p(solo) moyen sur le solo, part des fenêtres >= 0,5)")
    for s in sorted((s for s in solos if s["cause"].startswith("pas détecté")), key=lambda s: -s["heard"]):
        print(f"    {s['cause'][14:]:11s} {s['dur']:4.0f} s {s['family']:9s} p moyen {s['p_mean']:.2f} "
              f"fenêtres {100 * s['heard']:3.0f} %  {s['start_s']:5.0f} s  {Path(s['video']).stem[:50]}")

    print(f"\n2. Fausses alarmes : {len(fps)}")
    ck = Counter(f["kind"] for f in fps)
    for k in ("début (intro/solo)", "touche un solo annoté", "isolé"):
        b = [f for f in fps if f["kind"] == k]
        if b:
            print(f"  {k:24s} {len(b):3d} | durée médiane {np.median([f['dur'] for f in b]):4.0f} s | "
                  f"p(solo) moyen {np.mean([f['p_mean'] for f in b]):.2f}")
    print("   isolées :")
    for f in sorted((f for f in fps if f["kind"] == "isolé"), key=lambda f: -f["p_mean"]):
        print(f"    {f['dur']:4.0f} s {f['family']:9s} p {f['p_mean']:.2f}  {f['start_s']:5.0f} s  {Path(f['video']).stem[:50]}")

    print("\n3. Sensibilité du décodage : solo_cost changé, autres réglages de chaque fold gardés "
          "(diagnostic, pas un score honnête)")
    print(f"  {'solo_cost':>9s}  {'F1 inst':>7s}  {'prédits':>7s}  {'trouvés':>7s}  {'FA':>4s}  "
          f"{'courts <30 s trouvés':>20s}  {'longs >=30 s trouvés':>20s}")
    sens = []
    short = sum(1 for s in solos if s["dur"] < 30)
    for cost in (0.0, 2.0, 4.0, 7.0, 10.0, 15.0, None):
        pp = [run_decoder(it, params[it["fold"]] if cost is None else replace(params[it["fold"]], solo_cost=cost))
              for it in items]
        sl, _ = diagnose(items, pp)
        a = aggregate_segments([match_segments(pr, it["gt"]) for it, pr in zip(items, pp)])
        ok_s = sum(1 for s in sl if s["cause"] == "trouvé" and s["dur"] < 30)
        ok_l = sum(1 for s in sl if s["cause"] == "trouvé" and s["dur"] >= 30)
        label = "choisi" if cost is None else f"{cost:.0f}"
        print(f"  {label:>9s}  {a['f1_inst']:7.3f}  {a['n_pred']:7d}  {a['tp']:7d}  {a['n_pred'] - a['tp']:4d}  "
              f"{ok_s:>13d} / {short:<4d}  {ok_l:>13d} / {n - short:<4d}")
        sens.append({"solo_cost": cost, "f1_inst": a["f1_inst"], "n_pred": a["n_pred"], "tp": a["tp"],
                     "short_found": ok_s, "long_found": ok_l})

    out = {"run": run.name, "causes": dict(c), "false_alarms": dict(ck), "solos": solos, "fps": fps,
           "solo_cost_sensitivity": sens}
    (run / "diagnostic.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                        encoding="utf-8")
    print(f"\nÉcrit : {run / 'diagnostic.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
