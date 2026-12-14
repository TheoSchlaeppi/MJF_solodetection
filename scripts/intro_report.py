"""CLI : les intros prises pour des solos, et les solos du début de vidéo, pour un ou plusieurs runs.

Relit les probabilités hors-fold (<run>/fold*/val_preds.npz) et décode avec le semi-HMM, réglages choisis fold par
fold (sur les 4 autres folds, comme le chiffre « fold par fold » de eval_semihmm.py). Puis, au début de la vidéo
(solo qui commence dans les --start-s premières secondes, 15 par défaut) :
- solos annotés : trouvés (IoU >= 0,5), mal découpés (chevauchés par une prédiction, IoU < 0,5), pas vus du tout ;
- solos prédits : corrects, « intro » (aucun solo annoté ne les touche), mal découpés (touchent un solo annoté).
Le run de référence (bigru_mert_panns_video, semi-HMM, 76 vidéos) a 18 solos annotés au début (14 trouvés,
3 mal découpés, 1 pas vu) et 10 intros prises pour des solos.

    .venv\\Scripts\\python.exe scripts/intro_report.py --run outputs/runs/bigru_mert_panns_video outputs/runs/bigru_mert_panns_video_pos

Écrit <run>/intro_report.json. Quelques minutes par run (grille du semi-HMM).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from eval_semihmm import HMM_GRID, configs, load_items, run_decoder, select, video_stats  # noqa: E402
from solodetection.evaluation.metrics import aggregate_segments, iou, match_segments  # noqa: E402
from solodetection.inference.semi_hmm import SemiHMMParams  # noqa: E402


def overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return min(a[1], b[1]) > max(a[0], b[0])


def intro_counts(items: list[dict], preds: list[list], start_s: float) -> dict:
    """Comptages au début de la vidéo ; même appariement que match_segments (un-à-un, plus grand IoU d'abord)."""
    c = {k: 0 for k in ("gt_debut", "gt_trouves", "gt_mal_decoupes", "gt_pas_vus",
                        "pred_debut", "pred_corrects", "pred_intros", "pred_mal_decoupes")}
    intros = []
    for it, pred in zip(items, preds):
        gt = it["gt"]
        pairs = sorted(((iou((p.start_s, p.end_s), g[:2]), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)),
                       reverse=True)
        used_p, used_g = set(), set()
        for v, i, j in pairs:
            if v < 0.5:
                break
            if i not in used_p and j not in used_g:
                used_p.add(i)
                used_g.add(j)
        for j, g in enumerate(gt):
            if g[0] <= start_s:
                c["gt_debut"] += 1
                hit = any(overlaps((p.start_s, p.end_s), g[:2]) for p in pred)
                c["gt_trouves" if j in used_g else "gt_mal_decoupes" if hit else "gt_pas_vus"] += 1
        for i, p in enumerate(pred):
            if p.start_s > start_s:
                continue
            c["pred_debut"] += 1
            if i in used_p:
                c["pred_corrects"] += 1
            elif any(overlaps((p.start_s, p.end_s), g[:2]) for g in gt):
                c["pred_mal_decoupes"] += 1
            else:
                c["pred_intros"] += 1
                intros.append({"video": it["name"], "debut_s": p.start_s, "fin_s": p.end_s})
    return {**c, "intros": intros}


def report_run(run: Path, start_s: float, workers: int | None) -> dict:
    items = load_items(run)
    folds = np.array([it["fold"] for it in items])
    params = configs(SemiHMMParams, HMM_GRID)
    with ProcessPoolExecutor(workers) as ex:
        stats = list(ex.map(partial(video_stats, params), items))
    counts = np.array([[[s[k] for k in ("tp", "tp_inst", "n_pred", "n_gt")] for s in row] for row in stats])
    chosen = {int(f): select(counts, folds != f) for f in np.unique(folds)}
    preds = [run_decoder(it, params[chosen[it["fold"]]]) for it in items]
    seg = aggregate_segments([match_segments(p, it["gt"], intro_s=start_s) for it, p in zip(items, preds)])
    return {"run": run.name, "videos": len(items), "start_s": start_s,
            "trouves": seg["tp"], "faux_positifs": seg["n_pred"] - seg["tp"], "rates": seg["n_gt"] - seg["tp"],
            "f1": seg["f1"], "f1_inst": seg["f1_inst"], "f1_inst_intro": seg["f1_inst_intro"],
            **intro_counts(items, preds, start_s)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", nargs="+", required=True, help="dossier(s) de run (outputs/runs/<nom>)")
    p.add_argument("--start-s", type=float, default=15.0, help="« début de la vidéo » : les N premières secondes")
    p.add_argument("--workers", type=int, default=None, help="processus parallèles (défaut : tous les cœurs)")
    args = p.parse_args()

    rows = []
    for run in map(Path, args.run):
        print(f"{run.name} ...", flush=True)
        r = report_run(run, args.start_s, args.workers)
        (run / "intro_report.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append(r)

    cols = [("trouves", "trouvés"), ("faux_positifs", "FP"), ("rates", "ratés"), ("f1_inst", "F1 inst"),
            ("f1_inst_intro", "F1 inst + intro/solo"),
            ("pred_intros", "intros prises"), ("pred_mal_decoupes", "FP début mal déc."),
            ("gt_trouves", "solos début trouvés"), ("gt_mal_decoupes", "mal déc."), ("gt_pas_vus", "pas vus")]
    w = max(len(r["run"]) for r in rows)
    print(f"\nSemi-HMM fold par fold ; début = {args.start_s:.0f} premières secondes\n")
    print(f"{'run':{w}s}  " + "  ".join(f"{h:>{max(len(h), 5)}s}" for _, h in cols))
    for r in rows:
        cells = [f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k, _ in cols]
        print(f"{r['run']:{w}s}  " + "  ".join(f"{c:>{max(len(h), 5)}s}" for c, (_, h) in zip(cells, cols)))
    for r in rows:
        print(f"\n{r['run']} : {r['gt_debut']} solos annotés au début, {r['pred_intros']} intros prises pour des solos")
        for x in r["intros"]:
            print(f"  {x['debut_s']:5.0f} → {x['fin_s']:5.0f} s  {Path(x['video']).stem[:70]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
