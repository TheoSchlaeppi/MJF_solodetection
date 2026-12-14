"""CLI : comparer le décodage semi-HMM aux règles actuelles, SANS réentraîner (validation seulement).

Relit les probabilités hors-fold d'un run (<run>/fold*/val_preds.npz) et décode avec les deux méthodes.
Deux chiffres pour chacune :
- « même protocole que cv_report » : réglages choisis et évalués sur les mêmes vidéos (optimiste) ;
- « fold par fold » : réglages choisis sur 4 folds, évalués sur le 5e. C'est le chiffre à comparer, les deux
  méthodes n'ayant pas le même nombre de réglages.
Durées et transitions du semi-HMM : apprises sur les folds autres que celui de la vidéo décodée.
Écrit <run>/semihmm_report.json (comparaison) et <run>/semihmm_params.json (réglages choisis sur toutes les
vidéos hors-fold + durées et transitions de tout le dev), que predict.py et evaluate.py utilisent ensuite.
Lancé automatiquement à la fin de train.py quand il y a plusieurs folds. Ne touche pas à decode_params.json ni cv_report.json.

    .venv\\Scripts\\python.exe scripts/eval_semihmm.py --run outputs/runs/bigru_mert_panns_video
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.dataset import gt_segments  # noqa: E402
from solodetection.data.instruments import FAMILIES  # noqa: E402
from solodetection.evaluation.metrics import aggregate_segments, match_segments  # noqa: E402
from solodetection.inference.postprocess import DEFAULT_GRID, DecodeParams, _redundant, decode  # noqa: E402
from solodetection.inference.semi_hmm import PARAMS_FILE, SemiHMMParams, decode_semi_hmm, fit_prior, save_semi_hmm  # noqa: E402
from solodetection.utils.paths import repo_path  # noqa: E402

WINDOW_S = 0.5
HMM_GRID = {
    "evidence": (0.06, 0.12, 0.25, 0.5, 0.75, 1.0),
    "bias": (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0),
    "inst_weight": (0.25, 0.5, 1.0, 1.5),
    "solo_cost": (0.0, 2.0, 4.0, 7.0, 10.0, 15.0),
}


def configs(cls, grid: dict) -> list:
    return [cls(**dict(zip(grid, v))) for v in itertools.product(*grid.values())]


def run_decoder(item: dict, P) -> list:
    if isinstance(P, SemiHMMParams):
        return decode_semi_hmm(item["p_solo"], item["p_inst"], item["prior"], P, WINDOW_S)
    return decode(item["p_solo"], item["p_inst"], WINDOW_S, P)


def video_stats(params: list, item: dict) -> list[dict]:
    """Une vidéo, toutes les configurations -> comptages par configuration."""
    return [match_segments(run_decoder(item, P), item["gt"]) for P in params]


def select(counts: np.ndarray, videos: np.ndarray) -> int:
    """Meilleure configuration sur ces vidéos : F1 avec instrument, puis F1 (comme tune_params).
    counts : (vidéos, configurations, [tp, tp_inst, n_pred, n_gt])."""
    tp, tpi, n_pred, n_gt = counts[videos].sum(0).T
    return int(np.lexsort((-2 * tp / (n_pred + n_gt), -2 * tpi / (n_pred + n_gt)))[0])


def count_fused(items: list[dict], preds: list[list], max_gap_s: float) -> tuple[int, int]:
    """(paires de solos consécutifs couvertes à >= 50 % chacune par UN seul solo prédit, nombre de paires)."""
    fused = total = 0
    for it, segs in zip(items, preds):
        gt = sorted(it["gt"])
        for pair in zip(gt, gt[1:]):
            if pair[1][0] - pair[0][1] > max_gap_s:
                continue
            total += 1
            fused += any(all(min(s.end_s, g[1]) - max(s.start_s, g[0]) >= 0.5 * (g[1] - g[0]) for g in pair)
                         for s in segs)
    return fused, total


def load_items(run: Path) -> list[dict]:
    recs = {r.video_filename: r for r in load_recordings(repo_path("annotations/solos_timecodes_split.csv"))}
    items = []
    for f in sorted(run.glob("fold*/val_preds.npz")):
        z = np.load(f)
        for i, name in enumerate(z["names"]):
            rec = recs[str(name)]
            if rec.split == "exclu":   # run antérieur à l'exclusion de la vidéo
                continue
            if rec.split != "dev":
                raise SystemExit(f"{name} n'est pas une vidéo de dev : le test ne sert pas ici")
            items.append({"name": str(name), "fold": int(f.parent.name[4:]), "gt": gt_segments(rec),
                          "p_solo": z[f"p_solo_{i}"], "p_inst": z[f"p_inst_{i}"]})
    if len({it["fold"] for it in items}) < 2:
        raise SystemExit(f"Il faut au moins 2 folds dans {run}/fold*/val_preds.npz (train.py --folds all)")
    for fold in {it["fold"] for it in items}:
        prior = fit_prior([(it["gt"], len(it["p_solo"]) * WINDOW_S) for it in items if it["fold"] != fold],
                          len(FAMILIES))
        for it in items:
            if it["fold"] == fold:
                it["prior"] = prior
    return items


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="dossier du run (outputs/runs/<nom>)")
    p.add_argument("--workers", type=int, default=None, help="processus parallèles (défaut : tous les cœurs)")
    args = p.parse_args()

    run = Path(args.run)
    items = load_items(run)
    folds = np.array([it["fold"] for it in items])
    everything = np.ones(len(items), bool)
    methods = {"regles": [P for P in configs(DecodeParams, DEFAULT_GRID) if not _redundant(P)],
               "semi_hmm": configs(SemiHMMParams, HMM_GRID)}

    report, nested_stats = {}, {}
    for name, params in methods.items():
        print(f"\n=== {name} : {len(params)} réglages x {len(items)} vidéos ===", flush=True)
        with ProcessPoolExecutor(args.workers) as ex:
            stats = list(ex.map(partial(video_stats, params), items))
        counts = np.array([[[s[k] for k in ("tp", "tp_inst", "n_pred", "n_gt")] for s in row] for row in stats])

        best = select(counts, everything)
        chosen = {int(f): select(counts, folds != f) for f in np.unique(folds)}
        nested_stats[name] = [row[chosen[it["fold"]]] for row, it in zip(stats, items)]
        preds = [run_decoder(it, params[chosen[it["fold"]]]) for it in items]
        r = report[name] = {
            "same_protocol": aggregate_segments([row[best] for row in stats]),
            "params": params[best].to_dict(),
            "nested": aggregate_segments(nested_stats[name]),
            "nested_f1_inst_per_fold": {f: aggregate_segments([s for s, g in zip(nested_stats[name], folds) if g == f])
                                        ["f1_inst"] for f in chosen},
            "nested_params": {f: params[c].to_dict() for f, c in chosen.items()},
            "nested_fused_chained_3s": count_fused(items, preds, 3.0),
            "nested_fused_all": count_fused(items, preds, np.inf),
        }
        for label, key in (("même protocole que cv_report", "same_protocol"), ("fold par fold", "nested")):
            s = r[key]
            print(f"  {label:29s} F1 inst {s['f1_inst']:.3f} | F1 {s['f1']:.3f} | précision {s['precision']:.3f} | "
                  f"rappel {s['recall']:.3f} | {s['tp']} trouvés / {s['n_pred']} prédits / {s['n_gt']} annotés")
            print(f"  {'  + règle intro/solo':29s} F1 inst {s['f1_inst_intro']:.3f} | F1 {s['f1_intro']:.3f} | "
                  f"précision {s['precision_intro']:.3f} | {s['n_intro']} intro/solo au début non comptés")
        print("  F1 inst par fold :", {f: round(v, 3) for f, v in r["nested_f1_inst_per_fold"].items()})
        print(f"  solos fusionnés : {r['nested_fused_chained_3s']} (enchaînés <= 3 s), {r['nested_fused_all']} (tous)")
        print(f"  réglages : {r['params']}")

    rng, diff = np.random.default_rng(0), []
    for _ in range(4000):
        idx = rng.integers(0, len(items), len(items))
        a, b = (aggregate_segments([nested_stats[m][i] for i in idx])["f1_inst"] for m in ("regles", "semi_hmm"))
        diff.append(b - a)
    report["nested_diff_f1_inst_ci95"] = np.percentile(diff, [2.5, 97.5]).tolist()
    report["nested_p_semi_hmm_better"] = float(np.mean(np.array(diff) > 0))
    lo, hi = report["nested_diff_f1_inst_ci95"]
    print(f"\nsemi-HMM - règles (fold par fold, bootstrap sur les vidéos) : IC 95 % [{lo:+.3f} ; {hi:+.3f}], "
          f"mieux dans {100 * report['nested_p_semi_hmm_better']:.0f} % des tirages")
    out = run / "semihmm_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    prior = fit_prior([(it["gt"], len(it["p_solo"]) * WINDOW_S) for it in items], len(FAMILIES))
    save_semi_hmm(run / PARAMS_FILE, SemiHMMParams(**report["semi_hmm"]["params"]), prior)
    print(f"Écrit : {out} et {PARAMS_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
