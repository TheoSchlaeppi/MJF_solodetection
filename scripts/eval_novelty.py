"""CLI : la nouveauté de Foote coupe-t-elle mieux les solos enchaînés ? SANS réentraîner (validation seulement).

Relit les probabilités hors-fold d'un run (<run>/fold*/val_preds.npz) et les réglages semi-HMM choisis fold par
fold par eval_semihmm.py (<run>/semihmm_report.json, à lancer avant). Ajoute au semi-HMM un bonus d'enchaînement
« poids × nouveauté » (inference/novelty.py), calculé sur les features en cache, et compare à poids = 0 (le
semi-HMM actuel, à l'identique).

Réglages de la nouveauté (source audio / vidéo / les deux, largeur du noyau, poids) : choisis sur 4 folds, évalués sur
le 5e, comme le « fold par fold » d'eval_semihmm.py. Les réglages du semi-HMM ne sont pas re-choisis.
Écrit <run>/novelty_report.json. Ne touche à aucun autre fichier du run.

    .venv\\Scripts\\python.exe scripts/eval_novelty.py --run outputs/runs/bigru_mert_panns_video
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
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402

from eval_semihmm import WINDOW_S, count_fused, load_items, select  # noqa: E402
from solodetection.data.dataset import load_raw  # noqa: E402
from solodetection.evaluation.metrics import aggregate_segments, match_segments  # noqa: E402
from solodetection.inference.novelty import SOURCES, chain_bonus  # noqa: E402
from solodetection.inference.semi_hmm import SemiHMMParams, decode_semi_hmm  # noqa: E402
from solodetection.utils.paths import features_root, repo_path  # noqa: E402

STEP_S = 1.0
KERNELS_S = (8.0, 16.0, 32.0)
WEIGHTS = (1.0, 2.0, 4.0, 8.0, 16.0)
CACHE_DIR = "outputs/novelty_cache"   # nouveautés par vidéo : ne dépendent que des features, pas du run


def novelty_curves(name: str) -> dict[str, np.ndarray]:
    """Toutes les nouveautés d'une vidéo, clé « source|noyau », en cache sur disque."""
    cache = repo_path(CACHE_DIR) / f"{name}.npz"
    keys = [f"{s}|{k:g}" for s in SOURCES for k in KERNELS_S]
    if cache.exists():
        with np.load(cache) as z:
            if all(k in z.files for k in keys):
                return {k: z[k] for k in keys}
    raw = load_raw(features_root(), name, ("mert", "panns", "video"))
    out = {f"{s}|{k:g}": chain_bonus(raw, s, k, WINDOW_S, STEP_S) for s in SOURCES for k in KERNELS_S}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def configs() -> list[tuple[str | None, float]]:
    """(clé de nouveauté, poids) ; (None, 0) = semi-HMM actuel."""
    return [(None, 0.0)] + [(f"{s}|{k:g}", w) for s, k, w in itertools.product(SOURCES, KERNELS_S, WEIGHTS)]


def decode_item(item: dict, cfg: tuple[str | None, float]) -> list:
    key, w = cfg
    return decode_semi_hmm(item["p_solo"], item["p_inst"], item["prior"], item["params"], WINDOW_S, STEP_S,
                           novelty=None if key is None else item["novelty"][key], novelty_weight=w)


def chained_boundaries(segs: list[tuple[float, float]], max_gap_s: float) -> list[float]:
    """Frontières entre deux solos consécutifs séparés de <= max_gap_s (milieu du trou)."""
    segs = sorted(segs)
    return [(a[1] + b[0]) / 2 for a, b in zip(segs, segs[1:]) if b[0] - a[1] <= max_gap_s]


def boundary_counts(pred: list, gt: list, max_gap_s: float = 3.0, tol_s: float = 3.0) -> tuple[int, int, int]:
    """(frontières annotées retrouvées à tol_s près, frontières prédites, frontières annotées) entre solos enchaînés.
    Appariement glouton un pour un, comme mir_eval à tolérance fixe."""
    ref = chained_boundaries([(g[0], g[1]) for g in gt], max_gap_s)
    est = chained_boundaries([(s.start_s, s.end_s) for s in pred], max_gap_s)
    used, hits = set(), 0
    for r in ref:
        cands = [(abs(e - r), i) for i, e in enumerate(est) if i not in used and abs(e - r) <= tol_s]
        if cands:
            used.add(min(cands)[1])
            hits += 1
    return hits, len(est), len(ref)


def video_stats(cfgs: list, item: dict) -> list[dict]:
    out = []
    for cfg in cfgs:
        pred = decode_item(item, cfg)
        s = match_segments(pred, item["gt"])
        s["b_hit"], s["b_pred"], s["b_ref"] = boundary_counts(pred, item["gt"])
        out.append(s)
    return out


def boundary_f(stats: list[dict]) -> dict:
    hit, n_pred, n_ref = (sum(s[k] for s in stats) for k in ("b_hit", "b_pred", "b_ref"))
    p, r = hit / max(n_pred, 1), hit / max(n_ref, 1)
    return {"precision": p, "recall": r, "f": 2 * p * r / max(p + r, 1e-9), "hit": hit, "n_pred": n_pred,
            "n_ref": n_ref}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="dossier du run (outputs/runs/<nom>)")
    p.add_argument("--workers", type=int, default=None, help="processus parallèles (défaut : tous les cœurs)")
    args = p.parse_args()

    run = Path(args.run)
    report_file = run / "semihmm_report.json"
    if not report_file.exists():
        raise SystemExit(f"{report_file} manquant : lancer d'abord scripts/eval_semihmm.py --run {run}")
    nested = json.loads(report_file.read_text(encoding="utf-8"))["semi_hmm"]["nested_params"]
    items = load_items(run)
    for it in items:
        it["params"] = SemiHMMParams(**nested[str(it["fold"])])

    print(f"Nouveautés de {len(items)} vidéos (cache : {CACHE_DIR}) ...", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        for it, nov in zip(items, ex.map(novelty_curves, [it["name"] for it in items])):
            it["novelty"] = nov

    cfgs = configs()
    print(f"{len(cfgs)} réglages x {len(items)} vidéos ...", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        stats = list(ex.map(partial(video_stats, cfgs), items))
    counts = np.array([[[s[k] for k in ("tp", "tp_inst", "n_pred", "n_gt")] for s in row] for row in stats])
    folds = np.array([it["fold"] for it in items])
    chosen = {int(f): select(counts, folds != f) for f in np.unique(folds)}

    def summary(pick) -> dict:
        rows = [stats[i][pick(it)] for i, it in enumerate(items)]
        preds = [decode_item(it, cfgs[pick(it)]) for it in items]
        return {"segments": aggregate_segments(rows), "chained_boundaries_3s": boundary_f(rows),
                "fused_chained_3s": count_fused(items, preds, 3.0), "fused_all": count_fused(items, preds, np.inf)}

    report = {"base": summary(lambda it: 0), "novelty": summary(lambda it: chosen[it["fold"]]),
              "nested_config": {f: {"novelty": cfgs[c][0], "weight": cfgs[c][1]} for f, c in chosen.items()}}
    for label, key in (("semi-HMM actuel", "base"), ("+ nouveauté (fold par fold)", "novelty")):
        r = report[key]
        s, b = r["segments"], r["chained_boundaries_3s"]
        print(f"\n{label}\n  F1 inst {s['f1_inst']:.3f} | F1 {s['f1']:.3f} | précision {s['precision']:.3f} | "
              f"rappel {s['recall']:.3f} | {s['tp']} trouvés / {s['n_pred']} prédits / {s['n_gt']} annotés")
        print(f"  frontières solo -> solo (3 s) : F {b['f']:.3f} | {b['hit']} retrouvées / {b['n_ref']} annotées, "
              f"{b['n_pred']} prédites")
        print(f"  solos fusionnés : {r['fused_chained_3s']} (enchaînés <= 3 s), {r['fused_all']} (tous)")
    print("\nRéglages choisis par fold :", report["nested_config"])

    # Par réglage, sur toutes les vidéos (optimiste, pour voir quelle source et quel noyau aident).
    report["per_config_all_videos"] = [
        {"novelty": c[0], "weight": c[1], **{k: v for k, v in aggregate_segments([row[i] for row in stats]).items()
                                             if k in ("f1_inst", "f1", "precision", "recall")},
         "chained_boundaries_f": boundary_f([row[i] for row in stats])["f"]} for i, c in enumerate(cfgs)]

    rng, diff = np.random.default_rng(0), []
    base_rows = [row[0] for row in stats]
    nov_rows = [row[chosen[it["fold"]]] for row, it in zip(stats, items)]
    for _ in range(4000):
        idx = rng.integers(0, len(items), len(items))
        diff.append(aggregate_segments([nov_rows[i] for i in idx])["f1_inst"]
                    - aggregate_segments([base_rows[i] for i in idx])["f1_inst"])
    report["diff_f1_inst_ci95"] = np.percentile(diff, [2.5, 97.5]).tolist()
    report["p_novelty_better"] = float(np.mean(np.array(diff) > 0))
    lo, hi = report["diff_f1_inst_ci95"]
    print(f"nouveauté - actuel (F1 inst, bootstrap sur les vidéos) : IC 95 % [{lo:+.3f} ; {hi:+.3f}], "
          f"mieux dans {100 * report['p_novelty_better']:.0f} % des tirages")
    out = run / "novelty_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Écrit : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
