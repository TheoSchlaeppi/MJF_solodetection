"""CLI : juge de solos XGBoost (inference/segment_scorer.py) contre le semi-HMM, SANS réentraîner le BiGRU.

Relit les probabilités hors fold d'un run (<run>/fold*/val_preds.npz) et, pour chaque vidéo de dev :
candidats (règles à réglages larges + semi-HMM), features par candidat (sortie du BiGRU + MERT / PANNs / vidéo),
cible (IoU avec le solo annoté le plus proche, prédite par régression). Puis, fold par fold :
  - XGBoost appris sur les candidats des 4 autres folds ;
  - seuil de sélection choisi sur ces 4 folds (notes hors fold internes : chaque fold interne noté par un modèle
    appris sur les 3 autres), jamais sur le fold évalué ;
  - sur le fold évalué : notes, sélection sans chevauchement, F1 avec instrument.
Comparé au semi-HMM aux réglages fold par fold de <run>/semihmm_report.json (eval_semihmm.py), sur les mêmes vidéos.
Deux jeux de features : « bigru » (sortie du BiGRU seulement) et « bigru+features » (+ features d'avant le BiGRU).
Écrit <run>/xgboost_report.json.

    .venv\\Scripts\\python.exe scripts/eval_xgboost.py --run outputs/runs/bigru_mert_panns_video
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")]

import numpy as np  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

from eval_semihmm import count_fused, load_items  # noqa: E402
from solodetection.data.dataset import load_raw, video_feature_names  # noqa: E402
from solodetection.evaluation.metrics import aggregate_segments, iou, match_segments  # noqa: E402
from solodetection.inference.segment_scorer import (audio_novelty, best_iou, candidates, novelty_points,  # noqa: E402
                                                    segment_features, select, to_segments, video_context)
from solodetection.inference.semi_hmm import SemiHMMParams, decode_semi_hmm  # noqa: E402
from solodetection.utils.config import load_config  # noqa: E402
from solodetection.utils.paths import features_root  # noqa: E402

WINDOW_S = 0.5
THRESHOLDS = np.round(np.arange(0.2, 0.86, 0.025), 3)   # sur l'IoU prédite
XGB = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
           min_child_weight=3, reg_lambda=1.0, n_jobs=4, random_state=0, verbosity=0)
SHORT_S = 30.0


def prepare(item: dict, nested: dict, feat_dir: Path, video_input: str) -> dict:
    """Une vidéo : décodage semi-HMM de référence, candidats, features et étiquettes."""
    P = SemiHMMParams(**nested[str(item["fold"])])
    hmm = decode_semi_hmm(item["p_solo"], item["p_inst"], item["prior"], P, WINDOW_S)
    hmm_cheap = decode_semi_hmm(item["p_solo"], item["p_inst"], item["prior"],
                                dataclasses.replace(P, solo_cost=0.0), WINDOW_S)
    raw = load_raw(feat_dir, item["name"], ["mert", "panns", "video"], video_input, WINDOW_S)
    T = len(item["p_solo"])
    nov = audio_novelty(raw, T)
    cands = candidates(item["p_solo"], item["p_inst"], WINDOW_S, extra=[hmm, hmm_cheap], pairs=True,
                       points=novelty_points(nov))
    raw = {k: v[:T] for k, v in raw.items()}
    if any(len(v) < T for v in raw.values()):   # features plus courtes que les prédictions : on complète
        raw = {k: np.concatenate([v, np.repeat(v[-1:], T - len(v), 0)]) for k, v in raw.items()}
    ctx = video_context(raw, video_feature_names(feat_dir, item["name"], video_input))
    ctx["novelty"] = nov
    rows = [segment_features(c, item["p_solo"], item["p_inst"], WINDOW_S, ctx) for c in cands]
    return {"cands": cands, "rows": rows, "y": [best_iou(c, item["gt"], WINDOW_S) for c in cands], "hmm": hmm}


def short_recall(stats_short: list[dict]) -> float:
    s = aggregate_segments(stats_short)
    return s["recall"]


def run_cv(data: list[dict], items: list[dict], cols: list[str]) -> tuple[list[list], dict]:
    """Évaluation fold par fold -> (segments gardés par vidéo, infos)."""
    folds = np.array([it["fold"] for it in items])
    X = [np.array([[r[c] for c in cols] for r in d["rows"]], dtype=np.float32).reshape(-1, len(cols)) for d in data]
    Y = [np.array(d["y"]) for d in data]

    def fit(vids):
        model = XGBRegressor(objective="reg:logistic", **XGB)   # cible : IoU dans [0, 1]
        model.fit(np.concatenate([X[v] for v in vids]), np.concatenate([Y[v] for v in vids]))
        return model

    def f1_at(vids, scores, th):
        stats = [match_segments(to_segments(data[v]["cands"], select(data[v]["cands"], scores[v], th, WINDOW_S),
                                            scores[v], items[v]["p_inst"], WINDOW_S), items[v]["gt"]) for v in vids]
        s = aggregate_segments(stats)
        return s["f1_inst"], s["f1"]

    preds, chosen, gains = [None] * len(items), {}, np.zeros(len(cols))
    for k in np.unique(folds):
        train = [v for v in range(len(items)) if folds[v] != k]
        inner = {}
        for j in np.unique(folds[train]):
            m = fit([v for v in train if folds[v] != j])
            inner.update({v: m.predict(X[v]) if len(X[v]) else np.zeros(0) for v in train if folds[v] == j})
        th = max(THRESHOLDS, key=lambda t: f1_at(train, inner, t))
        model = fit(train)
        gains += model.feature_importances_
        chosen[int(k)] = float(th)
        for v in range(len(items)):
            if folds[v] == k:
                sc = model.predict(X[v]) if len(X[v]) else np.zeros(0)
                preds[v] = to_segments(data[v]["cands"], select(data[v]["cands"], sc, th, WINDOW_S), sc,
                                       items[v]["p_inst"], WINDOW_S)
    imp = sorted(zip(cols, gains / len(np.unique(folds))), key=lambda t: -t[1])
    return preds, {"thresholds": chosen, "importance": [(c, round(float(g), 4)) for c, g in imp[:20]]}


def summarize(items: list[dict], preds: list[list]) -> dict:
    stats = [match_segments(p, it["gt"]) for p, it in zip(preds, items)]
    short = [match_segments(p, [g for g in it["gt"] if g[1] - g[0] < SHORT_S]) for p, it in zip(preds, items)]
    out = aggregate_segments(stats)
    out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}
    out["recall_short"] = round(short_recall(short), 4)
    out["n_short"] = sum(s["n_gt"] for s in short)
    out["fused_chained_3s"] = count_fused(items, preds, 3.0)
    return out


def bootstrap(items, preds_a, preds_b, n=4000, seed=0) -> list[float]:
    """IC 95 % de F1 inst(a) - F1 inst(b), vidéos tirées avec remise."""
    sa = [match_segments(p, it["gt"]) for p, it in zip(preds_a, items)]
    sb = [match_segments(p, it["gt"]) for p, it in zip(preds_b, items)]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        idx = rng.integers(0, len(items), len(items))
        d.append(aggregate_segments([sa[i] for i in idx])["f1_inst"] - aggregate_segments([sb[i] for i in idx])["f1_inst"])
    return [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="dossier du run (outputs/runs/<nom>)")
    p.add_argument("--workers", type=int, default=4, help="processus parallèles (MERT est lourd en mémoire)")
    args = p.parse_args()

    run = Path(args.run)
    cfg = load_config(REPO_ROOT / "configs/default.yaml")
    feat_dir = features_root(cfg["data"]["features_dir"])
    video_input = cfg["data"].get("video_features", "video_v2")
    nested = json.loads((run / "semihmm_report.json").read_text(encoding="utf-8"))["semi_hmm"]["nested_params"]
    items = load_items(run)
    print(f"{len(items)} vidéos : candidats et features ...", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        data = list(ex.map(partial(prepare, nested=nested, feat_dir=feat_dir, video_input=video_input), items))

    n_c = sum(len(d["cands"]) for d in data)
    n_gt = sum(len(it["gt"]) for it in items)
    reach = sum(any(iou((c.start * WINDOW_S, c.end * WINDOW_S), g[:2]) >= 0.5 for c in d["cands"])
                for d, it in zip(data, items) for g in it["gt"])
    print(f"  {n_c} candidats ({n_c / len(items):.0f} par vidéo), {sum(sum(np.array(d['y']) >= 0.5) for d in data)} à IoU >= 0,5 ; "
          f"solos atteignables {reach}/{n_gt} ({reach / n_gt:.0%})")

    hmm = [d["hmm"] for d in data]
    report = {"run": run.name, "n_candidates": n_c, "reachable": [reach, n_gt], "semi_hmm": summarize(items, hmm)}
    all_cols = list(data[0]["rows"][0])
    bigru_cols = [c for c in all_cols if not c.startswith(("mert_", "panns_", "video_", "nov_"))]
    print(f"\nsemi-HMM (réf.)     {fmt(report['semi_hmm'])}")
    for name, cols in (("bigru", bigru_cols), ("bigru+features", all_cols)):
        preds, info = run_cv(data, items, cols)
        r = report[name] = summarize(items, preds) | info
        r["n_features"] = len(cols)
        r["ci95_vs_semi_hmm"] = bootstrap(items, preds, hmm)
        print(f"{name:19s} {fmt(r)} | écart F1 inst IC 95 % {r['ci95_vs_semi_hmm']} | seuils {info['thresholds']}")
    print("\nFeatures les plus utiles (bigru+features) :")
    for c, g in report["bigru+features"]["importance"][:12]:
        print(f"  {c:28s} {g:.3f}")
    (run / "xgboost_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                             encoding="utf-8")
    print(f"\n-> {run / 'xgboost_report.json'}")
    return 0


def fmt(r: dict) -> str:
    return (f"F1 inst {r['f1_inst']:.3f} | F1 {r['f1']:.3f} | P {r['precision']:.3f} | R {r['recall']:.3f} | "
            f"courts {r['recall_short']:.2f} | fusionnés {r['fused_chained_3s'][0]}/{r['fused_chained_3s'][1]}")


if __name__ == "__main__":
    sys.exit(main())
