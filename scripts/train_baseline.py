"""CLI : baseline régression logistique (sans modèle temporel), en validation croisée.

Mêmes folds, mêmes features, même décodage et mêmes fichiers de sortie que scripts/train.py :
    outputs/runs/<nom>/fold<k>/model.joblib, report.json, val_preds.npz
    outputs/runs/<nom>/decode_params.json, cv_report.json   (avec plusieurs folds)
Les chiffres de cv_report.json se comparent donc directement au BiGRU (et retune.py marche aussi).
Le test n'est jamais chargé ici. CPU seulement, quelques minutes par fold.

    .venv\\Scripts\\python.exe scripts/train_baseline.py --folds all --modalities mert,panns,video
    .venv\\Scripts\\python.exe scripts/train_baseline.py --folds all --modalities mert,panns,video --context-s 16
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from solodetection.baselines.logistic import fit_logistic  # noqa: E402
from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.dataset import (  # noqa: E402
    MODALITIES, fit_video_processor, gt_segments, load_raw, make_sequence, video_feature_names,
)
from solodetection.data.instruments import FAMILIES  # noqa: E402
from solodetection.data.splits import split_recordings  # noqa: E402
from solodetection.evaluation.report import evaluate, summary  # noqa: E402
from solodetection.features.store import load_features  # noqa: E402
from solodetection.inference.postprocess import tune_params  # noqa: E402
from solodetection.utils.config import load_config  # noqa: E402
from solodetection.utils.paths import feature_file, features_root, repo_path  # noqa: E402
from train import parse_folds, to_json  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    p.add_argument("--folds", default=None, help="'all', une liste '0,2', ou rien = split.val_fold du config")
    p.add_argument("--modalities", default=None, help="ex. mert,panns,video (défaut : model.modalities du config)")
    p.add_argument("--context-s", type=float, default=0.0,
                   help="0 = chaque fenêtre seule ; ex. 16 = + moyenne des features sur ±8 s")
    p.add_argument("--song-norm", action="store_true",
                   help="MERT et PANNs centrés-réduits par vidéo (défaut : data.song_norm du config)")
    p.add_argument("--C", type=float, default=0.01, help="inverse de la régularisation L2")
    p.add_argument("--name", default=None, help="nom du run (défaut : logreg[_ctx<s>]_<modalités>)")
    p.add_argument("--max-videos", type=int, default=None, help="limite le dev (ex. 12 pour tester le script)")
    args = p.parse_args()

    cfg = load_config(args.config)
    mods = args.modalities.split(",") if args.modalities else list(cfg["model"].get("modalities", MODALITIES))
    unknown = set(mods) - set(MODALITIES)
    if unknown:
        raise SystemExit(f"Modalités inconnues : {unknown} (possibles : {MODALITIES})")
    window_s = float(cfg["data"]["window_s"])
    video_input = cfg["data"].get("video_features", "video_v2")
    margin = float(cfg.get("train", {}).get("ignore_margin_s", 1.0))
    song_norm = args.song_norm or bool(cfg["data"].get("song_norm", False))
    tag = "logreg" + (f"_ctx{args.context_s:g}" if args.context_s > 0 else "")
    run_dir = repo_path("outputs/runs") / (args.name or tag + "_" + "_".join(mods) + ("_songnorm" if song_norm else ""))

    recs = load_recordings(repo_path("annotations/solos_timecodes_split.csv"))
    folds = parse_folds(args.folds, cfg, recs)
    dev = [r for r in recs if r.split in ("dev", "train")]   # le test n'est jamais chargé ici
    if args.max_videos:
        dev = dev[: args.max_videos]
    feat_dir = features_root(cfg["data"]["features_dir"])

    print(f"Run {run_dir.name} | modalités {mods} | contexte {args.context_s:g} s | song_norm {song_norm} | C {args.C} | folds {folds}")
    print(f"Chargement des features de {len(dev)} vidéos de dev depuis {feat_dir} ...")
    t0 = time.time()
    raw = {r.video_filename: load_raw(feat_dir, r.video_filename, MODALITIES, video_input, window_s) for r in dev}
    names_in = video_feature_names(feat_dir, dev[0].video_filename, video_input)
    panns_labels = load_features(feature_file(feat_dir, "panns/Cnn14", dev[0].video_filename))[1]["labels"]
    print(f"  {time.time() - t0:.0f} s")

    oof = []
    for fold in folds:
        print(f"\n=== Fold {fold} ===")
        splits = split_recordings(dev, fold)
        if not splits["train"] or not splits["val"]:
            print("  fold vide (--max-videos trop petit ?), ignoré")
            continue
        proc = fit_video_processor(raw, names_in, [r.video_filename for r in splits["train"]], window_s)
        seqs = {s: [make_sequence(r.video_filename, raw[r.video_filename], mods, proc, r, window_s, margin, song_norm)
                    for r in splits[s]] for s in ("train", "val")}
        print(f"  train {len(seqs['train'])} vidéos, val {len(seqs['val'])} vidéos")
        t0 = time.time()
        model = fit_logistic(seqs["train"], len(FAMILIES), args.context_s, window_s, C=args.C)
        print(f"  entraînement {time.time() - t0:.0f} s")

        preds = [(s, *model.predict(s)) for s in seqs["val"]]
        params, _ = tune_params([(ps, pi, gt_segments(s.rec)) for s, ps, pi in preds], window_s,
                                cfg.get("postprocess", {}).get("grid"))
        report = evaluate(preds, params, FAMILIES, window_s, panns_labels, names_in)
        print(f"  paramètres de décodage {params.to_dict()}")
        print(summary(report))

        out = run_dir / f"fold{fold}"
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "modalities": mods, "families": list(FAMILIES), "fold": fold,
                     "video_input": video_input, "song_norm": song_norm, "video_processor": proc.state() if "video" in mods else None,
                     "decode_params": params.to_dict()}, out / "model.joblib")
        (out / "report.json").write_text(to_json(report), encoding="utf-8")
        np.savez(out / "val_preds.npz", names=np.array([s.name for s in seqs["val"]]),
                 **{f"p_solo_{i}": ps for i, (_, ps, _) in enumerate(preds)},
                 **{f"p_inst_{i}": pi for i, (_, _, pi) in enumerate(preds)})
        oof += preds

    if len(folds) > 1 and oof:
        print(f"\n=== Validation croisée ({len(folds)} folds, {len(oof)} vidéos hors-fold) ===")
        params, _ = tune_params([(ps, pi, gt_segments(s.rec)) for s, ps, pi in oof], window_s,
                                cfg.get("postprocess", {}).get("grid"))
        report = evaluate(oof, params, FAMILIES, window_s, panns_labels, names_in)
        report.update(folds=folds, modalities=mods, context_s=args.context_s, C=args.C, song_norm=song_norm)
        (run_dir / "decode_params.json").write_text(to_json(params.to_dict()), encoding="utf-8")
        (run_dir / "cv_report.json").write_text(to_json(report), encoding="utf-8")
        print(f"  paramètres de décodage communs {params.to_dict()}")
        print(summary(report))
    print(f"\nRésultats dans {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
