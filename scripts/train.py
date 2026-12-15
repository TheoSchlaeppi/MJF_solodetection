"""CLI : entraînement du BiGRU (détection de solos + instrument) en validation croisée.

Pour chaque fold demandé : entraîne sur les autres folds du dev, s'arrête sur le fold de validation,
choisit les paramètres de décodage sur ce fold, puis enregistre
    outputs/runs/<nom>/fold<k>/model.pt       modèle + traitement vidéo + paramètres
    outputs/runs/<nom>/fold<k>/report.json    métriques de validation (voir evaluation/report.py)
    outputs/runs/<nom>/fold<k>/val_preds.npz  probabilités sur la validation
Avec plusieurs folds, les prédictions hors-fold (tout le dev) donnent en plus
    outputs/runs/<nom>/decode_params.json     paramètres de décodage communs (utilisés par predict/evaluate)
    outputs/runs/<nom>/cv_report.json         métriques de validation croisée : LE chiffre à comparer
Le test n'est jamais chargé ici (voir scripts/evaluate.py).

Exemples (depuis la racine du repo) :
    .venv\\Scripts\\python.exe scripts/train.py                          # fold du config (val_fold)
    .venv\\Scripts\\python.exe scripts/train.py --folds all              # 5 folds = modèle final (ensemble)
    .venv\\Scripts\\python.exe scripts/train.py --folds all --modalities mert,panns --name audio_seul
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.dataset import (  # noqa: E402
    MODALITIES, fit_video_processor, gt_segments, load_raw, make_sequence, video_feature_names,
)
from solodetection.data.instruments import FAMILIES  # noqa: E402
from solodetection.data.splits import dev_folds, split_recordings  # noqa: E402
from solodetection.evaluation.report import evaluate, summary  # noqa: E402
from solodetection.features.store import load_features  # noqa: E402
from solodetection.inference.postprocess import tune_params  # noqa: E402
from solodetection.inference.semi_hmm import PARAMS_FILE  # noqa: E402
from solodetection.models import SoloDetector  # noqa: E402
from solodetection.training.trainer import predict, save_checkpoint, train  # noqa: E402
from solodetection.utils.config import load_config  # noqa: E402
from solodetection.utils.paths import feature_file, features_root, repo_path  # noqa: E402


def parse_folds(arg: str | None, cfg: dict, recs) -> list[int]:
    if arg is None:
        if cfg["split"]["val_fold"] is None:
            raise SystemExit("split.val_fold est null : préciser --folds (ex. --folds all)")
        return [int(cfg["split"]["val_fold"])]
    return dev_folds(recs) if arg == "all" else [int(x) for x in arg.split(",")]


def to_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    p.add_argument("--folds", default=None, help="'all', une liste '0,2', ou rien = split.val_fold du config")
    p.add_argument("--modalities", default=None, help="ex. mert,panns,video (défaut : model.modalities du config)")
    p.add_argument("--name", default=None, help="nom du run (défaut : bigru_<modalités>)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu", help="défaut : cuda, sinon mps (Mac), sinon cpu")
    p.add_argument("--song-norm", action="store_true",
                   help="MERT et PANNs centrés-réduits par vidéo (défaut : data.song_norm du config)")
    p.add_argument("--max-epochs", type=int, default=None, help="remplace train.max_epochs (ex. 2 pour tester)")
    p.add_argument("--seed", type=int, default=None,
                   help="graine : tirage des extraits, dropout ET poids initiaux du modèle (défaut : train.seed du "
                        "config, poids initiaux inchangés). Plusieurs graines = mesurer la variance d'un entraînement")
    p.add_argument("--gap-weight", type=float, default=None,
                   help="piste frontières : poids des fenêtres hors solo à moins de --gap-near-s d'un solo (trous entre "
                        "deux solos, débordements), et centre des trous courts gardé (défaut : train.gap_weight, 1 = "
                        "comme avant). Entraînement seulement : la validation ne change pas")
    p.add_argument("--gap-near-s", type=float, default=None, help="voir --gap-weight (défaut train.gap_near_s, 10)")
    p.add_argument("--start-crop-p", type=float, default=None,
                   help="part des extraits d'entraînement qui commencent au début de la vidéo (défaut : "
                        "train.start_crop_p du config, 0). Avec la modalité pos : apprendre que les intros ne sont "
                        "pas des solos")
    args = p.parse_args()

    cfg = load_config(args.config)
    mcfg, tcfg = cfg["model"], dict(cfg.get("train", {}))
    if args.max_epochs:
        tcfg["max_epochs"] = args.max_epochs
    if args.seed is not None:
        tcfg["seed"] = args.seed
    if args.start_crop_p is not None:
        tcfg["start_crop_p"] = args.start_crop_p
    start_p = float(tcfg.get("start_crop_p", 0.0))
    gap_w = float(args.gap_weight if args.gap_weight is not None else tcfg.get("gap_weight", 1.0))
    gap_near = float(args.gap_near_s if args.gap_near_s is not None else tcfg.get("gap_near_s", 10.0))
    mods = args.modalities.split(",") if args.modalities else list(mcfg.get("modalities", MODALITIES))
    unknown = set(mods) - set(MODALITIES)
    if unknown:
        raise SystemExit(f"Modalités inconnues : {unknown} (possibles : {MODALITIES})")
    window_s = float(cfg["data"]["window_s"])
    video_input = cfg["data"].get("video_features", "video_v2")
    margin = float(tcfg.get("ignore_margin_s", 1.0))
    song_norm = args.song_norm or bool(cfg["data"].get("song_norm", False))
    run_dir = repo_path("outputs/runs") / (args.name or "bigru_" + "_".join(mods) + ("_songnorm" if song_norm else "")
                                           + (f"_start{round(100 * start_p)}" if start_p > 0 else "")
                                           + (f"_gapw{gap_w:g}" if gap_w != 1.0 else "")
                                           + (f"_seed{args.seed}" if args.seed is not None else ""))

    recs = load_recordings(repo_path("annotations/solos_timecodes_split.csv"))
    folds = parse_folds(args.folds, cfg, recs)
    dev = [r for r in recs if r.split in ("dev", "train")]   # le test n'est jamais chargé ici
    feat_dir = features_root(cfg["data"]["features_dir"])
    (run_dir / PARAMS_FILE).unlink(missing_ok=True)   # réglages d'un entraînement précédent : plus valables

    print(f"Run {run_dir.name} | modalités {mods} | song_norm {song_norm} | extraits au début {start_p:.0%} | "
          f"poids frontières {gap_w:g} (à {gap_near:g} s) | "
          f"folds {folds} | device {args.device}")
    print(f"Chargement des features de {len(dev)} vidéos de dev depuis {feat_dir} ...")
    t0 = time.time()
    # Toutes les modalités sont chargées, même celles que le modèle n'utilise pas : la baseline
    # zero-shot (PANNs + CLIP) est ainsi calculée de la même façon pour chaque run.
    raw = {r.video_filename: load_raw(feat_dir, r.video_filename, MODALITIES, video_input, window_s) for r in dev}
    names_in = video_feature_names(feat_dir, dev[0].video_filename, video_input)
    panns_labels = load_features(feature_file(feat_dir, "panns/Cnn14", dev[0].video_filename))[1]["labels"]
    print(f"  {time.time() - t0:.0f} s")

    oof = []
    for fold in folds:
        print(f"\n=== Fold {fold} ===")
        splits = split_recordings(dev, fold)
        proc = fit_video_processor(raw, names_in, [r.video_filename for r in splits["train"]], window_s)
        # piste frontières : poids et trous courts pour le TRAIN seulement (validation identique à la base)
        seqs = {s: [make_sequence(r.video_filename, raw[r.video_filename], mods, proc, r, window_s, margin, song_norm,
                                  gap_weight=gap_w if s == "train" else 1.0, gap_near_s=gap_near)
                    for r in splits[s]] for s in ("train", "val")}
        print(f"  train {len(seqs['train'])} vidéos, val {len(seqs['val'])} vidéos")

        if args.seed is not None:   # poids initiaux tirés avec la graine (sinon : comme avant, inchangés)
            torch.manual_seed(args.seed * 100 + fold)

        model = SoloDetector(mods, len(FAMILIES), proj_dim=mcfg.get("proj_dim", 64), hidden=mcfg.get("hidden", 64),
                             layers=mcfg.get("layers", 2), dropout=mcfg.get("dropout", 0.3),
                             modality_p=mcfg.get("modality_dropout", 0.3))
        info = train(model, seqs["train"], seqs["val"], tcfg, args.device, window_s)

        preds = [(s, *predict(model, s, args.device)) for s in seqs["val"]]
        params, _ = tune_params([(ps, pi, gt_segments(s.rec)) for s, ps, pi in preds], window_s,
                                cfg.get("postprocess", {}).get("grid"))
        report = evaluate(preds, params, FAMILIES, window_s, panns_labels, names_in)
        if model.mix is not None:
            report["mert_layer_weights"] = [round(w, 4) for w in model.mix.weights()]
        report["best_epoch"] = info["best_epoch"]
        print(f"  meilleure époque {info['best_epoch']} | paramètres de décodage {params.to_dict()}")
        print(summary(report))

        out = run_dir / f"fold{fold}"
        save_checkpoint(out / "model.pt", model, families=list(FAMILIES), window_s=window_s, fold=fold,
                        video_input=video_input, song_norm=song_norm, video_processor=proc.state() if "video" in mods else None,
                        decode_params=params.to_dict(), train_info={k: v for k, v in info.items() if k != "history"})
        (out / "report.json").write_text(to_json(report), encoding="utf-8")
        (out / "history.json").write_text(to_json(info["history"]), encoding="utf-8")
        np.savez(out / "val_preds.npz", names=np.array([s.name for s in seqs["val"]]),
                 **{f"p_solo_{i}": ps for i, (_, ps, _) in enumerate(preds)},
                 **{f"p_inst_{i}": pi for i, (_, _, pi) in enumerate(preds)})
        oof += preds

    if len(folds) > 1:
        print(f"\n=== Validation croisée ({len(folds)} folds, {len(oof)} vidéos hors-fold) ===")
        params, _ = tune_params([(ps, pi, gt_segments(s.rec)) for s, ps, pi in oof], window_s,
                                cfg.get("postprocess", {}).get("grid"))
        report = evaluate(oof, params, FAMILIES, window_s, panns_labels, names_in)
        report["folds"] = folds
        report["modalities"] = mods
        report["song_norm"] = song_norm
        report["start_crop_p"] = start_p
        report["gap_weight"], report["gap_near_s"] = gap_w, gap_near
        (run_dir / "decode_params.json").write_text(to_json(params.to_dict()), encoding="utf-8")
        (run_dir / "cv_report.json").write_text(to_json(report), encoding="utf-8")
        print(f"  paramètres de décodage communs {params.to_dict()}")
        print(summary(report))
        print("\n=== Décodage semi-HMM (utilisé par predict.py et evaluate.py) ===", flush=True)
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts/eval_semihmm.py"), "--run", str(run_dir)], check=True)
    print(f"\nRésultats dans {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
