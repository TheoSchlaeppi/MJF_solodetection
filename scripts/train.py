"""CLI: training of the BiGRU (solo detection + instrument) in cross-validation.

For each requested fold: trains on the other dev folds, stops on the validation fold, chooses the
decoding parameters on that fold, then saves
    outputs/runs/<name>/fold<k>/model.pt       model + video processing + parameters
    outputs/runs/<name>/fold<k>/report.json    validation metrics (see evaluation/report.py)
    outputs/runs/<name>/fold<k>/val_preds.npz  probabilities on validation
With several folds, the out-of-fold predictions (the whole dev set) also give
    outputs/runs/<name>/decode_params.json     shared decoding parameters (used by predict/evaluate)
    outputs/runs/<name>/cv_report.json         cross-validation metrics: THE figure to compare
The test set is never loaded here (see scripts/evaluate.py).

Examples (from the repo root):
    .venv\\Scripts\\python.exe scripts/train.py                          # fold from the config (val_fold)
    .venv\\Scripts\\python.exe scripts/train.py --folds all              # 5 folds = final model (ensemble)
    .venv\\Scripts\\python.exe scripts/train.py --folds all --modalities mert,panns --name audio_only
    .venv\\Scripts\\python.exe scripts/train.py --folds all --modalities mert,panns,video --temporal tcn --seed 1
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
from solodetection.models.temporal import TCN_DEFAULTS, TEMPORAL  # noqa: E402
from solodetection.training.trainer import predict, save_checkpoint, train  # noqa: E402
from solodetection.utils.config import load_config  # noqa: E402
from solodetection.utils.paths import feature_file, features_root, repo_path  # noqa: E402


def parse_folds(arg: str | None, cfg: dict, recs) -> list[int]:
    if arg is None:
        if cfg["split"]["val_fold"] is None:
            raise SystemExit("split.val_fold is null: give --folds (e.g. --folds all)")
        return [int(cfg["split"]["val_fold"])]
    return dev_folds(recs) if arg == "all" else [int(x) for x in arg.split(",")]


def to_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    p.add_argument("--folds", default=None, help="'all', a list '0,2', or nothing = split.val_fold from the config")
    p.add_argument("--modalities", default=None, help="e.g. mert,panns,video (default: model.modalities from the config)")
    p.add_argument("--name", default=None, help="run name (default: bigru_<modalities>)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu", help="default: cuda, else mps (Mac), else cpu")
    p.add_argument("--song-norm", action="store_true",
                   help="MERT and PANNs standardized per video (default: data.song_norm from the config)")
    p.add_argument("--temporal", default=None, choices=TEMPORAL,
                   help="temporal model: bigru | tcn (default: model.temporal from the config). Prefix of the run name")
    p.add_argument("--max-epochs", type=int, default=None, help="overrides train.max_epochs (e.g. 2 to test)")
    p.add_argument("--seed", type=int, default=None,
                   help="seed: clip sampling, dropout AND initial model weights (default: train.seed from the "
                        "config, initial weights unchanged). Several seeds = measure the variance of a training run")
    p.add_argument("--start-crop-p", type=float, default=None,
                   help="share of training clips that start at the beginning of the video (default: "
                        "train.start_crop_p from the config, 0). With the pos modality: learn that intros are "
                        "not solos")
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
    mods = args.modalities.split(",") if args.modalities else list(mcfg.get("modalities", MODALITIES))
    unknown = set(mods) - set(MODALITIES)
    if unknown:
        raise SystemExit(f"Unknown modalities: {unknown} (possible: {MODALITIES})")
    window_s = float(cfg["data"]["window_s"])
    video_input = cfg["data"].get("video_features", "video_v2")
    margin = float(tcfg.get("ignore_margin_s", 1.0))
    song_norm = args.song_norm or bool(cfg["data"].get("song_norm", False))
    temporal = args.temporal or mcfg.get("temporal", "bigru")
    run_dir = repo_path("outputs/runs") / (args.name or f"{temporal}_" + "_".join(mods) + ("_songnorm" if song_norm else "")
                                           + (f"_start{round(100 * start_p)}" if start_p > 0 else "")
                                           + (f"_seed{args.seed}" if args.seed is not None else ""))

    recs = load_recordings(repo_path("annotations/solos_timecodes_split.csv"))
    folds = parse_folds(args.folds, cfg, recs)
    dev = [r for r in recs if r.split in ("dev", "train")]   # the test set is never loaded here
    feat_dir = features_root(cfg["data"]["features_dir"])
    (run_dir / PARAMS_FILE).unlink(missing_ok=True)   # settings from a previous training: no longer valid

    print(f"Run {run_dir.name} | {temporal} | modalities {mods} | song_norm {song_norm} | clips at start {start_p:.0%} | "
          f"folds {folds} | device {args.device}")
    print(f"Loading features of {len(dev)} dev videos from {feat_dir} ...")
    t0 = time.time()
    # All modalities are loaded, even those the model does not use: the zero-shot
    # baseline (PANNs + CLIP) is thus computed the same way for every run.
    raw = {r.video_filename: load_raw(feat_dir, r.video_filename, MODALITIES, video_input, window_s) for r in dev}
    names_in = video_feature_names(feat_dir, dev[0].video_filename, video_input)
    panns_labels = load_features(feature_file(feat_dir, "panns/Cnn14", dev[0].video_filename))[1]["labels"]
    print(f"  {time.time() - t0:.0f} s")

    oof = []
    for fold in folds:
        print(f"\n=== Fold {fold} ===")
        splits = split_recordings(dev, fold)
        proc = fit_video_processor(raw, names_in, [r.video_filename for r in splits["train"]], window_s)
        seqs = {s: [make_sequence(r.video_filename, raw[r.video_filename], mods, proc, r, window_s, margin, song_norm)
                    for r in splits[s]] for s in ("train", "val")}
        print(f"  train {len(seqs['train'])} videos, val {len(seqs['val'])} videos")

        if args.seed is not None:   # initial weights drawn with the seed (otherwise: as before, unchanged)
            torch.manual_seed(args.seed * 100 + fold)

        model = SoloDetector(mods, len(FAMILIES), proj_dim=mcfg.get("proj_dim", 64), hidden=mcfg.get("hidden", 64),
                             layers=mcfg.get("layers", 2), dropout=mcfg.get("dropout", 0.3),
                             modality_p=mcfg.get("modality_dropout", 0.3), temporal=temporal,
                             **{k: mcfg[k] for k in TCN_DEFAULTS if k in mcfg})
        info = train(model, seqs["train"], seqs["val"], tcfg, args.device, window_s)

        preds = [(s, *predict(model, s, args.device)) for s in seqs["val"]]
        params, _ = tune_params([(ps, pi, gt_segments(s.rec)) for s, ps, pi in preds], window_s,
                                cfg.get("postprocess", {}).get("grid"))
        report = evaluate(preds, params, FAMILIES, window_s, panns_labels, names_in)
        if model.mix is not None:
            report["mert_layer_weights"] = [round(w, 4) for w in model.mix.weights()]
        report["best_epoch"] = info["best_epoch"]
        print(f"  best epoch {info['best_epoch']} | decoding parameters {params.to_dict()}")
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
        print(f"\n=== Cross-validation ({len(folds)} folds, {len(oof)} out-of-fold videos) ===")
        params, _ = tune_params([(ps, pi, gt_segments(s.rec)) for s, ps, pi in oof], window_s,
                                cfg.get("postprocess", {}).get("grid"))
        report = evaluate(oof, params, FAMILIES, window_s, panns_labels, names_in)
        report["folds"] = folds
        report["modalities"] = mods
        report["song_norm"] = song_norm
        report["start_crop_p"] = start_p
        (run_dir / "decode_params.json").write_text(to_json(params.to_dict()), encoding="utf-8")
        (run_dir / "cv_report.json").write_text(to_json(report), encoding="utf-8")
        print(f"  shared decoding parameters {params.to_dict()}")
        print(summary(report))
        print("\n=== Semi-HMM decoding (used by predict.py and evaluate.py) ===", flush=True)
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts/eval_semihmm.py"), "--run", str(run_dir)], check=True)
    print(f"\nResults in {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
