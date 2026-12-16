"""CLI: logistic regression baseline (no temporal model), in cross-validation.

Same folds, same features, same decoding and same output files as scripts/train.py:
    outputs/runs/<name>/fold<k>/model.joblib, report.json, val_preds.npz
    outputs/runs/<name>/decode_params.json, cv_report.json   (with several folds)
The cv_report.json figures are thus directly comparable with the BiGRU (and retune.py works too).
The test set is never loaded here. CPU only, a few minutes per fold.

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
    p.add_argument("--folds", default=None, help="'all', a list '0,2', or nothing = split.val_fold from the config")
    p.add_argument("--modalities", default=None, help="e.g. mert,panns,video (default: model.modalities from the config)")
    p.add_argument("--context-s", type=float, default=0.0,
                   help="0 = each window alone; e.g. 16 = + mean of the features over ±8 s")
    p.add_argument("--song-norm", action="store_true",
                   help="MERT and PANNs standardized per video (default: data.song_norm from the config)")
    p.add_argument("--C", type=float, default=0.01, help="inverse of the L2 regularization")
    p.add_argument("--name", default=None, help="run name (default: logreg[_ctx<s>]_<modalities>)")
    p.add_argument("--max-videos", type=int, default=None, help="limits dev (e.g. 12 to test the script)")
    args = p.parse_args()

    cfg = load_config(args.config)
    mods = args.modalities.split(",") if args.modalities else list(cfg["model"].get("modalities", MODALITIES))
    unknown = set(mods) - set(MODALITIES)
    if unknown:
        raise SystemExit(f"Unknown modalities: {unknown} (possible: {MODALITIES})")
    window_s = float(cfg["data"]["window_s"])
    video_input = cfg["data"].get("video_features", "video_v2")
    margin = float(cfg.get("train", {}).get("ignore_margin_s", 1.0))
    song_norm = args.song_norm or bool(cfg["data"].get("song_norm", False))
    tag = "logreg" + (f"_ctx{args.context_s:g}" if args.context_s > 0 else "")
    run_dir = repo_path("outputs/runs") / (args.name or tag + "_" + "_".join(mods) + ("_songnorm" if song_norm else ""))

    recs = load_recordings(repo_path("annotations/solos_timecodes_split.csv"))
    folds = parse_folds(args.folds, cfg, recs)
    dev = [r for r in recs if r.split in ("dev", "train")]   # the test set is never loaded here
    if args.max_videos:
        dev = dev[: args.max_videos]
    feat_dir = features_root(cfg["data"]["features_dir"])

    print(f"Run {run_dir.name} | modalities {mods} | context {args.context_s:g} s | song_norm {song_norm} | C {args.C} | folds {folds}")
    print(f"Loading features of {len(dev)} dev videos from {feat_dir} ...")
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
            print("  empty fold (--max-videos too small?), skipped")
            continue
        proc = fit_video_processor(raw, names_in, [r.video_filename for r in splits["train"]], window_s)
        seqs = {s: [make_sequence(r.video_filename, raw[r.video_filename], mods, proc, r, window_s, margin, song_norm)
                    for r in splits[s]] for s in ("train", "val")}
        print(f"  train {len(seqs['train'])} videos, val {len(seqs['val'])} videos")
        t0 = time.time()
        model = fit_logistic(seqs["train"], len(FAMILIES), args.context_s, window_s, C=args.C)
        print(f"  training {time.time() - t0:.0f} s")

        preds = [(s, *model.predict(s)) for s in seqs["val"]]
        params, _ = tune_params([(ps, pi, gt_segments(s.rec)) for s, ps, pi in preds], window_s,
                                cfg.get("postprocess", {}).get("grid"))
        report = evaluate(preds, params, FAMILIES, window_s, panns_labels, names_in)
        print(f"  decoding parameters {params.to_dict()}")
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
        print(f"\n=== Cross-validation ({len(folds)} folds, {len(oof)} out-of-fold videos) ===")
        params, _ = tune_params([(ps, pi, gt_segments(s.rec)) for s, ps, pi in oof], window_s,
                                cfg.get("postprocess", {}).get("grid"))
        report = evaluate(oof, params, FAMILIES, window_s, panns_labels, names_in)
        report.update(folds=folds, modalities=mods, context_s=args.context_s, C=args.C, song_norm=song_norm)
        (run_dir / "decode_params.json").write_text(to_json(params.to_dict()), encoding="utf-8")
        (run_dir / "cv_report.json").write_text(to_json(report), encoding="utf-8")
        print(f"  shared decoding parameters {params.to_dict()}")
        print(summary(report))
    print(f"\nResults in {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
