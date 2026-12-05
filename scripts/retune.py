"""CLI : rechoisir les paramètres de décodage d'un run SANS réentraîner.

Relit les probabilités hors-fold enregistrées par train.py (<run>/fold*/val_preds.npz), refait la
recherche sur grille (grille de inference/postprocess.py, ou postprocess.grid du config) et réécrit
<run>/decode_params.json et <run>/cv_report.json. Les anciens fichiers sont gardés en *.old.json.

    .venv\\Scripts\\python.exe scripts/retune.py --run outputs/runs/bigru_mert_panns_video
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.dataset import MODALITIES, gt_segments, load_raw, make_sequence, video_feature_names  # noqa: E402
from solodetection.data.instruments import FAMILIES  # noqa: E402
from solodetection.evaluation.report import evaluate, summary  # noqa: E402
from solodetection.features.store import load_features  # noqa: E402
from solodetection.inference.postprocess import tune_params  # noqa: E402
from solodetection.utils.config import load_config  # noqa: E402
from solodetection.utils.paths import feature_file, features_root, repo_path  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="dossier du run (outputs/runs/<nom>)")
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    args = p.parse_args()

    run = Path(args.run)
    cfg = load_config(args.config)
    window_s = float(cfg["data"]["window_s"])
    video_input = cfg["data"].get("video_features", "video_v2")
    feat_dir = features_root(cfg["data"]["features_dir"])
    recs = {r.video_filename: r for r in load_recordings(repo_path("annotations/solos_timecodes_split.csv"))}

    items, skipped = [], []
    for f in sorted(run.glob("fold*/val_preds.npz")):
        z = np.load(f)
        for i, name in enumerate(z["names"]):
            name = str(name)
            if name not in recs:   # vidéo retirée du CSV depuis le run (ex. annotations hors vidéo)
                skipped.append(name)
                continue
            raw = load_raw(feat_dir, name, [m for m in MODALITIES if m != "mert"], video_input)  # baseline seule
            seq = make_sequence(name, raw, [], None, recs[name], window_s)
            item = (seq, z[f"p_solo_{i}"], z[f"p_inst_{i}"])
            if f"p_bnd_{i}" in z.files:          # run entraîné avec la tête frontière
                item += (z[f"p_bnd_{i}"],)
            items.append(item)
    if skipped:
        print(f"{len(skipped)} vidéo(s) du run absente(s) du CSV, ignorée(s) : " + " | ".join(skipped))
    if not items:
        raise SystemExit(f"Aucune prédiction dans {run}/fold*/val_preds.npz (lancer scripts/train.py)")
    print(f"{len(items)} vidéos hors-fold | recherche sur grille ...")

    params, _ = tune_params([(it[1], it[2], gt_segments(it[0].rec)) + tuple(it[3:4]) for it in items], window_s,
                            cfg.get("postprocess", {}).get("grid"))
    name0 = items[0][0].name
    report = evaluate(items, params, FAMILIES, window_s,
                      load_features(feature_file(feat_dir, "panns/Cnn14", name0))[1]["labels"],
                      video_feature_names(feat_dir, name0, video_input))

    for fname in ("decode_params.json", "cv_report.json"):
        if (run / fname).exists():
            shutil.copy(run / fname, run / fname.replace(".json", ".old.json"))
    if (run / "cv_report.json").exists():
        old = json.loads((run / "cv_report.json").read_text(encoding="utf-8"))
        report["folds"], report["modalities"] = old.get("folds"), old.get("modalities")
        print("AVANT\n" + summary(old))
    (run / "decode_params.json").write_text(json.dumps(params.to_dict(), indent=2), encoding="utf-8")
    (run / "cv_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"APRÈS (paramètres {params.to_dict()})\n" + summary(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
