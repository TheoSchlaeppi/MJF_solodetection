"""CLI : ce que le modèle perd quand on lui RETIRE une modalité à l'inférence, SANS réentraîner.

Pour chaque fold d'un run, recharge le modèle et recalcule ses prédictions sur ses vidéos de validation
(celles de <run>/fold<k>/val_preds.npz), avec les modalités de --drop mises à zéro. C'est ce que fait le
Modality Dropout à l'entraînement : le modèle a déjà vu ce cas (une modalité donnée est coupée dans ~30 %
des extraits avec p = 0,3).

Ce que ça mesure : à quel point le modèle ACTUEL s'appuie sur cette modalité. Ce n'est pas une ablation
(un modèle entraîné sans la modalité pourrait mieux compenser). Pour « vidéo seule » (--drop mert,panns),
le modèle n'a presque jamais vu ce cas (~7 % des extraits) : le chiffre est une borne basse.

Écrit outputs/runs/<run>__<suffixe>/fold<k>/val_preds.npz, au même format que train.py : on peut ensuite
lancer scripts/eval_semihmm.py dessus pour les métriques de solos. --drop "" recalcule les prédictions
complètes : elles doivent redonner val_preds.npz du run (vérification) et servent de référence, évaluée
avec les mêmes annotations que les autres conditions.

    .venv\\python.exe scripts/eval_drop_modality.py --run outputs/runs/bigru_mert_panns_video --drop ""
    .venv\\python.exe scripts/eval_drop_modality.py --run outputs/runs/bigru_mert_panns_video --drop video
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.dataset import MODALITIES, load_raw, make_sequence  # noqa: E402
from solodetection.evaluation.metrics import frame_metrics  # noqa: E402
from solodetection.features.video.processing import VideoFeatureProcessor  # noqa: E402
from solodetection.training.trainer import load_checkpoint, predict  # noqa: E402
from solodetection.utils.config import load_config  # noqa: E402
from solodetection.utils.paths import features_root, repo_path  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="dossier du run (outputs/runs/<nom>)")
    p.add_argument("--drop", default="", help="modalités mises à zéro, ex. video ou mert,panns ; vide = aucune")
    p.add_argument("--out", default=None, help="dossier de sortie (défaut : <run>__sans_<modalités> ou __complet)")
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    run = Path(args.run)
    drop = [m for m in args.drop.split(",") if m]
    if set(drop) - set(MODALITIES):
        raise SystemExit(f"Modalités inconnues : {set(drop) - set(MODALITIES)}")
    out_dir = Path(args.out) if args.out else run.parent / (
        f"{run.name}__sans_{'_'.join(drop)}" if drop else f"{run.name}__complet")
    cfg = load_config(args.config)
    feat_dir = features_root(cfg["data"]["features_dir"])
    window_s = float(cfg["data"]["window_s"])
    margin = float(cfg.get("train", {}).get("ignore_margin_s", 1.0))
    recs = {r.video_filename: r for r in load_recordings(repo_path("annotations/solos_timecodes_split.csv"))}

    print(f"{run.name} | modalités coupées : {drop or 'aucune'} -> {out_dir}")
    P, Y, M, max_diff = [], [], [], 0.0
    for fold_dir in sorted(run.glob("fold*")):
        model, ck = load_checkpoint(fold_dir / "model.pt", args.device)
        if set(drop) - set(model.modalities):
            raise SystemExit(f"{fold_dir.name} : le modèle n'utilise pas {set(drop) - set(model.modalities)}")
        proc = VideoFeatureProcessor.from_state(ck["video_processor"]) if ck.get("video_processor") else None
        ref = np.load(fold_dir / "val_preds.npz")
        names = [str(n) for n in ref["names"]]
        saved = {}
        for i, name in enumerate(names):
            raw = load_raw(feat_dir, name, model.modalities, ck.get("video_input", "video_v2"), window_s)
            rec = recs[name]
            seq = make_sequence(name, raw, model.modalities, proc, rec, window_s, margin,
                                bool(ck.get("song_norm", False)))
            for m in drop:   # absente -> SoloDetector la remplace par des zéros (comme le Modality Dropout)
                del seq.feats[m]
            ps, pi = predict(model, seq, args.device)
            if not drop:
                max_diff = max(max_diff, float(np.abs(ps - ref[f"p_solo_{i}"]).max()))
            saved[f"p_solo_{i}"], saved[f"p_inst_{i}"] = ps, pi
            if rec.split == "dev":   # les vidéos exclues depuis l'entraînement ne comptent pas
                P.append(ps), Y.append(seq.y), M.append(seq.mask)
        (out_dir / fold_dir.name).mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / fold_dir.name / "val_preds.npz", names=np.array(names), **saved)
        print(f"  {fold_dir.name} : {len(names)} vidéos")

    fm = frame_metrics(np.concatenate(P), np.concatenate(Y), np.concatenate(M))
    print(f"  Fenêtres (hors-fold, {len(P)} vidéos) : AUC {fm['auc']:.3f} | AP {fm['ap']:.3f} | F1 {fm['f1']:.3f}")
    if not drop:
        print(f"  Écart max avec val_preds.npz du run : {max_diff:.2e}")
    (out_dir / "drop_report.json").write_text(json.dumps(
        {"run": str(run), "drop": drop, "frame": fm, "n_videos": len(P),
         **({"max_diff_vs_run": max_diff} if not drop else {})}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
