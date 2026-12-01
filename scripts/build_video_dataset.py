"""CLI : features vidéo traitées + labels pour un fold, prêtes pour le modèle.

1. lit les 24 features brutes de chaque vidéo (cache de features, sous-dossier --input) ;
2. apprend le traitement (seuils, moyennes, écarts-types) sur les vidéos du TRAIN uniquement ;
3. l'applique à train / val / test et ajoute les labels par fenêtre de 0,5 s ;
4. enregistre data/processed/video_fold<k>.npz (dans le repo, ignoré par git).

Contenu du fichier, pour chaque split s in {train, val, test} :
    X_s       (fenêtres, 38)  features traitées, toutes vidéos du split mises bout à bout
    y_s       (fenêtres,)     1 = solo
    mask_s    (fenêtres,)     False = à ignorer dans la loss (±1 s autour d'une borne de solo)
    offsets_s (vidéos + 1,)   la vidéo i occupe les lignes offsets_s[i] : offsets_s[i+1]
+ métadonnées JSON : noms des colonnes, vidéos de chaque split, paramètres du traitement.

Exemples (depuis la racine du repo) :
    .\\.venv\\python.exe scripts/build_video_dataset.py                 # fold du config (val_fold)
    .\\.venv\\python.exe scripts/build_video_dataset.py --fold 2 --report
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.labels import window_labels  # noqa: E402
from solodetection.data.splits import split_recordings  # noqa: E402
from solodetection.features.store import load_features, save_features  # noqa: E402
from solodetection.features.video.processing import VideoFeatureProcessor  # noqa: E402
from solodetection.utils.paths import feature_file, features_root, repo_path  # noqa: E402


def auc(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata
    r = rankdata(x)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    p.add_argument("--fold", type=int, default=None, help="fold de validation (défaut : split.val_fold du config)")
    p.add_argument("--input", default="video_v2", help="sous-dossier des features brutes (video_v2 = vitesses corrigées)")
    p.add_argument("--margin", type=float, default=1.0, help="marge ignorée autour des bornes de solo (s)")
    p.add_argument("--report", action="store_true", help="afficher l'AUC de chaque colonne sur le train")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    fold = cfg["split"]["val_fold"] if args.fold is None else args.fold
    window_s = float(cfg["data"]["window_s"])
    feat_dir = features_root(cfg["data"]["features_dir"])
    # Copie versionnée du CSV (identique à celle du dossier de données) : pas besoin des vidéos.
    recs = load_recordings(repo_path("annotations/solos_timecodes_split.csv"))
    splits = split_recordings(recs, fold)

    raw: dict[str, list[np.ndarray]] = {}
    names_in = None
    for s, rs in splits.items():
        raw[s] = []
        for r in rs:
            arrays, meta = load_features(feature_file(feat_dir, args.input, r.video_filename))
            raw[s].append(arrays["X"])
            names_in = meta["feature_names"]

    proc = VideoFeatureProcessor(names_in, window_s=window_s).fit(raw["train"])

    out_arrays, videos = {}, {}
    for s, rs in splits.items():
        Xs, ys, ms, offsets = [], [], [], [0]
        for r, X in zip(rs, raw[s]):
            Z = proc.transform(X)
            y, m = window_labels(r, len(Z), window_s, args.margin)
            Xs.append(Z); ys.append(y); ms.append(m); offsets.append(offsets[-1] + len(Z))
        out_arrays[f"X_{s}"] = np.concatenate(Xs) if Xs else np.zeros((0, len(proc.names_out)), np.float32)
        out_arrays[f"y_{s}"] = np.concatenate(ys) if ys else np.zeros(0, np.uint8)
        out_arrays[f"mask_{s}"] = np.concatenate(ms) if ms else np.zeros(0, bool)
        out_arrays[f"offsets_{s}"] = np.asarray(offsets, np.int64)
        videos[s] = [r.video_filename for r in rs]

    out = REPO_ROOT / "data" / "processed" / f"video_fold{fold}.npz"
    meta = {"fold": fold, "input": args.input, "window_s": window_s, "ignore_margin_s": args.margin,
            "feature_names": proc.names_out, "videos": videos, "processor": proc.state()}
    save_features(out, out_arrays, meta)

    print(f"Fold {fold} | entrée features/{args.input} | {len(proc.names_out)} colonnes -> {out}")
    for s in ("train", "val", "test"):
        y, m = out_arrays[f"y_{s}"], out_arrays[f"mask_{s}"]
        print(f"  {s:5s} : {len(videos[s]):2d} vidéos, {len(y):6d} fenêtres, {100 * y.mean():.1f} % solo, "
              f"{100 * (~m).mean():.1f} % ignorées (bornes)")
    if args.report:
        X, y, m = out_arrays["X_train"], out_arrays["y_train"].astype(bool), out_arrays["mask_train"]
        rows = sorted(((n, auc(X[m, j], y[m])) for j, n in enumerate(proc.names_out)),
                      key=lambda r: -abs(r[1] - 0.5))
        print("\nAUC sur le train (0,5 = aucun signal ; < 0,5 = signal inversé) :")
        for n, a in rows:
            print(f"  {n:32s} {a:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
