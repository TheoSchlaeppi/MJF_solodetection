"""CLI : extraction des features vidéo (pose, cadrage, cinématique, instruments) vers le cache.

Pour chaque vidéo :
  1. YOLO-Pose + tracker (+ cuts, + CLIP si --instruments)
       -> $MJF_DATA_ROOT/features/pose/<vidéo>.npz     (squelettes bruts, long à calculer)
  2. vecteur de 24 features toutes les 0,5 s
       -> $MJF_DATA_ROOT/features/video/<vidéo>.npz    (X : fenêtres x 24, rapide)

Exemples (depuis la racine du repo) :
    .\\.venv\\python.exe scripts/extract_video_features.py --limit 1                 # tester sur 1 vidéo
    .\\.venv\\python.exe scripts/extract_video_features.py --instruments             # toutes, avec CLIP
    .\\.venv\\python.exe scripts/extract_video_features.py --features-only           # recalculer les 24
                                                                                    # features sans relancer YOLO

Reprise automatique : une vidéo déjà traitée est sautée. --overwrite pour tout refaire.
Sans --instruments, les 7 colonnes d'instruments valent 0.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Ne jamais laisser Ultralytics installer des paquets tout seul.
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
# Réglages Ultralytics dans le repo (outputs/, non versionné) plutôt que dans AppData.
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / "outputs" / "ultralytics"))

import yaml  # noqa: E402

from solodetection.features.video.pose_tracking import (  # noqa: E402
    TRACKERS, load_tracks, save_tracks, track_video,
)
from solodetection.features.store import save_features  # noqa: E402
from solodetection.features.video.video_features import compute_video_features, video_metadata  # noqa: E402
from solodetection.utils.paths import data_root, feature_file, features_root, repo_path  # noqa: E402


def list_videos(csv_path: Path) -> dict[str, str]:
    """{nom de fichier vidéo: recording_key}, vidéos uniques dans l'ordre du CSV."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return {row["video_filename"]: row["recording_key"] for row in csv.DictReader(f)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    p.add_argument("--video", help="ne traiter que cette vidéo (nom de fichier)")
    p.add_argument("--limit", type=int, help="ne traiter que les N premières vidéos")
    p.add_argument("--model", default="yolo11n-pose.pt", help="yolo11n-pose.pt (rapide) ou yolo11s-pose.pt")
    p.add_argument("--tracker", default="bytetrack", choices=sorted(TRACKERS),
                   help="bytetrack (rapide) ou botsort (suit mieux si la caméra bouge, plus lent)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu", help="cpu, ou 0 pour le premier GPU NVIDIA")
    p.add_argument("--instruments", action="store_true",
                   help="classer la personne principale avec CLIP (~2 img/s) pour les 7 features d'instruments")
    p.add_argument("--cut-threshold", type=float, default=None, help="seuil de détection des cuts (défaut 0.5)")
    p.add_argument("--features-only", action="store_true",
                   help="ne pas lancer YOLO : recalculer les 24 features depuis les squelettes déjà extraits")
    p.add_argument("--output-name", default="video",
                   help="sous-dossier des 24 features (ex. video_v2 pour ne pas écraser la version actuelle)")
    p.add_argument("--overwrite", action="store_true", help="refaire même si les fichiers existent")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    # Cache de features : features/ du repo s'il existe, sinon $MJF_DATA_ROOT/features.
    features_dir = features_root(cfg["data"]["features_dir"])
    fps = float(cfg["video"]["fps"])
    window_s = float(cfg["data"]["window_s"])

    if args.features_only:
        # Pas besoin des vidéos : liste des vidéos depuis la copie versionnée du CSV.
        videos_dir = None
        keys = list_videos(repo_path("annotations/solos_timecodes_split.csv"))
    else:
        root = data_root()
        videos_dir = root / cfg["data"]["videos_dir"]
        keys = list_videos(root / cfg["data"]["annotations_csv"])
    print(f"Cache de features : {features_dir}")
    names = [args.video] if args.video else list(keys)
    if args.limit:
        names = names[: args.limit]

    classifier = None
    if args.instruments and not args.features_only:
        from solodetection.features.video.instruments import MusicianClassifier
        classifier = MusicianClassifier(device="cpu" if args.device == "cpu" else f"cuda:{args.device}")

    print(f"{len(names)} vidéo(s) | {fps:g} img/s | {args.model} | tracker {args.tracker} | "
          f"instruments {'depuis les squelettes' if args.features_only else ('CLIP' if classifier else 'non')} | "
          f"device {args.device}")
    n_pose = n_feat = skipped = 0
    failed: list[tuple[str, str]] = []
    for i, name in enumerate(names, 1):
        # Même convention que l'audio : features/<extracteur>/<nom de la vidéo>.npz
        pose_path = feature_file(features_dir, "pose", name)
        feat_path = feature_file(features_dir, args.output_name, name)
        if feat_path.exists() and not args.overwrite and not args.features_only:
            skipped += 1
            continue
        print(f"[{i}/{len(names)}] {name}")
        try:
            # 1. Squelettes : on réutilise le fichier s'il existe déjà.
            if pose_path.exists() and (args.features_only or not args.overwrite):
                tracks = load_tracks(pose_path)
            elif args.features_only:
                failed.append((name, "pas de squelettes extraits (lancer sans --features-only)"))
                continue
            else:
                src = videos_dir / name
                if not src.is_file():
                    failed.append((name, "fichier introuvable"))
                    continue
                t0 = time.time()
                tracks = track_video(src, model_name=args.model, target_fps=fps, tracker=args.tracker,
                                     imgsz=args.imgsz, device=args.device, cut_threshold=args.cut_threshold,
                                     musician_classifier=classifier)
                save_tracks(pose_path, tracks)
                n_img, dt = len(tracks["frames_analyzed"]), time.time() - t0
                print(f"    pose : {n_img} images, {len(tracks['frame'])} détections, "
                      f"{int(tracks['cut'].sum())} cuts, {dt:.0f} s ({n_img / max(dt, 1e-9):.1f} img/s)")
                n_pose += 1

            # 2. Vecteur de features toutes les 0,5 s.
            X, cols = compute_video_features(tracks, window_s=window_s)
            meta = {**video_metadata(tracks, cols, window_s), "source": name, "recording_key": keys.get(name, "")}
            save_features(feat_path, {"X": X}, meta)
            print(f"    features : {X.shape[0]} fenêtres x {X.shape[1]} features")
            n_feat += 1
        except Exception as e:  # une vidéo cassée ne doit pas arrêter tout le lot
            failed.append((name, f"{type(e).__name__}: {e}"))

    print(f"\nTerminé : {n_pose} pose extraite(s), {n_feat} vecteur(s) de features, "
          f"{skipped} déjà fait(s), {len(failed)} en échec.")
    for name, why in failed:
        print(f"  ÉCHEC {name} : {why}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
