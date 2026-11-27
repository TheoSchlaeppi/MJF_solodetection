"""CLI : extraction des features vidéo (pose, cadrage, cinématique) vers le cache.

Étape actuelle : YOLO-Pose + ByteTrack -> $MJF_DATA_ROOT/features/pose/<vidéo>.npz

Exemples (depuis la racine du repo, environnement conda `mjf` activé) :
    python scripts/extract_video_features.py --limit 1          # tester sur 1 vidéo
    python scripts/extract_video_features.py                    # toutes les vidéos du CSV
    python scripts/extract_video_features.py --video "Ray Bryant - Blues No. 3 - 72PAVM25A112i.v0-fmobile_cut-e004song.mp4"

Les vidéos déjà traitées sont sautées (relancer reprend où on s'était arrêté) ; --overwrite pour refaire.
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

from solodetection.features.video.pose_tracking import TRACKERS, save_tracks, track_video  # noqa: E402
from solodetection.utils.paths import data_root  # noqa: E402


def list_videos(csv_path: Path) -> list[str]:
    """Noms de fichiers vidéo uniques, dans l'ordre du CSV."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        names = [row["video_filename"] for row in csv.DictReader(f)]
    return list(dict.fromkeys(names))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.yaml"))
    p.add_argument("--video", help="ne traiter que cette vidéo (nom de fichier)")
    p.add_argument("--limit", type=int, help="ne traiter que les N premières vidéos")
    p.add_argument("--model", default="yolo11n-pose.pt", help="yolo11n-pose.pt (rapide) ou yolo11s-pose.pt")
    p.add_argument("--tracker", default="bytetrack", choices=sorted(TRACKERS),
                   help="bytetrack (rapide) ou botsort (suit mieux si la caméra bouge, plus lent)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu", help="cpu, ou 0 pour le premier GPU NVIDIA")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = data_root()
    videos_dir = root / cfg["data"]["videos_dir"]
    out_dir = root / cfg["data"]["features_dir"] / "pose"
    fps = float(cfg["video"]["fps"])

    names = [args.video] if args.video else list_videos(root / cfg["data"]["annotations_csv"])
    if args.limit:
        names = names[: args.limit]

    print(f"{len(names)} vidéo(s) | {fps:g} img/s | modèle {args.model} | tracker {args.tracker} | "
          f"device {args.device}")
    done = skipped = 0
    failed: list[tuple[str, str]] = []
    for i, name in enumerate(names, 1):
        src = videos_dir / name
        dst = out_dir / (Path(name).stem + ".npz")
        if dst.exists() and not args.overwrite:
            skipped += 1
            continue
        if not src.is_file():
            failed.append((name, "fichier introuvable"))
            continue
        print(f"[{i}/{len(names)}] {name}")
        t0 = time.time()
        try:
            data = track_video(src, model_name=args.model, target_fps=fps, tracker=args.tracker,
                               imgsz=args.imgsz, device=args.device)
        except Exception as e:  # une vidéo cassée ne doit pas arrêter tout le lot
            failed.append((name, f"{type(e).__name__}: {e}"))
            continue
        save_tracks(dst, data)
        n_img = len(data["frames_analyzed"])
        dt = time.time() - t0
        print(f"    {n_img} images, {len(data['frame'])} détections, "
              f"{len(set(data['track_id'].tolist()) - {-1})} pistes, {dt:.0f} s ({n_img / max(dt, 1e-9):.1f} img/s)")
        done += 1

    print(f"\nTerminé : {done} traitée(s), {skipped} déjà faite(s), {len(failed)} en échec.")
    for name, why in failed:
        print(f"  ÉCHEC {name} : {why}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
