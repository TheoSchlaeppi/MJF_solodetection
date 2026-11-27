"""Visualiseur : ouvre une fenêtre et joue la vidéo avec les squelettes YOLO-Pose et les IDs ByteTrack.

Sert à vérifier à l'œil que les squelettes collent bien aux musiciens. Rien n'est sauvegardé
dans le repo.

Exemples (depuis la racine du repo) :
    .\\.venv\\python.exe scripts/visualize_pose.py --list               # liste numérotée des vidéos
    .\\.venv\\python.exe scripts/visualize_pose.py --index 0            # 1re vidéo du CSV
    .\\.venv\\python.exe scripts/visualize_pose.py --index 0 --start 60 # à partir de 1 min
    .\\.venv\\python.exe scripts/visualize_pose.py --video "nom.mp4" --save  # + enregistre la vidéo annotée
    .\\.venv\\python.exe scripts/visualize_pose.py --index 0 --no-track # squelettes seuls, sans ByteTrack

Touches dans la fenêtre :
    Espace       pause / reprise
    Fleche droite / gauche   avancer / reculer de 10 s
    q / Echap    quitter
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

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / "outputs" / "ultralytics"))

import cv2  # noqa: E402
import yaml  # noqa: E402

from solodetection.features.video.pose_tracking import (  # noqa: E402
    TRACK_CONF, TRACKERS, frame_stride, probe_video, tracker_config,
)
from solodetection.utils.paths import data_root  # noqa: E402

WINDOW = "MJF - YOLO-Pose + ByteTrack  (espace: pause, fleches: +/-10 s, q: quitter)"
KEY_LEFT = {2424832, 81}    # flèche gauche (Windows, Linux)
KEY_RIGHT = {2555904, 83}   # flèche droite


def list_videos(csv_path: Path) -> list[str]:
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return list(dict.fromkeys(row["video_filename"] for row in csv.DictReader(f)))


def put_text(img, text: str, y: int) -> None:
    """Texte lisible sur n'importe quel fond (contour noir + texte blanc)."""
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.yaml"))
    g = p.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="afficher la liste numérotée des vidéos et quitter")
    g.add_argument("--index", type=int, help="numéro de la vidéo dans --list")
    g.add_argument("--video", help="nom de fichier de la vidéo")
    p.add_argument("--start", type=float, default=0.0, help="commencer à t secondes")
    p.add_argument("--model", default="yolo11n-pose.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=None,
                   help=f"seuil de détection (défaut : {TRACK_CONF} avec suivi, 0.25 avec --no-track)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--tracker", default="bytetrack", choices=sorted(TRACKERS),
                   help="bytetrack (rapide) ou botsort (suit mieux si la caméra bouge, plus lent)")
    p.add_argument("--no-track", action="store_true", help="YOLO-Pose seul (pas d'IDs, pas besoin de lap)")
    p.add_argument("--save", action="store_true", help="enregistrer la vidéo annotée dans features/pose_vis/")
    p.add_argument("--max-width", type=int, default=1280, help="largeur max de la fenêtre")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = data_root()
    names = list_videos(root / cfg["data"]["annotations_csv"])

    if args.list:
        for i, n in enumerate(names):
            print(f"{i:3d}  {n}")
        return 0
    if args.video:
        name = args.video
    elif args.index is not None:
        if not 0 <= args.index < len(names):
            p.error(f"--index doit être entre 0 et {len(names) - 1}")
        name = names[args.index]
    else:
        p.error("choisir une vidéo avec --index N ou --video NOM (voir --list)")

    src = root / cfg["data"]["videos_dir"] / name
    if not src.is_file():
        print(f"Vidéo introuvable : {src}")
        return 1

    from ultralytics import YOLO

    conf = args.conf if args.conf is not None else (0.25 if args.no_track else TRACK_CONF)
    tracker = None if args.no_track else tracker_config(args.tracker)
    info = probe_video(src)
    stride = frame_stride(info.fps, float(cfg["video"]["fps"]))
    model = YOLO(args.model)
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * info.fps))

    writer = None
    if args.save:
        out = root / cfg["data"]["features_dir"] / "pose_vis" / (Path(name).stem + "_pose.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), info.fps / stride,
                                 (info.width, info.height))
        print(f"Enregistrement : {out}")

    print(f"{name}\n{info.width}x{info.height}, {info.fps:.1f} fps -> 1 image sur {stride} | "
          f"{'YOLO-Pose seul' if args.no_track else 'YOLO-Pose + ' + args.tracker} | conf {conf} | "
          f"{args.model} | {args.device}")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    scale = min(1.0, args.max_width / max(info.width, 1))
    cv2.resizeWindow(WINDOW, int(info.width * scale), int(info.height * scale))

    paused, shown, last = False, None, time.time()
    frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                for _ in range(stride - 1):  # sauter les images non analysées
                    cap.grab()
                if args.no_track:
                    res = model.predict(frame, imgsz=args.imgsz, conf=conf, device=args.device, verbose=False)[0]
                else:
                    res = model.track(frame, persist=True, tracker=tracker, imgsz=args.imgsz,
                                      conf=conf, device=args.device, verbose=False)[0]
                shown = res.plot()  # boîtes + squelettes + IDs dessinés par Ultralytics
                if writer is not None:
                    writer.write(shown)

                now = time.time()
                speed = 1.0 / max(now - last, 1e-6)
                last = now
                n = 0 if res.boxes is None else len(res.boxes)
                t = frame_idx / info.fps
                put_text(shown, f"t = {int(t // 60):02d}:{t % 60:04.1f}   personnes : {n}   {speed:.1f} img/s", 25)
                frame_idx += stride

            if shown is not None:
                cv2.imshow(WINDOW, shown)
            key = cv2.waitKeyEx(1 if not paused else 50)
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
            elif key in KEY_RIGHT or key in KEY_LEFT:
                jump = 10 if key in KEY_RIGHT else -10
                frame_idx = max(0, frame_idx + int(jump * info.fps))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                # Saut dans le temps = comme une coupure caméra : on remet ByteTrack à zéro.
                trackers = getattr(getattr(model, "predictor", None), "trackers", None)
                if not args.no_track and trackers:
                    trackers[0].reset()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
