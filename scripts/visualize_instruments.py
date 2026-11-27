"""Visualiseur YOLO-World : joue une vidéo avec les instruments détectés encadrés.

Sert à vérifier à l'œil si YOLO-World reconnaît bien les instruments sur vos concerts
(années 70 floues comme vidéos récentes). Rien n'est sauvegardé dans le repo.

Exemples (depuis la racine du repo) :
    .\\.venv\\python.exe scripts/visualize_instruments.py --list
    .\\.venv\\python.exe scripts/visualize_instruments.py --index 0
    .\\.venv\\python.exe scripts/visualize_instruments.py --index 0 --start 60 --conf 0.1
    .\\.venv\\python.exe scripts/visualize_instruments.py --index 0 --with-pose   # + squelettes
    .\\.venv\\python.exe scripts/visualize_instruments.py --index 0 --save        # + enregistre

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
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / "outputs" / "ultralytics"))

import cv2  # noqa: E402
import yaml  # noqa: E402

from solodetection.features.video.instruments import (  # noqa: E402
    DEFAULT_WORLD_MODEL, load_world_model, prompt_list, prompt_to_family,
)
from solodetection.features.video.pose_tracking import frame_stride, probe_video  # noqa: E402
from solodetection.utils.paths import data_root  # noqa: E402

WINDOW = "MJF - YOLO-World instruments  (espace: pause, fleches: +/-10 s, q: quitter)"
KEY_LEFT = {2424832, 81}
KEY_RIGHT = {2555904, 83}

# Une couleur par famille (BGR), pour repérer les familles d'un coup d'œil.
FAMILY_COLORS = {
    "saxophone": (0, 200, 255), "cuivres": (0, 140, 255), "guitare": (60, 220, 60),
    "basse": (200, 120, 0), "claviers": (255, 80, 200), "batterie": (60, 60, 255),
    "autre": (200, 200, 200),
}


def list_videos(csv_path: Path) -> list[str]:
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return list(dict.fromkeys(row["video_filename"] for row in csv.DictReader(f)))


def put_text(img, text: str, org, scale: float = 0.6, color=(255, 255, 255)) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_instruments(img, res, names: list[str], fam_of: dict[str, str]) -> Counter:
    """Dessine les boîtes d'instruments (couleur = famille) et renvoie le compte par famille."""
    counts: Counter = Counter()
    if res.boxes is None:
        return counts
    for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
        prompt = names[int(k)]
        fam = fam_of.get(prompt, "autre")
        counts[fam] += 1
        color = FAMILY_COLORS.get(fam, (255, 255, 255))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, color, 2)
        put_text(img, f"{prompt} {c:.2f}", (p1[0], max(15, p1[1] - 6)), 0.5, color)
    return counts


def draw_musicians(img, frame, boxes: list, musician, max_persons: int) -> None:
    """CLIP sur chaque personne (les plus grandes d'abord) ; top-2 labels au-dessus de la boîte."""
    from solodetection.features.video.instruments import crop_person

    boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)[:max_persons]
    crops = [crop_person(frame, b) for b in boxes]
    keep = [(b, c) for b, c in zip(boxes, crops) if c.size and min(c.shape[:2]) >= 16]
    if not keep:
        return
    probs = musician.classify([c for _, c in keep])
    for (x1, y1, x2, y2), pr in zip([b for b, _ in keep], probs):
        top = sorted(pr.items(), key=lambda kv: kv[1], reverse=True)[:2]
        fam = musician.family[top[0][0]]
        color = FAMILY_COLORS.get(fam, (255, 255, 255))
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 1)
        label = f"{top[0][0]} {top[0][1]:.2f} | {top[1][0]} {top[1][1]:.2f}"
        put_text(img, label, (int(x1), max(15, int(y1) + 18)), 0.5, color)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.yaml"))
    g = p.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="afficher la liste numérotée des vidéos et quitter")
    g.add_argument("--index", type=int, help="numéro de la vidéo dans --list")
    g.add_argument("--video", help="nom de fichier de la vidéo")
    p.add_argument("--start", type=float, default=0.0, help="commencer à t secondes")
    p.add_argument("--fps", type=float, default=2.0,
                   help="images analysées par seconde (défaut 2 : les instruments bougent peu)")
    p.add_argument("--model", default=DEFAULT_WORLD_MODEL, help="yolov8s-worldv2.pt, ou m/l (plus précis, plus lent)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.15, help="seuil de détection (bas : YOLO-World est peu confiant)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--prompts", help='remplacer le vocabulaire, ex. "transverse flute,silver flute,guitar"')
    p.add_argument("--with-pose", action="store_true", help="dessiner aussi les squelettes (YOLO-Pose)")
    p.add_argument("--clip-person", action="store_true",
                   help="classer chaque musicien avec CLIP (« que joue cette personne ? ») au-dessus de sa tête")
    p.add_argument("--no-world", action="store_true", help="ne pas lancer YOLO-World (avec --clip-person : plus rapide)")
    p.add_argument("--max-persons", type=int, default=4, help="nb max de personnes classées par CLIP (les plus grandes)")
    p.add_argument("--save", action="store_true", help="enregistrer la vidéo annotée dans features/instruments_vis/")
    p.add_argument("--max-width", type=int, default=1280)
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = data_root()
    names_csv = list_videos(root / cfg["data"]["annotations_csv"])

    if args.list:
        for i, n in enumerate(names_csv):
            print(f"{i:3d}  {n}")
        return 0
    if args.video:
        name = args.video
    elif args.index is not None:
        if not 0 <= args.index < len(names_csv):
            p.error(f"--index doit être entre 0 et {len(names_csv) - 1}")
        name = names_csv[args.index]
    else:
        p.error("choisir une vidéo avec --index N ou --video NOM (voir --list)")

    src = root / cfg["data"]["videos_dir"] / name
    if not src.is_file():
        print(f"Vidéo introuvable : {src}")
        return 1

    print("Chargement de YOLO-World et du vocabulaire (CLIP)...")
    prompts = [s.strip() for s in args.prompts.split(",") if s.strip()] if args.prompts else prompt_list()
    fam_of = prompt_to_family()  # un mot-clé inconnu s'affiche dans la famille "autre"
    world = None if args.no_world else load_world_model(args.model, prompts)
    pose = None
    if args.with_pose or args.clip_person:
        from ultralytics import YOLO
        pose = YOLO("yolo11n-pose.pt")
    musician = None
    if args.clip_person:
        from solodetection.features.video.instruments import MusicianClassifier
        musician = MusicianClassifier(device=args.device)

    info = probe_video(src)
    stride = frame_stride(info.fps, args.fps)
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * info.fps))

    writer = None
    if args.save:
        out = root / cfg["data"]["features_dir"] / "instruments_vis" / (Path(name).stem + "_instruments.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), info.fps / stride,
                                 (info.width, info.height))
        print(f"Enregistrement : {out}")

    print(f"{name}\n{info.width}x{info.height}, {info.fps:.1f} fps -> 1 image sur {stride} | "
          f"{args.model} | conf {args.conf} | {len(prompts)} mots-clés")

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
                for _ in range(stride - 1):
                    cap.grab()
                shown = frame.copy()
                pres = None
                if pose is not None:
                    pres = pose.predict(frame, imgsz=args.imgsz, device=args.device, verbose=False)[0]
                    if args.with_pose:
                        shown = pres.plot(boxes=False)
                counts: Counter = Counter()
                if world is not None:
                    res = world.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
                    counts = draw_instruments(shown, res, prompts, fam_of)
                if musician is not None and pres is not None and pres.boxes is not None and len(pres.boxes):
                    draw_musicians(shown, frame, pres.boxes.xyxy.tolist(), musician, args.max_persons)
                if writer is not None:
                    writer.write(shown)

                now = time.time()
                speed = 1.0 / max(now - last, 1e-6)
                last = now
                t = frame_idx / info.fps
                found = ", ".join(f"{f} x{n}" for f, n in counts.most_common()) or "aucun instrument"
                put_text(shown, f"t = {int(t // 60):02d}:{t % 60:04.1f}   {speed:.1f} img/s", (10, 25))
                put_text(shown, found, (10, 50))
                frame_idx += stride

            if shown is not None:
                cv2.imshow(WINDOW, shown)
            key = cv2.waitKeyEx(1 if not paused else 50)
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
            elif key in KEY_RIGHT or key in KEY_LEFT:
                frame_idx = max(0, frame_idx + int((10 if key in KEY_RIGHT else -10) * info.fps))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
