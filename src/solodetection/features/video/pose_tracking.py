"""YOLO-Pose + ByteTrack à 10 FPS : squelettes suivis dans le temps.

Pour chaque vidéo on analyse ~10 images/s. Sur chaque image analysée, YOLO-Pose détecte les
personnes et leurs 17 points-clés (format COCO), et ByteTrack leur attribue un identifiant
stable d'une image à l'autre (les identifiants repartent à zéro après une coupure caméra,
c'est attendu).

Sortie : un dictionnaire de tableaux numpy, une ligne par détection (personne × image),
sauvegardé en .npz compressé. Coordonnées normalisées dans [0, 1] par la taille de l'image,
pour que les vidéos de résolutions différentes (1970 vs 2020) soient comparables.

    frame        (N,)        int32    indice de l'image dans la vidéo d'origine
    time_s       (N,)        float32  temps en secondes
    track_id     (N,)        int32    identifiant de piste (-1 si pas encore confirmé)
    box_xyxyn    (N, 4)      float32  boîte (x1, y1, x2, y2) normalisée
    box_conf     (N,)        float32  confiance de la détection
    kpt_xyn      (N, 17, 2)  float32  points-clés (x, y) normalisés (0 si invisible)
    kpt_conf     (N, 17)     float32  confiance de chaque point-clé
    frames_analyzed (F,)     int32    toutes les images analysées, y compris celles sans
                                      personne détectée (utile pour le cadrage)
    + métadonnées scalaires : src_fps, width, height, n_frames, stride, model, tracker
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
N_KPT = len(KEYPOINT_NAMES)

DETECTION_KEYS = ("frame", "time_s", "track_id", "box_xyxyn", "box_conf", "kpt_xyn", "kpt_conf")

# Seuil de détection passé à YOLO quand on suit les personnes. Il doit rester BAS (0.1) :
# ByteTrack/BoT-SORT utilisent les détections faibles (0.1-0.25) pour prolonger les pistes
# existantes. Un seuil à 0.25 les supprime et fait changer les IDs dès qu'une détection faiblit.
TRACK_CONF = 0.1

TRACKERS_DIR = Path(__file__).resolve().parents[4] / "configs" / "trackers"
TRACKERS = {
    "bytetrack": TRACKERS_DIR / "bytetrack_mjf.yaml",
    "botsort": TRACKERS_DIR / "botsort_mjf.yaml",  # + compensation caméra et ré-identification
}


def tracker_config(name: str) -> str:
    """'bytetrack' / 'botsort' -> fichier de config MJF ; sinon renvoyé tel quel (chemin .yaml)."""
    path = TRACKERS.get(name)
    if path is None:
        return name
    if not path.is_file():
        raise FileNotFoundError(f"Config de tracker introuvable : {path}")
    return str(path)


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    n_frames: int
    width: int
    height: int


def probe_video(path: str | Path) -> VideoInfo:
    """Lit fps, nombre d'images et résolution d'une vidéo (sans la décoder)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir la vidéo : {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        info = VideoInfo(
            fps=float(fps) if fps > 0 else 25.0,  # certaines vieilles vidéos ne déclarent pas de fps
            n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()
    return info


def frame_stride(src_fps: float, target_fps: float) -> int:
    """Pas d'échantillonnage : on garde 1 image sur `stride` pour approcher target_fps."""
    if target_fps <= 0:
        raise ValueError("target_fps doit être > 0")
    return max(1, round(src_fps / target_fps))


def _empty_detections() -> dict[str, np.ndarray]:
    return {
        "frame": np.zeros(0, np.int32),
        "time_s": np.zeros(0, np.float32),
        "track_id": np.zeros(0, np.int32),
        "box_xyxyn": np.zeros((0, 4), np.float32),
        "box_conf": np.zeros(0, np.float32),
        "kpt_xyn": np.zeros((0, N_KPT, 2), np.float32),
        "kpt_conf": np.zeros((0, N_KPT), np.float32),
    }


def _to_numpy(x) -> np.ndarray:
    """Tenseur torch (ou déjà numpy) -> numpy."""
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


def result_to_detections(result, frame_idx: int, fps: float) -> dict[str, np.ndarray]:
    """Convertit un résultat Ultralytics (une image) en tableaux, une ligne par personne."""
    boxes = getattr(result, "boxes", None)
    n = 0 if boxes is None else len(boxes)
    if n == 0:
        return _empty_detections()

    ids = boxes.id
    track_id = np.full(n, -1, np.int32) if ids is None else _to_numpy(ids).astype(np.int32)

    kpts = getattr(result, "keypoints", None)
    if kpts is not None and len(kpts) == n:
        kpt_xyn = _to_numpy(kpts.xyn).astype(np.float32).reshape(n, N_KPT, 2)
        kpt_conf = (
            np.ones((n, N_KPT), np.float32) if kpts.conf is None
            else _to_numpy(kpts.conf).astype(np.float32).reshape(n, N_KPT)
        )
    else:
        kpt_xyn = np.zeros((n, N_KPT, 2), np.float32)
        kpt_conf = np.zeros((n, N_KPT), np.float32)

    return {
        "frame": np.full(n, frame_idx, np.int32),
        "time_s": np.full(n, frame_idx / fps, np.float32),
        "track_id": track_id,
        "box_xyxyn": _to_numpy(boxes.xyxyn).astype(np.float32).reshape(n, 4),
        "box_conf": _to_numpy(boxes.conf).astype(np.float32).reshape(n),
        "kpt_xyn": kpt_xyn,
        "kpt_conf": kpt_conf,
    }


def concat_detections(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not parts:
        return _empty_detections()
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in DETECTION_KEYS}


def track_video(
    video_path: str | Path,
    model_name: str = "yolo11n-pose.pt",
    target_fps: float = 10.0,
    tracker: str = "bytetrack",
    imgsz: int = 640,
    conf: float = TRACK_CONF,
    device: str = "cpu",
    progress: bool = True,
) -> dict[str, np.ndarray]:
    """Lance YOLO-Pose + ByteTrack sur une vidéo et renvoie les détections suivies."""
    from ultralytics import YOLO

    info = probe_video(video_path)
    stride = frame_stride(info.fps, target_fps)
    model = YOLO(model_name)

    stream = model.track(
        source=str(video_path),
        stream=True,
        tracker=tracker_config(tracker),
        vid_stride=stride,  # Ultralytics lit les images 0, stride, 2*stride, ...
        imgsz=imgsz,
        conf=conf,
        device=device,
        persist=True,
        verbose=False,
    )

    expected = int(np.ceil(info.n_frames / stride)) if info.n_frames > 0 else None
    if progress:
        from tqdm import tqdm
        stream = tqdm(stream, total=expected, desc=Path(video_path).name[:40], unit="img")

    parts, analyzed = [], []
    for k, result in enumerate(stream):
        frame_idx = k * stride
        analyzed.append(frame_idx)
        parts.append(result_to_detections(result, frame_idx, info.fps))

    out = concat_detections(parts)
    out["frames_analyzed"] = np.asarray(analyzed, np.int32)
    out.update(
        src_fps=np.float32(info.fps),
        width=np.int32(info.width),
        height=np.int32(info.height),
        n_frames=np.int32(info.n_frames),
        stride=np.int32(stride),
        model=np.str_(model_name),
        tracker=np.str_(tracker),
    )
    return out


def save_tracks(path: str | Path, data: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)  # écriture atomique : pas de fichier à moitié écrit si on interrompt


def load_tracks(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
