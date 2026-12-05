"""Pilote « qui joue ? » : empreinte visuelle (embedding CLIP) de la personne principale à l'image.

Les identifiants ByteTrack ne servent pas à reconnaître un musicien : le tracker est remis à zéro à
chaque cut et oublie une personne au bout de 5 s. Ici, on garde pour chaque image échantillonnée
l'embedding CLIP du découpage de la personne principale : deux embeddings proches = probablement la
même personne, même d'un plan à l'autre. But : voir si deux solos du MÊME instrument qui s'enchaînent
(deux guitaristes à la suite) se distinguent à l'image, ce que l'audio ne permet pas.

Pas de YOLO à relancer : la personne principale vient des squelettes déjà extraits
(features/pose/<vidéo>.npz, mêmes règles que les features vidéo : framing.select_main). Seules les
images échantillonnées sont décodées, découpées et passées dans CLIP ; rien d'autre n'est gardé que
l'embedding (aucune image n'est enregistrée).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .framing import box_area, select_main
from .instruments import CLIP_MODEL, crop_person


def plan_samples(tracks: dict, every_s: float = 0.5, min_area: float = 0.01) -> dict[str, np.ndarray]:
    """Images à analyser : une toutes les ~`every_s` secondes parmi les images déjà analysées par YOLO,
    avec sa personne principale (boîte normalisée). Les images sans personne principale, ou dont la
    personne est minuscule (aire < `min_area` de l'image, plan large), sont sautées."""
    fps = float(tracks["src_fps"])
    analyzed = np.asarray(tracks["frames_analyzed"], np.int64)
    if len(analyzed) == 0:
        return {k: np.zeros((0,) + s, d) for k, s, d in
                (("frame", (), np.int64), ("time_s", (), np.float32), ("box_xyxyn", (4,), np.float32),
                 ("area", (), np.float32), ("shot", (), np.int32))}
    step = max(1, int(round(every_s * fps)))
    wanted = np.unique((analyzed // step) * step)                 # une cible toutes les `step` images
    picks = analyzed[np.searchsorted(analyzed, wanted).clip(0, len(analyzed) - 1)]
    picks = np.unique(picks)

    det_frame = np.asarray(tracks["frame"], np.int64)
    order = np.argsort(det_frame, kind="stable")
    det_frame = det_frame[order]
    out = {"frame": [], "time_s": [], "box_xyxyn": [], "area": [], "shot": []}
    for f in picks:
        a, b = np.searchsorted(det_frame, f), np.searchsorted(det_frame, f, side="right")
        if b <= a:
            continue
        idx = order[a:b]
        k = select_main(tracks["box_xyxyn"][idx], tracks["box_conf"][idx], tracks["kpt_conf"][idx])
        if k < 0:
            continue
        box = np.asarray(tracks["box_xyxyn"][idx[k]], np.float32)
        area = float(box_area(box))
        if area < min_area:
            continue
        out["frame"].append(int(f)); out["time_s"].append(f / fps); out["box_xyxyn"].append(box)
        out["area"].append(area); out["shot"].append(int(tracks["shot"][idx[k]]))
    return {"frame": np.array(out["frame"], np.int64), "time_s": np.array(out["time_s"], np.float32),
            "box_xyxyn": np.array(out["box_xyxyn"], np.float32).reshape(-1, 4),
            "area": np.array(out["area"], np.float32), "shot": np.array(out["shot"], np.int32)}


def iter_crops(video_path: str | Path, frames: np.ndarray, boxes_xyxyn: np.ndarray):
    """Lit la vidéo une fois, dans l'ordre, et rend (i, découpage BGR) pour chaque image demandée."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir la vidéo : {video_path}")
    try:
        targets = {int(f): i for i, f in enumerate(frames)}
        last = int(max(frames)) if len(frames) else -1
        idx = 0
        while idx <= last:
            if not cap.grab():
                break
            if idx in targets:
                ok, frame = cap.retrieve()
                if ok:
                    i = targets[idx]
                    h, w = frame.shape[:2]
                    x1, y1, x2, y2 = boxes_xyxyn[i] * np.array([w, h, w, h], np.float32)
                    crop = crop_person(frame, (x1, y1, x2, y2))   # marge 15 % : garde l'instrument
                    if crop.size:
                        yield i, crop
            idx += 1
    finally:
        cap.release()


class ClipEmbedder:
    """Embedding CLIP (normalisé) d'images BGR. Même modèle et mêmes poids que MusicianClassifier."""

    def __init__(self, device: str = "cpu", weights_dir: str | Path | None = None):
        import clip
        import torch

        weights_dir = Path(weights_dir) if weights_dir else Path(__file__).resolve().parents[4] / "weights" / "clip"
        self.torch, self.device = torch, device
        self.model, self.preprocess = clip.load(CLIP_MODEL, device=device, download_root=str(weights_dir))
        self.model.eval()

    def __call__(self, crops_bgr: list) -> np.ndarray:
        import cv2
        from PIL import Image

        torch = self.torch
        batch = torch.stack([self.preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                             for c in crops_bgr]).to(self.device)
        with torch.no_grad():
            e = self.model.encode_image(batch).float()
        return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()


def embed_samples(video_path, plan: dict, embed_fn, batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """(indices des échantillons gardés, embeddings (N, D) float16) pour un plan de plan_samples."""
    keep, embs, buf, buf_i = [], [], [], []
    for i, crop in iter_crops(video_path, plan["frame"], plan["box_xyxyn"]):
        buf.append(crop); buf_i.append(i)
        if len(buf) == batch:
            embs.append(embed_fn(buf)); keep += buf_i; buf, buf_i = [], []
    if buf:
        embs.append(embed_fn(buf)); keep += buf_i
    E = np.concatenate(embs).astype(np.float16) if embs else np.zeros((0, 0), np.float16)
    return np.array(keep, np.int64), E


def segment_separation(t: np.ndarray, E: np.ndarray, seg1: tuple[float, float], seg2: tuple[float, float],
                       min_n: int = 4) -> dict | None:
    """Les images de seg1 et de seg2 montrent-elles des personnes différentes ?

    within : similarité cosinus moyenne entre images d'un même segment ; across : entre les deux.
    acc : exactitude d'un classifieur « centroïde le plus proche » en leave-one-out (0,5 = indiscernables,
    1 = parfaitement séparés). None si un segment a moins de `min_n` images."""
    E = np.asarray(E, np.float32)
    m1 = (t >= seg1[0]) & (t < seg1[1])
    m2 = (t >= seg2[0]) & (t < seg2[1])
    A, B = E[m1], E[m2]
    if len(A) < min_n or len(B) < min_n:
        return None

    def mean_offdiag(X):
        S = X @ X.T
        n = len(X)
        return float((S.sum() - np.trace(S)) / (n * (n - 1)))

    across = float((A @ B.T).mean())
    sa, sb = A.sum(0), B.sum(0)
    correct = 0
    for X, s_own, s_other, n_own, n_other in ((A, sa, sb, len(A), len(B)), (B, sb, sa, len(B), len(A))):
        for x in X:
            c_own = (s_own - x) / (n_own - 1)           # centroïde de son segment, sans elle-même
            c_other = s_other / n_other
            correct += float(x @ c_own) / (np.linalg.norm(c_own) + 1e-9) > float(x @ c_other) / (np.linalg.norm(c_other) + 1e-9)
    return {"n1": int(len(A)), "n2": int(len(B)), "within1": mean_offdiag(A), "within2": mean_offdiag(B),
            "across": across, "acc": correct / (len(A) + len(B))}
