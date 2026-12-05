"""Qui est à l'image ? Visage (ArcFace) + corps (DINOv2) de la personne principale, puis identités
regroupées sur TOUTE la vidéo.

ByteTrack oublie une personne après chaque cut ou 5 s d'absence. Ici, chaque image échantillonnée reçoit :
  - un vecteur de visage ArcFace (InsightFace, modèle buffalo_l) quand un visage est visible : entraîné à
    ne garder que l'identité (indépendant de l'éclairage, de l'angle, du fond) ;
  - un vecteur de corps DINOv2 (facebook/dinov2-base) : vêtements, silhouette, instrument, toujours dispo.
Puis cluster_identities regroupe les visages de toute la vidéo en identités (musicien A, B, ...) et donne
aux images sans visage l'identité dont le corps est le plus proche. Une identité reste donc la même d'un
plan à l'autre, même si le musicien revient trois minutes plus tard.

La personne principale vient des squelettes déjà extraits (features/pose/, via identity.plan_samples).
Seuls les vecteurs sont gardés, aucune image.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .identity import iter_crops

WEIGHTS = Path(__file__).resolve().parents[4] / "weights"
FACE_MODEL = "buffalo_l"
BODY_MODEL = "facebook/dinov2-base"
FACE_DIM, BODY_DIM = 512, 768


class FaceEmbedder:
    """ArcFace : (vecteur normalisé (512,), score de détection, largeur du visage en px) du plus grand
    visage du découpage, ou (None, 0, 0) s'il n'y en a pas."""

    def __init__(self, det_size: int = 320, det_thresh: float = 0.5, coreml: bool = False,
                 root: str | Path | None = None):
        from insightface.app import FaceAnalysis

        providers = (["CoreMLExecutionProvider"] if coreml else []) + ["CPUExecutionProvider"]
        self.app = FaceAnalysis(name=FACE_MODEL, root=str(root or WEIGHTS / "insightface"),
                                allowed_modules=["detection", "recognition"], providers=providers)
        self.app.prepare(ctx_id=0, det_thresh=det_thresh, det_size=(det_size, det_size))

    def __call__(self, crop_bgr: np.ndarray) -> tuple[np.ndarray | None, float, float]:
        faces = [f for f in self.app.get(crop_bgr) if getattr(f, "normed_embedding", None) is not None]
        if not faces:
            return None, 0.0, 0.0
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return np.asarray(f.normed_embedding, np.float32), float(f.det_score), float(f.bbox[2] - f.bbox[0])


def square_pad(img: np.ndarray, size: int = 224) -> np.ndarray:
    """Complète en carré (bandes noires) puis redimensionne : la personne entière reste visible
    (un recadrage central couperait la tête et les jambes d'un découpage vertical)."""
    import cv2

    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), img.dtype)
    y, x = (s - h) // 2, (s - w) // 2
    out[y:y + h, x:x + w] = img
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


class BodyEmbedder:
    """DINOv2 : vecteur normalisé (768,) du découpage de la personne (jeton CLS)."""

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, device: str = "cpu", cache_dir: str | Path | None = None):
        import torch
        from transformers import AutoModel

        self.torch, self.device = torch, device
        self.model = AutoModel.from_pretrained(BODY_MODEL, cache_dir=str(cache_dir or WEIGHTS / "dinov2"))
        self.model.to(device).eval()

    def __call__(self, crops_bgr: list) -> np.ndarray:
        torch = self.torch
        x = np.stack([square_pad(c)[:, :, ::-1].astype(np.float32) / 255.0 for c in crops_bgr])  # BGR -> RGB
        x = torch.from_numpy(((x - self.MEAN) / self.STD).transpose(0, 3, 1, 2).copy()).to(self.device)
        with torch.no_grad():
            e = self.model(pixel_values=x).pooler_output.float()
        return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()


def extract_person_vectors(video_path, plan: dict, face_fn, body_fn, batch: int = 32) -> dict[str, np.ndarray]:
    """Visage + corps pour chaque image d'un plan de identity.plan_samples (une seule lecture de la vidéo).

    Rend keep (indices du plan gardés), face_emb (N, 512) float16 (zéros sans visage), face_ok (N,),
    face_score (N,), face_px (N,), body_emb (N, D) float16."""
    keep, face, ok, score, px, body, buf = [], [], [], [], [], [], []
    for i, crop in iter_crops(video_path, plan["frame"], plan["box_xyxyn"]):
        e, s, w = face_fn(crop)
        keep.append(i); ok.append(e is not None); score.append(s); px.append(w)
        face.append(e if e is not None else np.zeros(FACE_DIM, np.float32))
        buf.append(crop)
        if len(buf) == batch:
            body.append(body_fn(buf)); buf = []
    if buf:
        body.append(body_fn(buf))
    n = len(keep)
    return {"keep": np.array(keep, np.int64),
            "face_emb": np.array(face, np.float16).reshape(n, -1),
            "face_ok": np.array(ok, bool), "face_score": np.array(score, np.float32),
            "face_px": np.array(px, np.float32),
            "body_emb": (np.concatenate(body) if body else np.zeros((0, BODY_DIM))).astype(np.float16)}


def cluster_identities(face_emb: np.ndarray, face_ok: np.ndarray, body_emb: np.ndarray,
                       face_thr: float = 0.4, min_size: int = 3, body_thr: float = 0.5,
                       body_margin: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Identités sur toute la vidéo : (labels (N,) int, -1 = inconnue ; source (N,) 0 rien, 1 visage, 2 corps).

    1. Visages : regroupement hiérarchique (lien moyen, cosinus) ; deux groupes fusionnent si leur
       similarité moyenne >= face_thr. Groupes de moins de min_size images écartés (fausses détections).
    2. Images sans visage (ou visage écarté) : identité dont le corps moyen (DINOv2 des images de cette
       identité) est le plus proche, si similarité >= body_thr et avance >= body_margin sur la suivante."""
    n = len(face_ok)
    labels = np.full(n, -1, np.int64)
    source = np.zeros(n, np.int8)
    fi = np.flatnonzero(face_ok)
    if len(fi) >= 2:
        from sklearn.cluster import AgglomerativeClustering

        F = np.asarray(face_emb, np.float32)[fi]
        lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                      distance_threshold=1.0 - face_thr).fit_predict(F)
        ids, counts = np.unique(lab, return_counts=True)
        big = ids[counts >= min_size]
        remap = {c: k for k, c in enumerate(big[np.argsort(-counts[np.isin(ids, big)], kind="stable")])}
        labels[fi] = [remap.get(c, -1) for c in lab]
        source[fi[labels[fi] >= 0]] = 1
    k = int(labels.max()) + 1
    if k == 0:
        return labels, source
    B = np.asarray(body_emb, np.float32)
    C = np.stack([B[labels == j].mean(0) for j in range(k)])
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
    rest = np.flatnonzero(labels < 0)
    if len(rest):
        S = B[rest] @ C.T
        best = S.argmax(1)
        top = S[np.arange(len(rest)), best]
        second = np.sort(S, 1)[:, -2] if k > 1 else np.full(len(rest), -1.0)
        okb = (top >= body_thr) & (top - second >= body_margin)
        labels[rest[okb]] = best[okb]
        source[rest[okb]] = 2
    return labels, source


def dominant_identity(labels: np.ndarray, mask: np.ndarray, min_n: int = 3) -> tuple[int, float, int]:
    """(identité majoritaire, sa part parmi les images identifiées, nb d'images identifiées) dans `mask` ;
    identité -1 si moins de min_n images identifiées."""
    lab = labels[mask & (labels >= 0)]
    if len(lab) < min_n:
        return -1, 0.0, int(len(lab))
    ids, c = np.unique(lab, return_counts=True)
    return int(ids[c.argmax()]), float(c.max() / len(lab)), int(len(lab))


# --- Features par fenêtre de 0,5 s : un « ByteTrack amélioré » qui garde les musiciens en mémoire -------------

WINDOW_FEATURES = ["pid_known", "pid_share", "pid_switch", "pid_nov_face", "pid_nov_body",
                   "pid_run_before", "pid_run_after"]
RUN_CAP_S = 60.0


def _window_sums(idx: np.ndarray, values: np.ndarray, T: int) -> np.ndarray:
    """Somme des `values` (N, D) par fenêtre (T, D)."""
    out = np.zeros((T, values.shape[1]), np.float64)
    ok = (idx >= 0) & (idx < T)
    np.add.at(out, idx[ok], values[ok])
    return out


def _rolling(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sommes sur les n fenêtres avant i ([i-n, i)) et à partir de i ([i, i+n)), pour chaque i."""
    T = len(x)
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0)])
    i = np.arange(T)
    return c[i] - c[np.clip(i - n, 0, T)], c[np.clip(i + n, 0, T)] - c[i]


def _novelty(sums: np.ndarray, counts: np.ndarray, n: int, min_n: int) -> np.ndarray:
    """1 - cos(moyenne avant, moyenne après) ; 0 s'il y a moins de min_n images d'un côté."""
    sb, sa = _rolling(sums, n)
    cb, ca = _rolling(counts[:, None], n)
    cos = (sb * sa).sum(1) / (np.linalg.norm(sb, axis=1) * np.linalg.norm(sa, axis=1) + 1e-9)
    return np.where((cb[:, 0] >= min_n) & (ca[:, 0] >= min_n), np.clip(1.0 - cos, 0.0, 1.0), 0.0)


def window_features(time_s: np.ndarray, labels: np.ndarray, face_emb: np.ndarray, face_ok: np.ndarray,
                    body_emb: np.ndarray, T: int, window_s: float = 0.5, context_s: float = 10.0,
                    min_n: int = 3) -> np.ndarray:
    """(T, 7) float32, dans [0, 1], à partir des identités de cluster_identities :

    pid_known      la personne principale de la fenêtre a une identité
    pid_share      part du temps d'écran de cette identité dans la vidéo (soliste vedette ou musicien de passage)
    pid_switch     part des images des `context_s` s suivantes dont l'identité n'est PAS celle qui dominait
                   les `context_s` s précédentes : un autre musicien prend la place
    pid_nov_face   1 - cos(visage moyen avant, visage moyen après) sur `context_s` s
    pid_nov_body   idem avec le corps
    pid_run_before depuis combien de temps cette identité est à l'image, à travers les cuts (/60 s, plafonné)
    pid_run_after  pendant combien de temps elle y restera (/60 s, plafonné)
    """
    out = np.zeros((T, len(WINDOW_FEATURES)), np.float32)
    idx = np.floor(np.asarray(time_s, np.float64) / window_s).astype(np.int64)
    n = max(1, int(round(context_s / window_s)))
    labels = np.asarray(labels, np.int64)
    known = labels >= 0
    if len(idx) == 0:
        return out
    K = int(labels.max()) + 1 if known.any() else 0

    # identité par fenêtre : la plus fréquente parmi ses images, -1 si aucune
    win_lab = np.full(T, -1, np.int64)
    if K:
        counts = _window_sums(idx[known], np.eye(K)[labels[known]], T)        # (T, K)
        has = counts.sum(1) > 0
        win_lab[has] = counts[has].argmax(1)
        share = np.bincount(labels[known], minlength=K) / known.sum()
        out[:, 0] = has
        out[has, 1] = share[win_lab[has]]
        cb, ca = _rolling(counts, n)
        dom = cb.argmax(1)
        tot_a = ca.sum(1)
        okw = (cb.sum(1) >= min_n) & (tot_a >= min_n)
        out[okw, 2] = 1.0 - ca[okw, dom[okw]] / tot_a[okw]

    F = np.asarray(face_emb, np.float32)
    fo = np.asarray(face_ok, bool)
    out[:, 3] = _novelty(_window_sums(idx[fo], F[fo], T), _window_sums(idx[fo], np.ones((fo.sum(), 1)), T)[:, 0],
                         n, min_n)
    B = np.asarray(body_emb, np.float32)
    out[:, 4] = _novelty(_window_sums(idx, B, T), _window_sums(idx, np.ones((len(idx), 1)), T)[:, 0], n, min_n)

    # durée de présence continue de l'identité (les fenêtres sans identité ne coupent pas la série)
    cap = int(round(RUN_CAP_S / window_s))
    for col, order in ((5, range(T)), (6, range(T - 1, -1, -1))):
        cur, start = -1, 0
        for k, i in enumerate(order):
            lab = win_lab[i]
            if lab < 0:
                continue
            if lab != cur:
                cur, start = lab, k
            out[i, col] = min(k - start, cap) / cap
    return out
