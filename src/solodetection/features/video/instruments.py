"""(Optional) Instrument recognition on video: CLIP zero-shot classification of a person (the `inst_*` video
features).

YOLO-World (an open-vocabulary object detector) was tried first and dropped: it mistook a flute for a guitar and a
sampler for a piano. CLIP judges the whole musician (posture, hands, instrument), not only the object.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# --- Classifying the whole musician with CLIP ------------------------------------------
# Each person is cropped and CLIP is asked "what is this musician playing?": it judges the whole
# (posture, hands at the mouth, instrument scale), so a thin flute at low resolution is not missed.
# Label -> (family, sentences describing the scene). Several sentences per label = more robust.
MUSICIAN_LABELS: dict[str, tuple[str, tuple[str, ...]]] = {
    "flute":         ("autre",     ("a musician playing the flute", "a flutist playing a transverse flute")),
    "saxophone":     ("saxophone", ("a musician playing the saxophone", "a saxophonist")),
    "trumpet":       ("cuivres",   ("a musician playing the trumpet", "a trumpeter")),
    "trombone":      ("cuivres",   ("a musician playing the trombone",)),
    "guitar":        ("guitare",   ("a musician playing an electric guitar", "a guitarist playing a guitar")),
    "bass":          ("basse",     ("a musician playing a bass guitar", "a bassist")),
    "double bass":   ("basse",     ("a musician playing a double bass", "a jazz bassist playing an upright bass")),
    "piano":         ("claviers",  ("a pianist playing the piano", "a musician playing a keyboard")),
    "sampler":       ("claviers",  ("a musician playing a sampler", "a person pressing pads on a drum machine")),
    "drums":         ("batterie",  ("a drummer playing a drum kit", "a drummer hitting cymbals")),
    "percussion":    ("batterie",  ("a percussionist playing congas", "a musician playing hand drums")),
    "violin":        ("autre",     ("a musician playing the violin",)),
    "harmonica":     ("autre",     ("a musician playing the harmonica",)),
    "singer":        ("aucun",     ("a singer singing into a microphone", "a vocalist holding a microphone")),
    "no instrument": ("aucun",     ("a person standing on stage", "a person in the audience")),
}

CLIP_MODEL = "ViT-B/32"   # weights downloaded to weights/clip


class MusicianClassifier:
    """CLIP zero-shot on the crop of a person -> probability per label."""

    def __init__(self, device: str = "cpu", weights_dir: str | Path | None = None):
        import clip
        import torch

        weights_dir = Path(weights_dir) if weights_dir else Path(__file__).resolve().parents[4] / "weights" / "clip"
        self.torch = torch
        self.device = device
        self.model, self.preprocess = clip.load(CLIP_MODEL, device=device, download_root=str(weights_dir))
        self.model.eval()
        self.labels = list(MUSICIAN_LABELS)
        self.family = {lab: MUSICIAN_LABELS[lab][0] for lab in self.labels}

        # One text embedding per label = mean of the embeddings of its sentences.
        with torch.no_grad():
            embs = []
            for lab in self.labels:
                tokens = clip.tokenize(list(MUSICIAN_LABELS[lab][1])).to(device)
                e = self.model.encode_text(tokens).float()
                e = e / e.norm(dim=-1, keepdim=True)
                e = e.mean(dim=0)
                embs.append(e / e.norm())
            self.text_emb = torch.stack(embs)  # (L, D)

    def classify(self, crops_bgr: list) -> list[dict[str, float]]:
        """crops_bgr: images (numpy BGR, OpenCV) -> one probability distribution per image."""
        if not crops_bgr:
            return []
        import cv2
        from PIL import Image

        torch = self.torch
        batch = torch.stack([
            self.preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops_bgr
        ]).to(self.device)
        with torch.no_grad():
            img = self.model.encode_image(batch).float()
            img = img / img.norm(dim=-1, keepdim=True)
            probs = (100.0 * img @ self.text_emb.T).softmax(dim=-1).cpu().numpy()
        return [dict(zip(self.labels, p.tolist())) for p in probs]


# Feature columns: 6 families (rare instruments -> "autre", no column).
FAMILY_COLUMNS = ("saxophone", "cuivres", "guitare", "basse", "claviers", "batterie")


def family_probs(probs, labels) -> np.ndarray:
    """CLIP probabilities per label -> [has_instrument, p(saxophone), ..., p(drums)] (7 values).

    has_instrument = 1 - p(singer) - p(no instrument).
    """
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    fam = [MUSICIAN_LABELS.get(str(lab), ("autre",))[0] for lab in labels]
    out = np.zeros(1 + len(FAMILY_COLUMNS))
    out[0] = 1.0 - sum(p for p, f in zip(probs, fam) if f == "aucun")
    for j, col in enumerate(FAMILY_COLUMNS, start=1):
        out[j] = sum(p for p, f in zip(probs, fam) if f == col)
    return out


def crop_person(frame, xyxy, margin: float = 0.15):
    """Crops a person with a margin (to keep the instrument that sticks out of the body)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = xyxy
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    x2, y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
    return frame[y1:y2, x1:x2]
