"""(Optionnel) YOLO-World : association instruments visibles <-> squelettes.

YOLO-World est un détecteur « à vocabulaire ouvert » : on lui donne des mots (« saxophone »,
« drum kit »...) et il cherche ces objets dans l'image, sans réentraînement.

Ce module définit pour l'instant le vocabulaire (familles d'instruments -> mots-clés) et le
chargement du modèle. Les features (instrument tenu par la personne principale) viendront
une fois la détection validée à l'œil avec scripts/visualize_instruments.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Famille -> mots-clés donnés à YOLO-World (en anglais : c'est la langue de CLIP).
# Plusieurs mots par famille : YOLO-World reconnaît mieux certains termes que d'autres.
# Familles alignées sur celles prévues pour les features (6 familles + "autre").
INSTRUMENT_PROMPTS: dict[str, tuple[str, ...]] = {
    "saxophone": ("saxophone",),
    "cuivres":   ("trumpet", "trombone", "flugelhorn"),
    "guitare":   ("electric guitar", "acoustic guitar"),
    "basse":     ("bass guitar", "double bass"),
    "claviers":  ("piano", "keyboard", "organ", "synthesizer", "sampler", "drum machine"),
    "batterie":  ("drum kit", "cymbal", "conga drum"),
    # Pas de "microphone" : il prenait la volute de la contrebasse pour un micro.
    "autre":     ("transverse flute", "violin", "harmonica"),
}

DEFAULT_WORLD_MODEL = "yolov8s-worldv2.pt"


def prompt_list() -> list[str]:
    """Tous les mots-clés, dans un ordre fixe (l'indice = la classe YOLO-World)."""
    return [p for prompts in INSTRUMENT_PROMPTS.values() for p in prompts]


def prompt_to_family() -> dict[str, str]:
    return {p: fam for fam, prompts in INSTRUMENT_PROMPTS.items() for p in prompts}


def load_world_model(model_name: str = DEFAULT_WORLD_MODEL, prompts: list[str] | None = None):
    """Charge YOLO-World et fixe son vocabulaire (calcule les embeddings texte CLIP une fois)."""
    from ultralytics import YOLOWorld

    model = YOLOWorld(model_name)
    model.set_classes(prompts or prompt_list())
    return model


# --- Classification du musicien entier avec CLIP ------------------------------------------
# YOLO-World cherche l'OBJET instrument : une flûte fine en basse résolution lui échappe.
# Ici on découpe chaque personne et on demande à CLIP « que joue ce musicien ? » : il juge
# l'ensemble (posture, mains à la bouche, échelle de l'instrument), pas seulement l'objet.
# Label -> (famille, phrases décrivant la scène). Plusieurs phrases par label = plus robuste.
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

CLIP_MODEL = "ViT-B/32"  # même modèle que celui téléchargé pour YOLO-World (weights/clip)


class MusicianClassifier:
    """Zero-shot CLIP sur le découpage d'une personne -> probabilité par label."""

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

        # Un embedding texte par label = moyenne des embeddings de ses phrases.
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
        """crops_bgr : images (numpy BGR, OpenCV) -> une distribution de probas par image."""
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


# Colonnes de features : 6 familles (les instruments rares -> "autre", pas de colonne).
FAMILY_COLUMNS = ("saxophone", "cuivres", "guitare", "basse", "claviers", "batterie")


def family_probs(probs, labels) -> np.ndarray:
    """Probas CLIP par label -> [a_un_instrument, p(saxophone), ..., p(batterie)] (7 valeurs).

    a_un_instrument = 1 - p(chanteur) - p(pas d'instrument).
    """
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    fam = [MUSICIAN_LABELS.get(str(lab), ("autre",))[0] for lab in labels]
    out = np.zeros(1 + len(FAMILY_COLUMNS))
    out[0] = 1.0 - sum(p for p, f in zip(probs, fam) if f == "aucun")
    for j, col in enumerate(FAMILY_COLUMNS, start=1):
        out[j] = sum(p for p, f in zip(probs, fam) if f == col)
    return out


def crop_person(frame, xyxy, margin: float = 0.15):
    """Découpe une personne avec une marge (pour garder l'instrument qui dépasse du corps)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = xyxy
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    x2, y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
    return frame[y1:y2, x1:x2]
