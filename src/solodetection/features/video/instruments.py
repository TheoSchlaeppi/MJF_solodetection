"""(Optionnel) YOLO-World : association instruments visibles <-> squelettes.

YOLO-World est un détecteur « à vocabulaire ouvert » : on lui donne des mots (« saxophone »,
« drum kit »...) et il cherche ces objets dans l'image, sans réentraînement.

Ce module définit pour l'instant le vocabulaire (familles d'instruments -> mots-clés) et le
chargement du modèle. Les features (instrument tenu par la personne principale) viendront
une fois la détection validée à l'œil avec scripts/visualize_instruments.py.
"""

from __future__ import annotations

# Famille -> mots-clés donnés à YOLO-World (en anglais : c'est la langue de CLIP).
# Plusieurs mots par famille : YOLO-World reconnaît mieux certains termes que d'autres.
# Familles alignées sur celles prévues pour les features (6 familles + "autre").
INSTRUMENT_PROMPTS: dict[str, tuple[str, ...]] = {
    "saxophone": ("saxophone",),
    "cuivres":   ("trumpet", "trombone", "flugelhorn"),
    "guitare":   ("electric guitar", "acoustic guitar"),
    "basse":     ("bass guitar", "double bass"),
    "claviers":  ("piano", "keyboard", "organ"),
    "batterie":  ("drum kit", "cymbal", "conga drum"),
    "autre":     ("violin", "flute", "harmonica", "microphone"),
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
