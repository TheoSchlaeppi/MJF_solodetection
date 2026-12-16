"""Instrument annoté (texte libre du CSV) -> une des 7 familles prédites par le modèle.

Avec 210 solos (4 flûtes, 2 clarinettes...), les instruments rares ne peuvent pas être appris seuls :
on les regroupe en familles, les mêmes que les features vidéo CLIP (+ « autre »).
"""

from __future__ import annotations

FAMILIES = ("guitare", "saxophone", "claviers", "cuivres", "basse", "batterie", "autre")

# (motif cherché dans l'annotation en minuscules, famille). Le PREMIER motif trouvé dans le texte gagne,
# donc « saxophone; trompette » -> saxophone, « piano / synthé » -> claviers.
_RULES = (
    ("sax", "saxophone"),
    ("guitar", "guitare"),
    ("piano", "claviers"), ("synth", "claviers"), ("orgue", "claviers"), ("clavier", "claviers"),
    ("trompette", "cuivres"), ("trombone", "cuivres"), ("bugle", "cuivres"), ("cuivre", "cuivres"),
    ("basse", "basse"),  # couvre aussi « contrebasse »
    ("batterie", "batterie"), ("percussion", "batterie"), ("conga", "batterie"),
)


def instrument_family(label: str) -> str:
    """'guitare électrique' -> 'guitare' ; un instrument inconnu -> 'autre'."""
    text = label.lower()
    hits = [(text.find(pat), fam) for pat, fam in _RULES if pat in text]
    return min(hits)[1] if hits else "autre"


def family_index(label: str) -> int:
    return FAMILIES.index(instrument_family(label))
