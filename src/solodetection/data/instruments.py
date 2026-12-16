"""Annotated instrument (free text in the CSV) -> one of the 7 families predicted by the model.

With 210 solos (4 flutes, 2 clarinets...), rare instruments cannot be learned on their own:
they are grouped into families, the same as the CLIP video features (+ "other").
"""

from __future__ import annotations

FAMILIES = ("guitare", "saxophone", "claviers", "cuivres", "basse", "batterie", "autre")

# (pattern searched in the lowercased annotation, family). The FIRST pattern found in the text wins,
# so "saxophone; trompette" -> saxophone, "piano / synthé" -> claviers.
_RULES = (
    ("sax", "saxophone"),
    ("guitar", "guitare"),
    ("piano", "claviers"), ("synth", "claviers"), ("orgue", "claviers"), ("clavier", "claviers"),
    ("trompette", "cuivres"), ("trombone", "cuivres"), ("bugle", "cuivres"), ("cuivre", "cuivres"),
    ("basse", "basse"),  # also covers "contrebasse" (double bass)
    ("batterie", "batterie"), ("percussion", "batterie"), ("conga", "batterie"),
)


def instrument_family(label: str) -> str:
    """'guitare électrique' -> 'guitare'; an unknown instrument -> 'autre'."""
    text = label.lower()
    hits = [(text.find(pat), fam) for pat, fam in _RULES if pat in text]
    return min(hits)[1] if hits else "autre"


def family_index(label: str) -> int:
    return FAMILIES.index(instrument_family(label))
