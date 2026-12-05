"""Modèle complet : projections + Modality Dropout + concaténation + BiGRU + 2 têtes.

    mert  (B,T,13,768) -> LayerMix -> Projection ─┐
    panns (B,T,2048)   -> Projection ─────────────┼─ concat -> BiGRU -> tête solo        (B,T)    logit
    video (B,T,38)     -> Projection ─────────────┤                  -> tête instrument  (B,T,K)  logits
    panns_ctx (B,T,21) -> Projection ─────────────┤   (contraste au morceau + voix, sans LayerNorm)
    pos   (B,T,4)      -> Projection ─────────────┘   (position dans la vidéo, sans LayerNorm)

La tête instrument n'est entraînée que sur les fenêtres de solo : elle répond à « SI c'est un solo,
quel instrument ? ». Une modalité absente (None) est remplacée par des zéros, comme au Modality Dropout.

Option `boundary_head` : 3e tête, p(frontière) par fenêtre, « un solo commence ou finit ici ». Elle
apprend à séparer deux solos qui s'enchaînent (p(solo) reste à 1 tout du long). forward renvoie alors
(solo, instrument, frontière) ; sans l'option, (solo, instrument) comme avant.
"""

from __future__ import annotations

import torch
from torch import nn

from .modality_dropout import modality_dropout
from .projection import LayerMix, Projection
from .temporal import BiGRU

INPUT_DIMS = {"mert": 768, "panns": 2048, "video": 38, "panns_ctx": 21, "pos": 4, "pid": 7}
# Déjà à l'échelle (z-scores, probabilités, positions dans [0, 1]) : pas de LayerNorm d'entrée. Pour pos
# (4 valeurs), une LayerNorm effacerait l'information en ramenant chaque fenêtre à moyenne 0, variance 1.
NO_INPUT_NORM = {"panns_ctx", "pos", "pid"}   # pid : 7 valeurs dans [0, 1]


class SoloDetector(nn.Module):
    def __init__(self, modalities, n_instruments: int, input_dims: dict | None = None, mert_layers: int = 13,
                 proj_dim: int = 64, hidden: int = 64, layers: int = 2, dropout: float = 0.3,
                 modality_p: float = 0.3, boundary_head: bool = False):
        super().__init__()
        dims = {**INPUT_DIMS, **(input_dims or {})}
        self.modalities = list(modalities)
        self.proj_dim = proj_dim
        self.modality_p = modality_p
        self.mix = LayerMix(mert_layers, dims["mert"]) if "mert" in self.modalities else None
        self.proj = nn.ModuleDict({m: Projection(dims[m], proj_dim, dropout, norm=m not in NO_INPUT_NORM)
                                   for m in self.modalities})
        self.temporal = BiGRU(proj_dim * len(self.modalities), hidden, layers, dropout)
        self.drop = nn.Dropout(dropout)
        self.solo_head = nn.Linear(self.temporal.out_dim, 1)
        self.inst_head = nn.Linear(self.temporal.out_dim, n_instruments)
        self.bound_head = nn.Linear(self.temporal.out_dim, 1) if boundary_head else None

    def forward(self, feats: dict[str, torch.Tensor | None], lengths: torch.Tensor):
        ref = next(f for f in feats.values() if f is not None)
        B, T = ref.shape[:2]
        z = []
        for m in self.modalities:
            x = feats.get(m)
            if x is None:
                z.append(ref.new_zeros(B, T, self.proj_dim, dtype=torch.float32))
                continue
            if m == "mert":
                x = self.mix(x)
            z.append(self.proj[m](x))
        z = modality_dropout(z, self.modality_p, self.training)
        h = self.drop(self.temporal(torch.cat(z, dim=-1), lengths))
        if self.bound_head is None:
            return self.solo_head(h).squeeze(-1), self.inst_head(h)
        return self.solo_head(h).squeeze(-1), self.inst_head(h), self.bound_head(h).squeeze(-1)

    def config(self) -> dict:
        """Arguments du constructeur (sauvegardés dans le checkpoint)."""
        return {
            "modalities": self.modalities, "n_instruments": self.inst_head.out_features,
            "mert_layers": self.mix.logits.numel() if self.mix is not None else 13,
            "proj_dim": self.proj_dim, "hidden": self.temporal.gru.hidden_size,
            "layers": self.temporal.gru.num_layers, "dropout": self.drop.p, "modality_p": self.modality_p,
            "input_dims": {m: self.proj[m].net[2].in_features for m in self.modalities},
            "boundary_head": self.bound_head is not None,
        }
