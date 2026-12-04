"""Projection de chaque modalité vers une représentation de faible dimension."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class LayerMix(nn.Module):
    """Moyenne pondérée apprise des couches de MERT : (B, T, L, D) -> (B, T, D).

    Chaque couche est d'abord normalisée (échelles très différentes d'une couche à l'autre) ;
    les poids (softmax) montrent après l'entraînement quelles couches servent.
    """

    def __init__(self, n_layers: int, dim: int):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_layers))
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.layer_norm(x.float(), (self.dim,))
        return torch.einsum("btld,l->btd", x, self.logits.softmax(0))

    def weights(self) -> list[float]:
        return self.logits.softmax(0).tolist()


class Projection(nn.Module):
    """LayerNorm -> Dropout -> Linear -> GELU : chaque modalité ramenée à `out_dim` valeurs.

    `norm=False` : pas de LayerNorm, pour un petit vecteur déjà à la bonne échelle (z-scores, probabilités),
    où normaliser chaque fenêtre effacerait son niveau absolu.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2, norm: bool = True):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim) if norm else nn.Identity(), nn.Dropout(dropout),
                                 nn.Linear(in_dim, out_dim), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())
