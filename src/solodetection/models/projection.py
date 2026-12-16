"""Projection of each modality to a low-dimensional representation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class LayerMix(nn.Module):
    """Learned weighted mean of the MERT layers: (B, T, L, D) -> (B, T, D).

    Each layer is normalized first (scales differ a lot from one layer to another);
    after training, the weights (softmax) show which layers are used.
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
    """LayerNorm -> Dropout -> Linear -> GELU: each modality brought down to `out_dim` values.

    `norm=False`: no LayerNorm, for a small vector already at the right scale (z-scores, probabilities),
    where normalizing each window would erase its absolute level.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2, norm: bool = True):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim) if norm else nn.Identity(), nn.Dropout(dropout),
                                 nn.Linear(in_dim, out_dim), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())
