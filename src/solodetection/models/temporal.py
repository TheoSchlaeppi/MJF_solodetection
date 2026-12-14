"""Classifieurs séquentiels légers : BiGRU (défaut) ou TCN.

Les deux sont bidirectionnels : pour décider si l'instant t est un solo, le modèle voit le passé ET le futur
(utile car le réalisateur coupe souvent vers le soliste avec 1 à 3 s de retard).

TCN (`model.temporal: tcn`) : pile de convolutions 1D centrées et dilatées (1, 2, 4, ... par défaut jusqu'à 32),
chacune dans un bloc résiduel (LayerNorm -> convolution -> GELU -> dropout, + entrée). Avec un noyau de 3 et
les dilatations 1 à 32, chaque fenêtre voit 127 fenêtres, soit ±31,5 s autour d'elle. Pourquoi l'essayer :
c'est le modèle courant en détection d'événements sonores, il s'entraîne de façon plus stable qu'un GRU
(pas de récurrence), et la portée de son contexte est fixée d'avance au lieu d'être apprise.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

TEMPORAL = ("bigru", "tcn")
TCN_DEFAULTS = {"tcn_channels": 96, "tcn_kernel": 3, "tcn_dilations": (1, 2, 4, 8, 16, 32)}


class BiGRU(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.out_dim = 2 * hidden

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """x (B, T, D), lengths (B,) -> (B, T, 2*hidden). Le padding n'influence pas le sens arrière."""
        T = x.shape[1]
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        return out


class _TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation, padding=dilation * (kernel - 1) // 2)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, T, C)
        h = self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.drop(self.act(h))


class TCN(nn.Module):
    """Convolutions temporelles dilatées, centrées (non causales). x (B, T, D) -> (B, T, channels).

    Le padding (après `lengths`) est remis à zéro avant chaque bloc : une fenêtre valide en fin de séquence
    voit des zéros au-delà, exactement comme en fin de vidéo entière. Un extrait paddé dans un batch donne
    donc le même résultat que seul.
    """

    def __init__(self, in_dim: int, channels: int = 96, kernel: int = 3, dilations=(1, 2, 4, 8, 16, 32),
                 dropout: float = 0.3):
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("tcn_kernel doit être impair (convolution centrée)")
        self.inp = nn.Linear(in_dim, channels)
        self.blocks = nn.ModuleList(_TCNBlock(channels, kernel, int(d), dropout) for d in dilations)
        self.norm = nn.LayerNorm(channels)
        self.out_dim = channels
        self.receptive_field = 1 + (kernel - 1) * sum(int(d) for d in dilations)   # en fenêtres

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        valid = (torch.arange(T, device=x.device)[None, :] < lengths.to(x.device)[:, None]).unsqueeze(-1)
        h = self.inp(x)
        for block in self.blocks:
            h = block(h * valid)
        return self.norm(h) * valid


def build_temporal(kind: str, in_dim: int, hidden: int, layers: int, dropout: float, tcn: dict | None = None):
    if kind == "bigru":
        return BiGRU(in_dim, hidden, layers, dropout)
    if kind == "tcn":
        c = {**TCN_DEFAULTS, **(tcn or {})}
        return TCN(in_dim, int(c["tcn_channels"]), int(c["tcn_kernel"]), tuple(c["tcn_dilations"]), dropout)
    raise ValueError(f"model.temporal = {kind!r} inconnu (possibles : {TEMPORAL})")
