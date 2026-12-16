"""Modèle complet : projections + Modality Dropout + concaténation + BiGRU (ou TCN) + 2 têtes.

    mert  (B,T,13,768) -> LayerMix -> Projection ─┐
    panns (B,T,2048)   -> Projection ─────────────┼─ concat -> BiGRU -> tête solo        (B,T)    logit
    video (B,T,38)     -> Projection ─────────────┤                  -> tête instrument  (B,T,K)  logits
    panns_ctx (B,T,21) -> Projection ─────────────┤   (contraste au morceau + voix, sans LayerNorm)
    pos   (B,T,4)      -> Projection ─────────────┘   (position dans la vidéo, sans LayerNorm)

La tête instrument n'est entraînée que sur les fenêtres de solo : elle répond à « SI c'est un solo,
quel instrument ? ». Une modalité absente (None) est remplacée par des zéros, comme au Modality Dropout.
Le modèle temporel est choisi par `temporal` ("bigru" par défaut, "tcn" : voir models/temporal.py).
"""

from __future__ import annotations

import torch
from torch import nn

from .modality_dropout import modality_dropout
from .projection import LayerMix, Projection
from .temporal import TCN_DEFAULTS, build_temporal

INPUT_DIMS = {"mert": 768, "panns": 2048, "video": 38, "panns_ctx": 21, "pos": 4}
# Déjà à l'échelle (z-scores, probabilités, positions dans [0, 1]) : pas de LayerNorm d'entrée. Pour pos
# (4 valeurs), une LayerNorm effacerait l'information en ramenant chaque fenêtre à moyenne 0, variance 1.
NO_INPUT_NORM = {"panns_ctx", "pos"}


class SoloDetector(nn.Module):
    def __init__(self, modalities, n_instruments: int, input_dims: dict | None = None, mert_layers: int = 13,
                 proj_dim: int = 64, hidden: int = 64, layers: int = 2, dropout: float = 0.3,
                 modality_p: float = 0.3, temporal: str = "bigru", tcn_channels: int | None = None,
                 tcn_kernel: int | None = None, tcn_dilations=None):
        super().__init__()
        dims = {**INPUT_DIMS, **(input_dims or {})}
        self.modalities = list(modalities)
        self.proj_dim = proj_dim
        self.modality_p = modality_p
        self.mix = LayerMix(mert_layers, dims["mert"]) if "mert" in self.modalities else None
        self.proj = nn.ModuleDict({m: Projection(dims[m], proj_dim, dropout, norm=m not in NO_INPUT_NORM)
                                   for m in self.modalities})
        self.temporal_kind = temporal
        self.tcn_cfg = {k: v for k, v in (("tcn_channels", tcn_channels), ("tcn_kernel", tcn_kernel),
                                           ("tcn_dilations", tcn_dilations)) if v is not None}
        self.tcn_cfg = {**TCN_DEFAULTS, **self.tcn_cfg} if temporal == "tcn" else {}
        self.hidden, self.layers = hidden, layers
        self.temporal = build_temporal(temporal, proj_dim * len(self.modalities), hidden, layers, dropout,
                                       self.tcn_cfg)
        self.drop = nn.Dropout(dropout)
        self.solo_head = nn.Linear(self.temporal.out_dim, 1)
        self.inst_head = nn.Linear(self.temporal.out_dim, n_instruments)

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
        return self.solo_head(h).squeeze(-1), self.inst_head(h)

    def config(self) -> dict:
        """Arguments du constructeur (sauvegardés dans le checkpoint)."""
        return {
            "modalities": self.modalities, "n_instruments": self.inst_head.out_features,
            "mert_layers": self.mix.logits.numel() if self.mix is not None else 13,
            "proj_dim": self.proj_dim, "hidden": self.hidden,
            "layers": self.layers, "dropout": self.drop.p, "modality_p": self.modality_p,
            "input_dims": {m: self.proj[m].net[2].in_features for m in self.modalities},
            "temporal": self.temporal_kind,
            **{k: list(v) if k == "tcn_dilations" else v for k, v in self.tcn_cfg.items()},
        }
