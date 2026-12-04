"""Modality Dropout appliqué pendant l'entraînement.

Pour chaque extrait du batch, chaque modalité est mise à zéro avec la probabilité p (au moins une
est toujours gardée). Le modèle apprend ainsi à se passer d'une modalité absente ou peu fiable
(vieilles vidéos floues), et on peut l'utiliser sans vidéo, ou sans audio, à l'inférence.
"""

from __future__ import annotations

import torch


def modality_dropout(feats: list[torch.Tensor], p: float, training: bool) -> list[torch.Tensor]:
    """feats : M tenseurs (B, T, D) -> mêmes formes, certaines modalités mises à zéro par extrait."""
    if not training or p <= 0 or len(feats) < 2:
        return feats
    B, M = feats[0].shape[0], len(feats)
    keep = torch.rand(B, M, device=feats[0].device) >= p
    none_kept = ~keep.any(dim=1)
    if none_kept.any():  # garder une modalité tirée au hasard
        pick = torch.randint(0, M, (int(none_kept.sum()),), device=keep.device)
        keep[none_kept.nonzero(as_tuple=True)[0], pick] = True
    return [f * keep[:, j, None, None].to(f.dtype) for j, f in enumerate(feats)]
