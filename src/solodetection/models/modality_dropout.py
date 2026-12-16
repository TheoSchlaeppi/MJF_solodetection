"""Modality Dropout applied during training.

For each crop in the batch, each modality is zeroed with probability p (at least one is always kept).
The model thus learns to do without a missing or unreliable modality (old blurry videos), and it can
be used without video, or without audio, at inference.
"""

from __future__ import annotations

import torch


def modality_dropout(feats: list[torch.Tensor], p: float, training: bool) -> list[torch.Tensor]:
    """feats: M tensors (B, T, D) -> same shapes, some modalities zeroed per crop."""
    if not training or p <= 0 or len(feats) < 2:
        return feats
    B, M = feats[0].shape[0], len(feats)
    keep = torch.rand(B, M, device=feats[0].device) >= p
    none_kept = ~keep.any(dim=1)
    if none_kept.any():  # garder une modalité tirée au hasard
        pick = torch.randint(0, M, (int(none_kept.sum()),), device=keep.device)
        keep[none_kept.nonzero(as_tuple=True)[0], pick] = True
    return [f * keep[:, j, None, None].to(f.dtype) for j, f in enumerate(feats)]
