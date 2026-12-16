"""Per-window probabilities -> list of solos (start, end, instrument).

1. smooth p(solo) (moving average over `smooth_s`) then threshold with hysteresis: a zone extends as long
   as p(solo) >= `low`, and is kept only if it reaches `threshold` at least once. The edges of a solo
   (p ~ 0.4) are thus recovered without keeping bumps that never go high. `low` = None: single threshold
   (low = threshold);
2. fill gaps < `min_gap_s`, remove zones < `min_solo_s`;
3. split each zone where the instrument changes: two solos often follow each other without a pause
   (sax then guitar), and a single "solo" zone then contains several. p(instrument) is smoothed over
   `inst_smooth_s`, the most likely instrument is taken per window, and parts < `min_part_s` are merged
   with their neighbour (None: min_part_s = min_solo_s). Kept separate from `min_solo_s`: a 15 s sax solo
   in the middle of a zone must not be absorbed just because isolated 15 s zones are often false positives;
4. instrument of a solo = mean of p(instrument) over the segment, weighted by p(solo).

Parameters are chosen on validation (`tune_params`), never on test.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class DecodeParams:
    threshold: float = 0.5
    smooth_s: float = 2.0
    min_solo_s: float = 8.0
    min_gap_s: float = 4.0
    inst_smooth_s: float = 10.0
    low: float | None = None          # seuil bas de l'hystérésis (None = threshold)
    min_part_s: float | None = None   # durée min. d'un morceau d'instrument (None = min_solo_s)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Segment:
    start_s: float
    end_s: float
    family: int                 # indice dans FAMILIES
    confidence: float           # p(solo) moyenne sur le segment
    family_probs: list[float]   # p(instrument) moyenne sur le segment


def moving_average(x: np.ndarray, size: int) -> np.ndarray:
    """Centred moving average along axis 0 (window truncated at the edges).

    An even size is rounded up to the next odd one: otherwise the average is not centred and shifts
    every start and end by half a window.
    """
    x = np.asarray(x, dtype=np.float64)
    size = size + 1 - size % 2
    if size <= 1 or len(x) == 0:
        return x.copy()
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])
    T = len(x)
    lo = np.clip(np.arange(T) - size // 2, 0, T)
    hi = np.clip(np.arange(T) - size // 2 + size, 0, T)
    return (c[hi] - c[lo]) / (hi - lo).reshape((-1,) + (1,) * (x.ndim - 1))


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Ranges [a, b) where mask is true."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _label_runs(labels: np.ndarray) -> list[list[int]]:
    """Ranges [a, b, label] of identical consecutive values."""
    out, a = [], 0
    for t in range(1, len(labels) + 1):
        if t == len(labels) or labels[t] != labels[a]:
            out.append([a, t, int(labels[a])])
            a = t
    return out


def _merge_short(parts: list[list[int]], min_len: int) -> list[list[int]]:
    """Merges ranges that are too short into their longest neighbour, then neighbours with the same label."""
    parts = [p[:] for p in parts]
    while len(parts) > 1:
        lens = [b - a for a, b, _ in parts]
        k = int(np.argmin(lens))
        if lens[k] >= min_len:
            break
        if k == 0:
            j = 1
        elif k == len(parts) - 1:
            j = k - 1
        else:
            j = k - 1 if lens[k - 1] >= lens[k + 1] else k + 1
        a, b = min(parts[k][0], parts[j][0]), max(parts[k][1], parts[j][1])
        parts[min(k, j)] = [a, b, parts[j][2]]
        del parts[max(k, j)]
        merged = [parts[0]]
        for p in parts[1:]:
            if p[2] == merged[-1][2]:
                merged[-1][1] = p[1]
            else:
                merged.append(p)
        parts = merged
    return parts


def decode(p_solo: np.ndarray, p_inst: np.ndarray, window_s: float = 0.5,
           params: DecodeParams | None = None) -> list[Segment]:
    """p_solo (T,), p_inst (T, K) -> detected solos, sorted by start."""
    P = params or DecodeParams()
    w = lambda s: max(1, int(round(s / window_s)))  # noqa: E731  secondes -> fenêtres
    sm = moving_average(p_solo, w(P.smooth_s))
    low = P.threshold if P.low is None else min(P.low, P.threshold)
    active = sm >= low
    for a, b in runs(active):            # hystérésis : la zone doit toucher le seuil haut
        if sm[a:b].max() < P.threshold:
            active[a:b] = False

    # Combler les trous courts entre deux zones, puis retirer les zones courtes.
    zones = runs(active)
    for (a0, b0), (a1, _) in zip(zones, zones[1:]):
        if a1 - b0 < w(P.min_gap_s):
            active[b0:a1] = True
    zones = [(a, b) for a, b in runs(active) if b - a >= w(P.min_solo_s)]

    inst_smooth = moving_average(p_inst, w(P.inst_smooth_s))
    segs: list[Segment] = []
    for a, b in zones:
        min_part = P.min_solo_s if P.min_part_s is None else P.min_part_s
        parts = _merge_short(_label_runs(inst_smooth[a:b].argmax(axis=1)), w(min_part))
        for pa, pb, _ in parts:
            sl = slice(a + pa, a + pb)
            wts = np.asarray(p_solo[sl], np.float64) + 1e-6
            probs = (p_inst[sl] * wts[:, None]).sum(0) / wts.sum()
            segs.append(Segment((a + pa) * window_s, (a + pb) * window_s, int(probs.argmax()),
                                float(np.mean(p_solo[sl])), probs.round(4).tolist()))
    return segs


# Le premier run (5 folds) choisissait min_solo_s = 15 et min_gap_s = 10, les maximums d'alors :
# la grille va maintenant au-delà. Attention, min_solo_s élevé supprime aussi les vrais solos courts.
DEFAULT_GRID = {
    "threshold": (0.3, 0.4, 0.5, 0.6, 0.7),
    "smooth_s": (1.0, 4.0, 8.0),
    "min_solo_s": (4.0, 8.0, 15.0, 22.0, 30.0),
    "min_gap_s": (2.0, 5.0, 10.0, 15.0, 20.0),
    "inst_smooth_s": (5.0, 15.0),
    "low": (None, 0.2, 0.3, 0.4),       # combinaisons low >= threshold sautées (= seuil unique)
    "min_part_s": (None, 4.0, 8.0, 15.0),  # combinaisons min_part_s >= min_solo_s sautées
}


def _redundant(P: DecodeParams) -> bool:
    """Combination equivalent to another one already tested (low or min_part_s without effect)."""
    return ((P.low is not None and P.low >= P.threshold)
            or (P.min_part_s is not None and P.min_part_s >= P.min_solo_s))


def tune_params(preds: list[tuple[np.ndarray, np.ndarray, list]], window_s: float = 0.5,
                grid: dict | None = None, iou: float = 0.5) -> tuple[DecodeParams, dict]:
    """Grid search for the parameters that maximize the per-segment F1 (instrument included)
    on VALIDATION videos. preds: [(p_solo, p_inst, annotated segments)].

    Criterion: F1 of the segments found with the right instrument, then segment F1 to break ties.
    """
    from solodetection.evaluation.metrics import aggregate_segments, match_segments

    grid = {**DEFAULT_GRID, **(grid or {})}
    best, best_key, best_scores = DecodeParams(), (-1.0, -1.0), {}
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        P = DecodeParams(**dict(zip(keys, values)))
        if _redundant(P):
            continue
        stats = [match_segments(decode(ps, pi, window_s, P), gt, iou) for ps, pi, gt in preds]
        sc = aggregate_segments(stats)
        key = (sc["f1_inst"], sc["f1"])
        if key > best_key:
            best, best_key, best_scores = P, key, sc
    return best, best_scores
