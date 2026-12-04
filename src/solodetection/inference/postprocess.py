"""Probabilités par fenêtre -> liste de solos (début, fin, instrument).

1. lisser p(solo) (moyenne glissante de `smooth_s`) puis seuiller avec hystérésis : une zone
   s'étend tant que p(solo) >= `low`, et n'est gardée que si elle atteint `threshold` au moins une
   fois. Les bords d'un solo (p ~ 0,4) sont ainsi récupérés sans garder les bosses qui ne montent
   jamais haut. `low` = None : seuil unique (low = threshold) ;
2. combler les trous < `min_gap_s`, retirer les zones < `min_solo_s` ;
3. découper chaque zone là où l'instrument change : deux solos s'enchaînent souvent sans pause
   (sax puis guitare), une seule zone « solo » en contient alors plusieurs. On lisse p(instrument)
   sur `inst_smooth_s`, on prend l'instrument le plus probable par fenêtre et on fusionne les
   morceaux < `min_part_s` avec leur voisin (None : min_part_s = min_solo_s). Séparé de
   `min_solo_s` : un solo de sax de 15 s au milieu d'une zone ne doit pas être absorbé juste
   parce que les zones isolées de 15 s sont, elles, souvent des faux positifs ;
4. instrument d'un solo = moyenne de p(instrument) sur le segment, pondérée par p(solo).

Les paramètres sont choisis sur la validation (`tune_params`), jamais sur le test.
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
    """Moyenne glissante centrée sur l'axe 0 (fenêtre tronquée aux bords).

    Une taille paire est arrondie à l'impair supérieur : sinon la moyenne n'est pas centrée et
    décale tous les débuts et fins d'une demi-fenêtre.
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
    """Plages [a, b) où mask est vrai."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _label_runs(labels: np.ndarray) -> list[list[int]]:
    """Plages [a, b, label] de valeurs identiques consécutives."""
    out, a = [], 0
    for t in range(1, len(labels) + 1):
        if t == len(labels) or labels[t] != labels[a]:
            out.append([a, t, int(labels[a])])
            a = t
    return out


def _merge_short(parts: list[list[int]], min_len: int) -> list[list[int]]:
    """Fusionne les plages trop courtes avec leur plus long voisin, puis les voisines de même label."""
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
    """p_solo (T,), p_inst (T, K) -> solos détectés, triés par début."""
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
    """Combinaison équivalente à une autre déjà testée (low ou min_part_s sans effet)."""
    return ((P.low is not None and P.low >= P.threshold)
            or (P.min_part_s is not None and P.min_part_s >= P.min_solo_s))


def tune_params(preds: list[tuple[np.ndarray, np.ndarray, list]], window_s: float = 0.5,
                grid: dict | None = None, iou: float = 0.5) -> tuple[DecodeParams, dict]:
    """Recherche sur grille des paramètres qui maximisent le F1 par segment (instrument compris)
    sur des vidéos de VALIDATION. preds : [(p_solo, p_inst, segments annotés)].

    Critère : F1 des segments trouvés avec le bon instrument, puis F1 des segments à égalité.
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
