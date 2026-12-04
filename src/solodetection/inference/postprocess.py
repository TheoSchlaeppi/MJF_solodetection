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

Avec p(frontière) (tête frontière du modèle) et `bound_threshold` non nul :
  - on cherche les pics de p(frontière) lissée >= `bound_threshold`, espacés d'au moins `bound_min_dist_s` ;
  - un trou court entre deux zones n'est PAS comblé s'il contient un pic (deux solos distincts) ;
  - chaque zone est coupée à ses pics intérieurs (à au moins `bound_min_dist_s` de ses bords), avant
    l'étape 3. Ça sépare deux solos enchaînés même sans pause et avec le même instrument.
`bound_threshold` = None : décodage identique à la version sans tête frontière.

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
    bound_threshold: float | None = None  # pic de p(frontière) pour couper (None = pas de découpe)
    bound_min_dist_s: float = 8.0         # écart min. entre deux coupes, et entre une coupe et un bord
    bound_smooth_s: float = 1.0           # lissage de p(frontière) avant la recherche des pics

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


def boundary_peaks(p_bound: np.ndarray, threshold: float, min_dist: int, smooth: int = 1) -> np.ndarray:
    """Indices des pics de p(frontière) lissée >= threshold, espacés d'au moins min_dist fenêtres
    (on garde d'abord les plus hauts). Triés par position."""
    pb = moving_average(p_bound, smooth)
    if len(pb) < 3:
        return np.zeros(0, np.int64)
    is_peak = np.zeros(len(pb), bool)
    is_peak[1:-1] = (pb[1:-1] >= pb[:-2]) & (pb[1:-1] > pb[2:])
    cand = np.flatnonzero(is_peak & (pb >= threshold))
    kept: list[int] = []
    for i in cand[np.argsort(-pb[cand], kind="stable")]:
        if all(abs(int(i) - k) >= min_dist for k in kept):
            kept.append(int(i))
    return np.array(sorted(kept), np.int64)


def decode(p_solo: np.ndarray, p_inst: np.ndarray, window_s: float = 0.5,
           params: DecodeParams | None = None, p_bound: np.ndarray | None = None) -> list[Segment]:
    """p_solo (T,), p_inst (T, K) [, p_bound (T,)] -> solos détectés, triés par début."""
    P = params or DecodeParams()
    w = lambda s: max(1, int(round(s / window_s)))  # noqa: E731  secondes -> fenêtres
    sm = moving_average(p_solo, w(P.smooth_s))
    low = P.threshold if P.low is None else min(P.low, P.threshold)
    active = sm >= low
    for a, b in runs(active):            # hystérésis : la zone doit toucher le seuil haut
        if sm[a:b].max() < P.threshold:
            active[a:b] = False

    use_bound = p_bound is not None and P.bound_threshold is not None
    peaks = (boundary_peaks(p_bound[: len(p_solo)], P.bound_threshold, w(P.bound_min_dist_s), w(P.bound_smooth_s))
             if use_bound else np.zeros(0, np.int64))

    # Combler les trous courts entre deux zones (sauf s'il y a une frontière dedans : deux solos
    # distincts), puis retirer les zones courtes.
    zones = runs(active)
    for (a0, b0), (a1, _) in zip(zones, zones[1:]):
        has_peak = bool(((peaks >= b0 - 1) & (peaks <= a1)).any())
        if a1 - b0 < w(P.min_gap_s) and not has_peak:
            active[b0:a1] = True
    zones = [(a, b) for a, b in runs(active) if b - a >= w(P.min_solo_s)]

    # Couper les zones aux frontières intérieures.
    if use_bound:
        md, cut_zones = w(P.bound_min_dist_s), []
        for a, b in zones:
            cuts = [int(c) for c in peaks if a + md <= c <= b - md]
            edges = [a] + cuts + [b]
            cut_zones += list(zip(edges[:-1], edges[1:]))
        zones = cut_zones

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


# 2e étape, seulement si les prédictions ont p(frontière) : les seuils de frontière, et les durées
# minimales re-choisies avec eux (avec des frontières fiables, on peut garder des solos plus courts).
BOUNDARY_GRID = {
    "bound_threshold": (None, 0.3, 0.4, 0.5, 0.6, 0.7),
    "bound_min_dist_s": (4.0, 8.0, 15.0),
    "min_solo_s": DEFAULT_GRID["min_solo_s"],
    "min_gap_s": DEFAULT_GRID["min_gap_s"],
    "min_part_s": DEFAULT_GRID["min_part_s"],
}


def _redundant(P: DecodeParams) -> bool:
    """Combinaison équivalente à une autre déjà testée (low, min_part_s ou bound_min_dist_s sans effet)."""
    return ((P.low is not None and P.low >= P.threshold)
            or (P.min_part_s is not None and P.min_part_s >= P.min_solo_s)
            # sans seuil de frontière, bound_min_dist_s n'a aucun effet : on ne garde que la valeur par défaut
            or (P.bound_threshold is None and P.bound_min_dist_s != DecodeParams().bound_min_dist_s))


def _search(preds: list[tuple], window_s: float, grid: dict, base: DecodeParams, iou: float):
    from solodetection.evaluation.metrics import aggregate_segments, match_segments

    best, best_key, best_scores = base, (-1.0, -1.0), {}
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        P = DecodeParams(**{**base.to_dict(), **dict(zip(keys, values))})
        if _redundant(P):
            continue
        stats = [match_segments(decode(p[0], p[1], window_s, P, p[3] if len(p) > 3 else None), p[2], iou)
                 for p in preds]
        sc = aggregate_segments(stats)
        key = (sc["f1_inst"], sc["f1"])
        if key > best_key:
            best, best_key, best_scores = P, key, sc
    return best, best_scores


def tune_params(preds: list[tuple], window_s: float = 0.5, grid: dict | None = None,
                iou: float = 0.5) -> tuple[DecodeParams, dict]:
    """Recherche sur grille des paramètres qui maximisent le F1 par segment (instrument compris)
    sur des vidéos de VALIDATION. preds : [(p_solo, p_inst, segments annotés[, p_frontière])].

    Critère : F1 des segments trouvés avec le bon instrument, puis F1 des segments à égalité.
    Étape 1 : grille habituelle (sans frontières). Étape 2, si p_frontière est fourni : seuils de
    frontière + durées minimales, les autres paramètres fixés à ceux de l'étape 1.
    """
    user = grid or {}
    stage1 = {k: v for k, v in {**DEFAULT_GRID, **user}.items() if k not in ("bound_threshold", "bound_min_dist_s")}
    best, scores = _search(preds, window_s, stage1, DecodeParams(), iou)
    if any(len(p) > 3 and p[3] is not None for p in preds):
        stage2 = {k: user.get(k, v) for k, v in BOUNDARY_GRID.items()}
        best, scores = _search(preds, window_s, stage2, best, iou)
    return best, scores
