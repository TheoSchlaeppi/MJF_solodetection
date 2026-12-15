"""Juge de solos : noter des solos ENTIERS avec la sortie du BiGRU + les features d'avant le BiGRU.

Le BiGRU repère bien les passages solo (AP 0,86), mais le découpage en solos perd des points : solos courts
jetés, solos enchaînés fusionnés, bornes floues. Ici, en trois temps :
  1. candidates : beaucoup de solos possibles, issus de décodages variés (règles à plusieurs réglages, semi-HMM,
     découpes aux changements d'instrument). Un même solo proposé par beaucoup de décodages reçoit plus de « voix ».
  2. segment_features : une vingtaine de valeurs par candidat (probabilités du BiGRU dedans et autour, pentes aux
     bords, stabilité de l'instrument, contrastes MERT / PANNs / vidéo entre l'intérieur et les alentours).
  3. select : XGBoost (scripts/eval_xgboost.py) prédit le recouvrement de chaque candidat avec un vrai solo ; on garde l'ensemble de
     candidats sans chevauchement dont la somme (note - seuil) est maximale (programmation dynamique exacte).
     Si « deux solos enchaînés » vaut plus que « un long solo », la découpe gagne.
Tout est appris sur des prédictions HORS FOLD (val_preds.npz) : aucune vidéo n'est notée par un modèle qui l'a vue.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from solodetection.evaluation.metrics import iou
from solodetection.inference.postprocess import DecodeParams, Segment, _redundant, decode

# classes AudioSet de PANNs utiles pour juger un solo (indices dans les 527 classes de Cnn14)
PANNS_CLASSES = {"speech": 0, "singing": 27, "music": 137, "guitar": 140, "electric_guitar": 141,
                 "saxophone": 197, "piano": 153, "keyboard": 152, "drum_kit": 162, "bass_guitar": 142,
                 "trumpet": 187, "applause": 67, "organ": 155, "synth": 158}
VIDEO_KEEP = ("main_area", "main_dominance", "cut_in_window", "zoom_rate", "main_id_stable", "main_wrist_speed",
              "motion_share_top", "main_person_has_inst")

# réglages des règles qui produisent les candidats : larges exprès (solos courts, seuils bas, découpes)
CANDIDATE_GRID = {
    "threshold": (0.3, 0.45, 0.6, 0.75),
    "smooth_s": (1.0, 4.0, 8.0),
    "min_solo_s": (4.0, 10.0, 20.0),
    "min_gap_s": (1.0, 4.0, 10.0),
    "inst_smooth_s": (5.0,),
    "low": (None, 0.25),
    "min_part_s": (None, 6.0),
}
DEDUP_IOU = 0.9   # deux candidats plus proches que ça : un seul gardé (avec les voix des deux)
OVERLAP_TOL_S = 1.0   # chevauchement toléré entre deux solos gardés (coupé au milieu ensuite)


@dataclass
class Candidate:
    start: int          # première fenêtre
    end: int            # fenêtre après la dernière
    votes: int = 1      # nombre de décodages qui l'ont proposé
    from_hmm: bool = False


def candidate_params() -> list[DecodeParams]:
    keys = list(CANDIDATE_GRID)
    out = [DecodeParams(**dict(zip(keys, v))) for v in itertools.product(*CANDIDATE_GRID.values())]
    return [P for P in out if not _redundant(P)]


def candidates(p_solo: np.ndarray, p_inst: np.ndarray, window_s: float, extra: list[list[Segment]] = (),
               params: list[DecodeParams] | None = None, pairs: bool = False,
               points: list[int] = ()) -> list[Candidate]:
    """Union dédoublonnée des solos proposés par les règles (grille large) et par `extra` (ex. semi-HMM).
    pairs=True : en plus, toutes les combinaisons (début, fin) des bornes proposées (et des changements
    d'instrument), pour que le juge puisse choisir les bonnes bornes même si aucun décodage ne les a réunies.
    points : bornes possibles en plus (fenêtres), ex. pics de nouveauté audio."""
    T = len(p_solo)
    proposals: list[tuple[int, int, bool]] = []
    for P in params if params is not None else candidate_params():
        proposals += [(*_to_windows(s, window_s, T), False) for s in decode(p_solo, p_inst, window_s, P)]
    for segs in extra:
        proposals += [(*_to_windows(s, window_s, T), True) for s in segs]
    out: list[Candidate] = []
    for a, b, hmm in sorted(proposals):
        if b <= a:
            continue
        for c in out:
            if iou((a, b), (c.start, c.end)) >= DEDUP_IOU:
                c.votes += 1
                c.from_hmm |= hmm
                break
        else:
            out.append(Candidate(a, b, 1, hmm))
    if pairs:
        out += pair_candidates(p_solo, p_inst, window_s, proposals, out, points)
    return out


PAIR_MIN_S, PAIR_MAX_S, PAIR_MIN_P = 4.0, 600.0, 0.15
MERGE_S = 1.5   # bornes plus proches que ça : regroupées


def _cluster(points: list[int], gap: int) -> list[int]:
    out: list[int] = []
    for p in sorted(set(points)):
        if out and p - out[-1] <= gap:
            continue
        out.append(p)
    return out


def inst_changes(p_solo: np.ndarray, p_inst: np.ndarray, window_s: float, smooth_s: float = 5.0) -> list[int]:
    """Fenêtres où l'instrument dominant (lissé) change, dans les passages où p(solo) n'est pas négligeable."""
    from solodetection.inference.postprocess import moving_average

    k = max(1, int(round(smooth_s / window_s)))
    arg = moving_average(p_inst, k).argmax(1)
    return [t for t in np.flatnonzero(arg[1:] != arg[:-1]) + 1 if p_solo[max(0, t - k):t + k].mean() > PAIR_MIN_P]


def pair_candidates(p_solo, p_inst, window_s, proposals, existing, points=()) -> list[Candidate]:
    """Toutes les paires (début, fin) parmi les bornes proposées, filtrées par durée et p(solo) moyenne."""
    gap = max(1, int(round(MERGE_S / window_s)))
    cuts = inst_changes(p_solo, p_inst, window_s) + [int(x) for x in points]
    starts = _cluster([a for a, b, _ in proposals] + cuts, gap)
    ends = _cluster([b for a, b, _ in proposals] + cuts, gap)
    lo, hi = int(PAIR_MIN_S / window_s), int(PAIR_MAX_S / window_s)
    csum = np.concatenate([[0.0], np.cumsum(p_solo)])
    out = []
    for a in starts:
        for b in ends:
            if not lo <= b - a <= hi or (csum[b] - csum[a]) / (b - a) < PAIR_MIN_P:
                continue
            if any(iou((a, b), (c.start, c.end)) >= DEDUP_IOU for c in existing):
                continue
            out.append(Candidate(a, b, 0, False))
    return out


def _to_windows(s: Segment, window_s: float, T: int) -> tuple[int, int]:
    return max(0, int(round(s.start_s / window_s))), min(T, int(round(s.end_s / window_s)))


def _mean(x: np.ndarray, a: int, b: int) -> np.ndarray | float:
    a, b = max(0, a), min(len(x), b)
    return x[a:b].mean(0) if b > a else (np.zeros(x.shape[1:]) if x.ndim > 1 else 0.0)


def _cos_dist(u: np.ndarray, v: np.ndarray) -> float:
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return float(1 - u @ v / n) if n > 0 else 0.0


NOVELTY_HALF = 16      # demi-noyau de Foote en fenêtres (8 s) : meilleur compromis mesuré (91 % des solos atteignables)
NOVELTY_PEAK = 0.5     # pics de nouveauté normalisée au-dessus de ça : bornes candidates


def audio_novelty(raw: dict, T: int) -> np.ndarray:
    """Nouveauté audio de Foote normalisée (T + 1,), une valeur par frontière de fenêtre."""
    from solodetection.inference.novelty import foote_novelty, normalize_novelty, novelty_features

    nov = normalize_novelty(foote_novelty(novelty_features(raw, "audio"), NOVELTY_HALF))
    return np.pad(nov[:T + 1], (0, max(0, T + 1 - len(nov))), mode="edge")


def novelty_points(nov: np.ndarray, thr: float = NOVELTY_PEAK) -> list[int]:
    """Maxima locaux de la nouveauté au-dessus de thr (fenêtres)."""
    return [t for t in range(1, len(nov) - 1) if nov[t] >= thr and nov[t] >= nov[t - 1] and nov[t] >= nov[t + 1]]


def video_context(raw: dict, video_names: list[str]) -> dict:
    """Prépare une fois par vidéo ce dont segment_features a besoin dans les features d'avant le BiGRU."""
    ctx = {}
    if "mert" in raw:
        m = raw["mert"].mean(1) if raw["mert"].ndim == 3 else raw["mert"]   # moyenne des couches
        m = (m - m.mean(0)) / (m.std(0) + 1e-6)                             # centré-réduit sur la vidéo
        ctx["mert"] = m
    if "panns_probs" in raw:
        ctx["panns"] = raw["panns_probs"][:, list(PANNS_CLASSES.values())]
    if "video_raw" in raw:
        idx = [video_names.index(n) for n in VIDEO_KEEP if n in video_names]
        ctx["video"] = np.nan_to_num(raw["video_raw"][:, idx].astype(np.float64))
        ctx["video_keys"] = [video_names[i] for i in idx]
    return ctx


def segment_features(c: Candidate, p_solo: np.ndarray, p_inst: np.ndarray, window_s: float,
                     ctx: dict | None = None) -> dict[str, float]:
    """Valeurs qui décrivent un solo candidat (dict nom -> valeur, toujours les mêmes clés pour un même ctx)."""
    T, a, b = len(p_solo), c.start, c.end
    w = lambda s: max(1, int(round(s / window_s)))  # noqa: E731
    inside = p_solo[a:b]
    k3, k10 = w(3.0), w(10.0)
    before, after = _mean(p_solo, a - k10, a), _mean(p_solo, b, b + k10)
    inst = p_inst[a:b]
    fam = inst.mean(0)
    arg = inst.argmax(1)
    f = {
        "duree_s": (b - a) * window_s,
        "log_duree": float(np.log((b - a) * window_s)),
        "votes": float(c.votes),
        "from_hmm": float(c.from_hmm),
        "debut_s": a * window_s,
        "debut_rel": a / T,
        "fin_rel": b / T,
        "p_moy": float(inside.mean()),
        "p_min": float(inside.min()),
        "p_max": float(inside.max()),
        "p_std": float(inside.std()),
        "p_q10": float(np.quantile(inside, 0.1)),
        "p_avant": float(before),
        "p_apres": float(after),
        "contraste": float(inside.mean() - max(before, after)),
        "pente_debut": float(_mean(p_solo, a, a + k3) - _mean(p_solo, a - k3, a)),
        "pente_fin": float(_mean(p_solo, b - k3, b) - _mean(p_solo, b, b + k3)),
        "inst_conf": float(fam.max()),
        "inst_marge": float(np.sort(fam)[-1] - np.sort(fam)[-2]),
        "inst_stable": float(np.mean(arg == fam.argmax())),
        "inst_changes": float(np.sum(arg[1:] != arg[:-1]) / max(1, b - a) * 60 / window_s),
        "inst_moitie_diff": float(np.abs(_mean(p_inst, a, (a + b) // 2) - _mean(p_inst, (a + b) // 2, b)).sum()),
        "inst_bord_diff": float(np.abs(_mean(p_inst, a, a + k10) - _mean(p_inst, a - k10, a)).sum()
                                + np.abs(_mean(p_inst, b - k10, b) - _mean(p_inst, b, b + k10)).sum()),
    }
    if ctx:
        k15 = w(15.0)
        if "novelty" in ctx:   # nouveauté audio aux bornes (max à ±1 s) : une vraie frontière y fait un pic
            nov, k1 = ctx["novelty"], w(1.0)
            f["nov_debut"] = float(nov[max(0, a - k1):a + k1 + 1].max())
            f["nov_fin"] = float(nov[max(0, b - k1):b + k1 + 1].max())
            f["nov_interieur"] = float(nov[a + k3:max(a + k3 + 1, b - k3)].max())
        if "mert" in ctx:
            m = ctx["mert"]
            mi = _mean(m, a, b)
            f["mert_contraste"] = max(_cos_dist(mi, _mean(m, a - k15, a)), _cos_dist(mi, _mean(m, b, b + k15)))
            f["mert_moities"] = _cos_dist(_mean(m, a, (a + b) // 2), _mean(m, (a + b) // 2, b))
            f["mert_bord_debut"] = _cos_dist(_mean(m, a, a + k10), _mean(m, a - k10, a))
            f["mert_bord_fin"] = _cos_dist(_mean(m, b - k10, b), _mean(m, b, b + k10))
        if "panns" in ctx:
            pi, po = _mean(ctx["panns"], a, b), (_mean(ctx["panns"], a - k15, a) + _mean(ctx["panns"], b, b + k15)) / 2
            for j, name in enumerate(PANNS_CLASSES):
                f[f"panns_{name}"] = float(pi[j])
                f[f"panns_{name}_diff"] = float(pi[j] - po[j])
        if "video" in ctx:
            vi = _mean(ctx["video"], a, b)
            vo = (_mean(ctx["video"], a - k15, a) + _mean(ctx["video"], b, b + k15)) / 2
            for j, name in enumerate(ctx["video_keys"]):
                f[f"video_{name}"] = float(vi[j])
                f[f"video_{name}_diff"] = float(vi[j] - vo[j])
    return f


def best_iou(c: Candidate, gt: list[tuple], window_s: float) -> float:
    """Recouvrement (IoU) avec le solo annoté le plus proche : la cible du juge. Une moitié de solo vaut ~0,5,
    le solo entier ~1 : la sélection (somme de note - seuil) préfère donc le solo entier à ses deux moitiés,
    ce qu'une étiquette « IoU >= 0,5 » ne permettait pas (les deux moitiés y étaient des positifs)."""
    seg = (c.start * window_s, c.end * window_s)
    return max((iou(seg, g[:2]) for g in gt), default=0.0)


def label(c: Candidate, gt: list[tuple], window_s: float, min_iou: float = 0.5) -> int:
    """1 si le candidat serait compté comme un solo trouvé (même critère que l'évaluation : IoU >= 0,5)."""
    seg = (c.start * window_s, c.end * window_s)
    return int(any(iou(seg, g[:2]) >= min_iou for g in gt))


def select(cands: list[Candidate], scores: np.ndarray, threshold: float, window_s: float,
           overlap_tol_s: float = OVERLAP_TOL_S) -> list[int]:
    """Indices des candidats gardés : ensemble sans chevauchement (au-delà de overlap_tol_s) qui maximise
    la somme (note - seuil). Programmation dynamique sur les intervalles triés par fin."""
    tol = int(round(overlap_tol_s / window_s))
    idx = [i for i in range(len(cands)) if scores[i] > threshold]
    idx.sort(key=lambda i: (cands[i].end, cands[i].start))
    ends = [cands[i].end for i in idx]
    best = [0.0] * (len(idx) + 1)       # best[k] : meilleur total avec les k premiers intervalles
    take = [False] * (len(idx) + 1)
    prev = [0] * (len(idx) + 1)
    for k, i in enumerate(idx, 1):
        # dernier intervalle compatible : fin <= début + tolérance
        p = int(np.searchsorted(ends, cands[i].start + tol, side="right"))
        p = min(p, k - 1)
        gain = best[p] + scores[i] - threshold
        if gain > best[k - 1]:
            best[k], take[k], prev[k] = gain, True, p
        else:
            best[k], prev[k] = best[k - 1], k - 1
    out, k = [], len(idx)
    while k > 0:
        if take[k]:
            out.append(idx[k - 1])
        k = prev[k]
    return sorted(out, key=lambda i: cands[i].start)


def to_segments(cands: list[Candidate], keep: list[int], scores: np.ndarray, p_inst: np.ndarray,
                window_s: float) -> list[Segment]:
    """Candidats gardés -> Segments (instrument = moyenne de p_inst du BiGRU), chevauchements coupés au milieu."""
    spans = [[cands[i].start, cands[i].end] for i in keep]
    for s, t in zip(spans, spans[1:]):
        if t[0] < s[1]:
            mid = (t[0] + s[1]) // 2
            s[1], t[0] = mid, mid
    out = []
    for (a, b), i in zip(spans, keep):
        if b <= a:
            continue
        fam = p_inst[a:b].mean(0)
        out.append(Segment(a * window_s, b * window_s, int(fam.argmax()), float(scores[i]), fam.tolist()))
    return out
