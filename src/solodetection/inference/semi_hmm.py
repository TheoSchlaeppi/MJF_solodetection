"""Décodage par semi-HMM : le meilleur découpage du morceau ENTIER en « pas de solo » / « solo de <famille> ».

Alternative aux règles de `postprocess.decode` (lissage, seuil, trous comblés, coupe au changement
d'instrument), à partir des mêmes p(solo) et p(instrument), sans réentraîner le réseau.

États : 0 = pas de solo, 1..K = solo de la famille k-1. Score d'un découpage = somme de :
- émissions, par pas de `step_s` : log(1 - p_solo) hors solo, log p_solo + inst_weight × log p_inst[k] en solo,
  le tout × `evidence`. Les fenêtres voisines se ressemblent beaucoup (elles ne sont pas des preuves
  indépendantes) : sans ce facteur < 1, les probabilités écraseraient durées et transitions ;
- durées des solos : log-normale apprise sur les annotations (c'est le « semi » : un HMM simple ne sait
  représenter que des durées géométriques, donc favorise les solos très courts). Hors solo : géométrique ;
- transitions apprises : un solo est suivi soit d'une pause, soit directement d'un autre solo (y compris
  de la même famille : deux guitaristes) ;
- `solo_cost` par solo, pour régler le compromis précision / rappel ;
- optionnel, `chain_bonus` : bonus sur la transition « solo -> solo enchaîné » à chaque frontière, en pratique la
  nouveauté de Foote (`novelty.py`) × un poids : couper deux solos collés là où le son ou l'image changent.
Viterbi trouve le découpage de score maximal, en O(T × durée max × K).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from solodetection.inference.postprocess import Segment

EPS = 1e-4
PARAMS_FILE = "semihmm_params.json"   # dans le dossier du run : réglages + SoloPrior


@dataclass
class SemiHMMParams:
    """Réglages choisis sur la validation."""
    evidence: float = 0.2      # poids des probabilités du réseau face aux durées et transitions
    bias: float = 0.0          # ajouté au logit de p(solo) : > 0 = plus de solos
    inst_weight: float = 1.0   # poids de l'instrument dans les émissions
    solo_cost: float = 0.0     # pénalité par solo prédit

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SoloPrior:
    """Statistiques des annotations (train uniquement)."""
    log_mean: float            # durée des solos : moyenne et écart-type de log(secondes)
    log_std: float
    rate_per_s: float          # débuts de solo par seconde passée hors solo
    chain: float               # P(un solo est suivi directement d'un autre)
    family: np.ndarray         # (K,) P(famille) d'un solo qui suit une pause
    follow: np.ndarray         # (K, K) P(famille suivante | famille), solos enchaînés


def fit_prior(videos: list[tuple[list[tuple[float, float, int]], float]], n_families: int,
              chain_gap_s: float = 3.0, smoothing: float = 1.0) -> SoloPrior:
    """videos : [(solos annotés (début, fin, famille), durée de la vidéo en s)].

    Peu de solos s'enchaînent : `follow` est lissé vers la fréquence globale des familles.
    """
    durations, n_chain, n_solos, idle = [], 0, 0, 0.0
    fam, pairs = np.zeros(n_families), np.zeros((n_families, n_families))
    for solos, total_s in videos:
        solos = sorted(solos)
        covered, end = 0.0, 0.0
        for i, (a, b, k) in enumerate(solos):
            durations.append(max(b - a, 1.0))
            fam[k] += 1
            covered += max(0.0, b - max(a, end))
            end = max(end, b)
            if i and a - solos[i - 1][1] <= chain_gap_s:
                n_chain += 1
                pairs[solos[i - 1][2], k] += 1
        n_solos += len(solos)
        idle += max(0.0, total_s - covered)
    if not durations:
        raise ValueError("fit_prior : aucun solo annoté")
    logs = np.log(durations)
    family = (fam + smoothing) / (fam + smoothing).sum()
    follow = pairs + n_families * smoothing * family
    return SoloPrior(float(logs.mean()), float(max(logs.std(), 0.1)),
                     float((n_solos - n_chain + 1) / (idle + 1.0)), float((n_chain + 1) / (n_solos + 2)),
                     family, follow / follow.sum(1, keepdims=True))


def save_semi_hmm(path: Path, params: SemiHMMParams, prior: SoloPrior) -> None:
    d = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(prior).items()}
    Path(path).write_text(json.dumps({"params": params.to_dict(), "prior": d}, indent=2), encoding="utf-8")


def load_semi_hmm(path: Path) -> tuple[SemiHMMParams, SoloPrior]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    prior = {k: np.array(v) if isinstance(v, list) else v for k, v in d["prior"].items()}
    return SemiHMMParams(**d["params"]), SoloPrior(**prior)


def _pool(x: np.ndarray, size: int) -> np.ndarray:
    """Moyenne par blocs de `size` fenêtres (dernier bloc éventuellement plus court)."""
    starts = np.arange(0, len(x), size)
    n = np.diff(np.append(starts, len(x)))
    return np.add.reduceat(x, starts, axis=0) / n.reshape((-1,) + (1,) * (x.ndim - 1))


def emissions(p_solo: np.ndarray, p_inst: np.ndarray, P: SemiHMMParams) -> tuple[np.ndarray, np.ndarray]:
    """-> log-scores (T,) hors solo et (T, K) en solo."""
    p = np.clip(np.asarray(p_solo, np.float64), EPS, 1 - EPS)
    z = np.log(p) - np.log1p(-p) + P.bias
    inst = np.log(np.clip(np.asarray(p_inst, np.float64), EPS, 1.0))
    return -P.evidence * np.logaddexp(0, z), P.evidence * (-np.logaddexp(0, -z)[:, None] + P.inst_weight * inst)


def viterbi(e0: np.ndarray, e1: np.ndarray, prior: SoloPrior, step_s: float = 1.0, solo_cost: float = 0.0,
            max_solo_s: float = 600.0, chain_bonus: np.ndarray | None = None) -> list[tuple[int, int, int]]:
    """Découpage optimal -> solos [(début, fin, famille)] en pas, fin exclue.

    chain_bonus (T + 1,) : ajouté au score quand un solo en suit un autre directement à la frontière t."""
    T, K = e1.shape
    if chain_bonus is not None and len(chain_bonus) != T + 1:
        raise ValueError(f"chain_bonus : {len(chain_bonus)} valeurs, il en faut T + 1 = {T + 1}")
    D = min(T, max(1, int(round(max_solo_s / step_s))))
    x = np.log(np.arange(1, D + 1) * step_s)
    # Densité log-normale × pas = probabilité de chaque durée discrète.
    dur = (-0.5 * ((x - prior.log_mean) / prior.log_std) ** 2 - x
           + np.log(step_s / (prior.log_std * np.sqrt(2 * np.pi))) - solo_cost)[:, None]
    h = min(prior.rate_per_s * step_s, 0.5)
    stay, enter = np.log1p(-h), np.log(h) + np.log(prior.family)
    leave, follow = np.log1p(-prior.chain), np.log(prior.chain) + np.log(prior.follow)

    C = np.concatenate([np.zeros((1, K)), np.cumsum(e1, axis=0)])
    none = np.full(T + 1, -np.inf)            # meilleur score de [0, t) finissant hors solo
    solo = np.full((T + 1, K), -np.inf)       # ... par un solo k qui finit exactement en t
    none_from = np.full(T + 1, -1)            # -1 = déjà hors solo, sinon famille du solo quitté
    solo_len = np.zeros((T + 1, K), np.int64)
    start_from = np.full((T + 1, K), -1)      # d'où vient un solo k qui commence en t (même code)
    open_ = np.full((T + 1, K), -np.inf)      # score d'un solo k qui commence en t, moins C[t]
    none[0] = 0.0
    for t in range(T + 1):
        if t:
            d = min(t, D)
            cand = open_[t - d: t][::-1] + dur[:d]      # ligne i = durée i + 1
            best = cand.argmax(axis=0)
            solo[t] = cand[best, np.arange(K)] + C[t]
            solo_len[t] = best + 1
            j = int(solo[t - 1].argmax())
            a, b = none[t - 1] + stay, solo[t - 1, j] + leave
            none[t], none_from[t] = (a, -1) if a >= b else (b, j)
            none[t] += e0[t - 1]
        via = solo[t][:, None] + follow + (0.0 if chain_bonus is None else chain_bonus[t])
        j = via.argmax(axis=0)
        chained, fresh = via[j, np.arange(K)], none[t] + enter
        start_from[t] = np.where(chained > fresh, j, -1)
        open_[t] = np.maximum(chained, fresh) - C[t]

    out, t = [], T
    k = int(solo[T].argmax())
    state = k if solo[T, k] > none[T] else -1
    while t > 0:
        if state < 0:
            state, t = int(none_from[t]), t - 1
        else:
            s = t - int(solo_len[t, state])
            out.append((s, t, state))
            t, state = s, int(start_from[s, state])
    return out[::-1]


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Coupe ou complète (par des 0) à n valeurs : les features peuvent avoir un pas de plus ou de moins que p_solo."""
    x = np.asarray(x, np.float64)[:n]
    return np.pad(x, (0, n - len(x)))


def decode_semi_hmm(p_solo: np.ndarray, p_inst: np.ndarray, prior: SoloPrior, params: SemiHMMParams | None = None,
                    window_s: float = 0.5, step_s: float = 1.0, novelty: np.ndarray | None = None,
                    novelty_weight: float = 0.0) -> list[Segment]:
    """p_solo (T,), p_inst (T, K) -> solos détectés, triés par début (même sortie que postprocess.decode).

    novelty : nouveauté normalisée sur la grille des pas (`novelty.chain_bonus`, T_pas + 1 valeurs) ; le bonus
    d'enchaînement vaut novelty_weight × novelty. novelty_weight = 0 : décodage inchangé."""
    P = params or SemiHMMParams()
    T = len(p_solo)
    if T == 0:
        return []
    size = max(1, int(round(step_s / window_s)))
    e0, e1 = emissions(_pool(np.asarray(p_solo, np.float64), size), _pool(np.asarray(p_inst, np.float64), size), P)
    bonus = None
    if novelty is not None and novelty_weight:
        bonus = novelty_weight * fit_length(novelty, len(e0) + 1)
    segs = []
    for a, b, k in viterbi(e0, e1, prior, size * window_s, P.solo_cost, chain_bonus=bonus):
        sl = slice(a * size, min(b * size, T))
        w = np.asarray(p_solo[sl], np.float64) + 1e-6
        probs = (p_inst[sl] * w[:, None]).sum(0) / w.sum()
        segs.append(Segment(sl.start * window_s, sl.stop * window_s, k, float(np.mean(p_solo[sl])),
                            probs.round(4).tolist()))
    return segs
