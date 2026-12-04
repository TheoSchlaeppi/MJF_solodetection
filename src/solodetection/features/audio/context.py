"""Modalité `panns_ctx` : contraste au morceau + voix, calculés depuis les probabilités PANNs déjà en cache.

Pourquoi (analyse des erreurs du 1er run, voir README) :
- Le BiGRU s'entraîne sur des extraits de 2 min : il ne connaît pas le niveau HABITUEL de chaque instrument
  dans le morceau (« ce piano est fort, mais il l'est tout le temps »). Ici, chaque famille d'instrument est
  comparée à sa moyenne sur la vidéo entière : z = (p − moyenne du morceau) / écart-type du morceau.
  La famille qui « monte le plus » (lissée sur 16 s) a une AUC solo / pas solo de 0,75 sur le dev.
- Le chant est le meilleur indice mesuré : p(« Singing ») a une AUC de 0,78 (inversée : pas de chant pendant
  un solo). Les faux positifs du 1er run étaient souvent des passages chantés.

21 colonnes par fenêtre de 0,5 s, sans ré-extraction, sans labels (aucune fuite entre folds) :
    rel_<famille>     7  z par famille, fenêtre par fenêtre (borné à ±5 : une famille presque absente
                         du morceau qui apparaît donnerait z = 20+)
    rel16_<famille>   7  idem, moyenne glissante sur 16 s
    rel_max, rel16_max 2 la famille qui ressort le plus (max des 7) : c'est elle qui a l'AUC de 0,75 ;
                         un GRU calcule mal un maximum seul
    voice_<classe>    4  probabilités brutes Singing, Speech, Male singing, Female singing
    rel_singing       1  z de Singing
"""

from __future__ import annotations

import numpy as np

from solodetection.baselines.zero_shot import audio_family_probs
from solodetection.data.instruments import FAMILIES

VOICE = ("Singing", "Speech", "Male singing", "Female singing")
SMOOTH_S = 16.0
Z_CLIP = 5.0
NAMES = ([f"rel_{f}" for f in FAMILIES] + [f"rel16_{f}" for f in FAMILIES] + ["rel_max", "rel16_max"]
         + [f"voice_{v.lower().replace(' ', '_')}" for v in VOICE] + ["rel_singing"])
N_FEATURES = len(NAMES)  # 21


def _zscore(x: np.ndarray) -> np.ndarray:
    """z-score par colonne, sur la vidéo entière, borné à ±Z_CLIP."""
    mu, sd = x.mean(axis=0), x.std(axis=0)
    return np.clip((x - mu) / np.where(sd > 1e-6, sd, 1.0), -Z_CLIP, Z_CLIP)


def audio_context(probs: np.ndarray, labels: list[str], window_s: float = 0.5) -> np.ndarray:
    """(T, 527) probabilités AudioSet d'UNE vidéo entière -> (T, 21) float32."""
    from solodetection.inference.postprocess import moving_average

    probs = np.asarray(probs, dtype=np.float64)
    idx = {l: i for i, l in enumerate(labels)}
    missing = [v for v in VOICE if v not in idx]
    if missing:
        raise ValueError(f"Classes AudioSet absentes des labels PANNs : {missing}")
    rel = _zscore(audio_family_probs(probs, labels))
    rel16 = moving_average(rel, max(1, int(round(SMOOTH_S / window_s))))
    voice = probs[:, [idx[v] for v in VOICE]]
    rel_singing = _zscore(probs[:, [idx["Singing"]]])
    mx = np.stack([rel.max(axis=1), rel16.max(axis=1)], axis=1)
    return np.concatenate([rel, rel16, mx, voice, rel_singing], axis=1).astype(np.float32)
