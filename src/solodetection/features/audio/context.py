"""`panns_ctx` modality: contrast to the song + voice, computed from the PANNs probabilities already cached.

Why (error analysis of the 1st run, see README):
- The BiGRU trains on 2 min crops: it does not know the USUAL level of each instrument in the song
  ("this piano is loud, but it is loud all the time"). Here each instrument family is compared with its
  mean over the whole video: z = (p − song mean) / song std. The family that "rises most" (smoothed
  over 16 s) has a solo / non-solo AUC of 0.75 on dev.
- Singing is the best measured cue: p("Singing") has an AUC of 0.78 (inverted: no singing during a solo).
  The false positives of the 1st run were often sung passages.

21 columns per 0.5 s window, no re-extraction, no labels (no leak between folds):
    rel_<family>      7  z per family, window by window (clipped at ±5: a family almost absent from
                         the song that appears would give z = 20+)
    rel16_<family>    7  same, moving average over 16 s
    rel_max, rel16_max 2 the family that stands out most (max of the 7): it is the one with AUC 0.75;
                         a GRU computes a maximum poorly on its own
    voice_<class>     4  raw probabilities of Singing, Speech, Male singing, Female singing
    rel_singing       1  z of Singing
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
    """Per-column z-score over the whole video, clipped at ±Z_CLIP."""
    mu, sd = x.mean(axis=0), x.std(axis=0)
    return np.clip((x - mu) / np.where(sd > 1e-6, sd, 1.0), -Z_CLIP, Z_CLIP)


def audio_context(probs: np.ndarray, labels: list[str], window_s: float = 0.5) -> np.ndarray:
    """(T, 527) AudioSet probabilities of ONE whole video -> (T, 21) float32."""
    from solodetection.inference.postprocess import moving_average

    probs = np.asarray(probs, dtype=np.float64)
    idx = {l: i for i, l in enumerate(labels)}
    missing = [v for v in VOICE if v not in idx]
    if missing:
        raise ValueError(f"AudioSet classes missing from the PANNs labels: {missing}")
    rel = _zscore(audio_family_probs(probs, labels))
    rel16 = moving_average(rel, max(1, int(round(SMOOTH_S / window_s))))
    voice = probs[:, [idx[v] for v in VOICE]]
    rel_singing = _zscore(probs[:, [idx["Singing"]]])
    mx = np.stack([rel.max(axis=1), rel16.max(axis=1)], axis=1)
    return np.concatenate([rel, rel16, mx, voice, rel_singing], axis=1).astype(np.float32)
