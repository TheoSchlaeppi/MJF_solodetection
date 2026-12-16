"""Labels per 0.5 s window (same grid as the features, see features/windowing.py).

- y[k] = 1 if the CENTRE of window k is inside a solo, else 0.
- mask[k] = False if that centre is less than `ignore_margin_s` from a solo start or end:
  annotated timecodes are approximate (to ~1 s), so the model is not penalized there.
"""

from __future__ import annotations

import numpy as np

from solodetection.data.annotations import Recording


def window_labels(rec: Recording, n_windows: int, window_s: float = 0.5,
                  ignore_margin_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(y uint8 (n_windows,), mask bool (n_windows,)) for one recording."""
    t = (np.arange(n_windows) + 0.5) * window_s
    y = np.zeros(n_windows, bool)
    mask = np.ones(n_windows, bool)
    for s in rec.solos:
        y |= (t >= s.start_s) & (t < s.end_s)
        if ignore_margin_s > 0:
            for b in (s.start_s, s.end_s):
                mask &= np.abs(t - b) >= ignore_margin_s
    return y.astype(np.uint8), mask


def window_instruments(rec: Recording, n_windows: int, window_s: float = 0.5) -> np.ndarray:
    """Family of the solo instrument per window (index in FAMILIES), -1 outside solos."""
    from solodetection.data.instruments import family_index

    t = (np.arange(n_windows) + 0.5) * window_s
    inst = np.full(n_windows, -1, np.int64)
    for s in rec.solos:
        if s.instrument.strip():   # instrument non renseigné : le solo compte, pas son instrument (reste à -1)
            inst[(t >= s.start_s) & (t < s.end_s)] = family_index(s.instrument)
    return inst
