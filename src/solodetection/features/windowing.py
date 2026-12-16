"""Common temporal alignment of the modalities on a 0.5 s grid.

Window k covers the interval [k * window_s, (k + 1) * window_s).
All branches (audio, video, labels) produce one row per window so that they can be concatenated directly.
"""

from __future__ import annotations

import math

DEFAULT_WINDOW_S = 0.5


def n_windows(duration_s: float, window_s: float = DEFAULT_WINDOW_S) -> int:
    """Number of windows covering `duration_s` (the last one may be partial)."""
    return max(1, math.ceil(duration_s / window_s - 1e-9))


def window_index(t_s: float, window_s: float = DEFAULT_WINDOW_S) -> int:
    """Index of the window containing time `t_s`."""
    return int(math.floor(t_s / window_s))
