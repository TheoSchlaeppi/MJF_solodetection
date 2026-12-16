"""Feature sequences per 0.5 s window (audio + video) + labels, ready for the BiGRU.

A `Sequence` = one whole video: one array per modality, all of the same length T
(audio and video may differ by one or two windows at the end of the video: we cut to the shortest).

Modalities:
    mert   (T, 13, 768)  float16  all MERT layers (the model learns their mix)
    panns  (T, 2048)     float16  Cnn14 embedding
    video  (T, 38)       float32  24 raw features processed by VideoFeatureProcessor (fit on train)
    panns_ctx (T, 21)    float32  contrast to the song + voice, from the PANNs probabilities (features/audio/context.py)
    pos    (T, 4)        float32  position in the video (position_features): computed on the WHOLE video,
                                  so also correct in the 2 min training crops

Option `song_norm`: MERT and PANNs are standardized PER VIDEO (mean and std over the whole video, per
dimension). Only what changes relative to the rest of the song remains, and recording differences between
concerts (1974 vs 2019) disappear. No train statistics: also works for a new, whole video.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from solodetection.data.annotations import Recording
from solodetection.data.labels import window_instruments, window_labels
from solodetection.features.audio.context import audio_context
from solodetection.features.store import load_features
from solodetection.features.video.processing import VideoFeatureProcessor
from solodetection.utils.paths import feature_file

MODALITIES = ("mert", "panns", "video", "panns_ctx", "pos")
AUDIO_DIRS = {"mert": "mert/MERT-v1-95M", "panns": "panns/Cnn14"}
SONG_NORM_MODALITIES = ("mert", "panns")
POS_SCALES_S = (30.0, 120.0)   # horizons de la modalité pos : les introductions, puis le début du morceau


def position_features(T: int, window_s: float = 0.5, scales_s=POS_SCALES_S) -> np.ndarray:
    """(T, 2 × len(scales_s)) float32: for each horizon H, min(t, H) / H and min(duration - t, H) / H,
    with t the window centre. 0 = right at the edge of the video, 1 = more than H seconds from the edge.

    The BiGRU trains on random 2 min crops: each crop starts like the beginning of a video, so on its own
    it cannot know it is in the intro (where false positives pile up: 11 of the 26 removed short zones
    start in the first 10 seconds)."""
    t = (np.arange(T) + 0.5) * window_s
    rest = T * window_s - t
    cols = []
    for h in scales_s:
        cols += [np.minimum(t, h) / h, np.minimum(rest, h) / h]
    return np.stack(cols, axis=1).astype(np.float32) if T else np.zeros((0, 2 * len(scales_s)), np.float32)


def song_normalize(x: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Standardizes each dimension along the time axis (axis 0); keeps the input dtype."""
    x32 = np.asarray(x, np.float32)
    mu, sd = x32.mean(axis=0, keepdims=True), x32.std(axis=0, keepdims=True)
    return ((x32 - mu) / (sd + eps)).astype(x.dtype)


@dataclass
class Sequence:
    name: str
    feats: dict[str, np.ndarray]           # modalité -> (T, ...)
    y: np.ndarray | None = None            # (T,) uint8, 1 = solo
    mask: np.ndarray | None = None         # (T,) bool, False = ignoré dans la loss
    inst: np.ndarray | None = None         # (T,) int64, famille du soliste, -1 hors solo
    rec: Recording | None = None
    extra: dict = field(default_factory=dict)  # ex. probs PANNs et features vidéo brutes (baseline)

    def __len__(self) -> int:
        arrays = list(self.feats.values()) or list(self.extra.values()) or [self.y]
        return len(arrays[0])


def load_raw(feat_dir, video_name: str, modalities, video_input: str = "video_v2",
             window_s: float = 0.5) -> dict[str, np.ndarray]:
    """Cached features of one video, unprocessed. `panns_probs` and `video_raw` are used by the baseline."""
    out: dict[str, np.ndarray] = {}
    if "mert" in modalities:
        out["mert"] = load_features(feature_file(feat_dir, AUDIO_DIRS["mert"], video_name))[0]["emb"]
    if "panns" in modalities or "panns_ctx" in modalities:
        arrays, meta = load_features(feature_file(feat_dir, AUDIO_DIRS["panns"], video_name))
        out["panns_probs"] = arrays["probs"]
        if "panns" in modalities:
            out["panns"] = arrays["emb"]
        if "panns_ctx" in modalities:
            out["panns_ctx"] = audio_context(arrays["probs"], meta["labels"], window_s)
    if "video" in modalities:
        out["video_raw"] = load_features(feature_file(feat_dir, video_input, video_name))[0]["X"]
    return out


def video_feature_names(feat_dir, video_name: str, video_input: str = "video_v2") -> list[str]:
    return load_features(feature_file(feat_dir, video_input, video_name))[1]["feature_names"]


def fit_video_processor(raw: dict[str, dict], names_in: list[str], train_names: list[str],
                        window_s: float) -> VideoFeatureProcessor:
    """Video processing statistics learned on the TRAIN videos only."""
    return VideoFeatureProcessor(names_in, window_s=window_s).fit([raw[n]["video_raw"] for n in train_names])


def make_sequence(name: str, raw: dict[str, np.ndarray], modalities, processor: VideoFeatureProcessor | None,
                  rec: Recording | None = None, window_s: float = 0.5, margin_s: float = 1.0,
                  song_norm: bool = False) -> Sequence:
    """Assembles the requested modalities (cut to the same length) + labels if `rec` is given.
    song_norm: MERT and PANNs standardized over the video (see the module docstring)."""
    feats: dict[str, np.ndarray] = {}
    for m in modalities:
        if m == "pos":
            continue   # calculée après la coupe à la longueur commune (dépend de T)
        if m == "video":
            if processor is None:
                raise ValueError("modalité video : il faut un VideoFeatureProcessor (fit sur le train)")
            feats["video"] = processor.transform(raw["video_raw"])
        elif song_norm and m in SONG_NORM_MODALITIES:
            feats[m] = song_normalize(raw[m])
        else:
            feats[m] = raw[m]
    extra = {k: raw[k] for k in ("panns_probs", "video_raw") if k in raw}
    T = min(len(a) for a in list(feats.values()) + list(extra.values()))
    feats = {k: v[:T] for k, v in feats.items()}
    extra = {k: v[:T] for k, v in extra.items()}
    if "pos" in modalities:
        feats = {m: (position_features(T, window_s) if m == "pos" else feats[m]) for m in modalities}
    seq = Sequence(name=name, feats=feats, rec=rec, extra=extra)
    if rec is not None:
        seq.y, seq.mask = window_labels(rec, T, window_s, margin_s)
        seq.inst = window_instruments(rec, T, window_s)
    return seq


def gt_segments(rec: Recording) -> list[tuple[float, float, int]]:
    """Annotated solos: (start s, end s, family index), sorted."""
    from solodetection.data.instruments import family_index

    return sorted((s.start_s, s.end_s, family_index(s.instrument)) for s in rec.solos)


def sample_batch(seqs: list[Sequence], batch_size: int, crop: int, rng: np.random.Generator,
                 start_p: float = 0.0) -> dict:
    """Random crops of `crop` windows (video drawn in proportion to its duration), completed with padding.

    start_p: share of crops that start at the beginning of the video. Drawn uniformly, crops rarely cover
    the first seconds (a window at t = 5 s is only seen if the crop starts between 0 and 5 s): the model then
    sees too few intros to learn that they are not solos. 0 = as before (same random draws).

    Returns numpy arrays: feats[m] (B, L, ...), y, mask, inst (B, L), lengths (B,).
    """
    lens = np.array([len(s) for s in seqs], dtype=np.float64)
    idx = rng.choice(len(seqs), size=batch_size, p=lens / lens.sum())
    parts = []
    for i in idx:
        s = seqs[i]
        L = min(crop, len(s))
        a = 0 if start_p > 0 and rng.random() < start_p else int(rng.integers(0, len(s) - L + 1))
        parts.append((s, a, L))
    return _pad([(s, a, a + L) for s, a, L in parts])


def full_batch(seq: Sequence) -> dict:
    """One whole video (batch of size 1), for validation and prediction."""
    return _pad([(seq, 0, len(seq))])


def _pad(items: list[tuple[Sequence, int, int]]) -> dict:
    B, Lmax = len(items), max(b - a for _, a, b in items)
    first = items[0][0]
    out = {"feats": {}, "lengths": np.array([b - a for _, a, b in items], np.int64)}
    for m, arr in first.feats.items():
        buf = np.zeros((B, Lmax) + arr.shape[1:], dtype=arr.dtype)
        for k, (s, a, b) in enumerate(items):
            buf[k, : b - a] = s.feats[m][a:b]
        out["feats"][m] = buf
    if first.y is not None:
        out["y"] = np.zeros((B, Lmax), np.float32)
        out["mask"] = np.zeros((B, Lmax), bool)        # padding = ignoré
        out["inst"] = np.full((B, Lmax), -1, np.int64)
        for k, (s, a, b) in enumerate(items):
            out["y"][k, : b - a] = s.y[a:b]
            out["mask"][k, : b - a] = s.mask[a:b]
            out["inst"][k, : b - a] = s.inst[a:b]
    return out
