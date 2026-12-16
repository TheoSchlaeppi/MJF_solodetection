"""MERT embeddings pooled per 0.5 s window.

MERT (m-a-p/MERT-v1-*) takes mono audio at 24 kHz and outputs one frame every 320 samples (75 Hz)
for each hidden layer (13 layers for the 95M model, 25 for the 330M). The model stays frozen.

Concert recordings are long: they are cut into chunks of `chunk_s` seconds, each surrounded by
`context_s` seconds of context on both sides to avoid edge effects. Only the centre frames are kept,
then frames are averaged per 0.5 s window.

Output: array (n_windows, n_layers, dim). All layers are kept by default so that the best one can be
chosen later (intermediate layers are often the most useful in MIR).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from solodetection.features.audio.io import load_audio
from solodetection.features.windowing import DEFAULT_WINDOW_S, n_windows

MERT_SR = 24_000
MERT_HOP = 320  # produit des strides du CNN d'entrée -> 75 trames/s
DEFAULT_MODEL = "m-a-p/MERT-v1-95M"
# Version figée du dépôt HF (poids + code distant) pour la reproductibilité.
DEFAULT_REVISION = "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"


@dataclass
class MertConfig:
    model_name: str = DEFAULT_MODEL
    revision: str | None = DEFAULT_REVISION  # None = dernière version du dépôt
    window_s: float = DEFAULT_WINDOW_S
    chunk_s: float = 10.0
    context_s: float = 2.5
    layers: list[int] | None = None  # None = toutes les couches cachées
    device: str | None = None  # None = cuda si disponible, sinon cpu
    save_dtype: str = "float16"


def pool_frames_to_windows(
    frames: np.ndarray,
    frame_times: np.ndarray,
    core_start_s: float,
    core_end_s: float,
    sums: np.ndarray,
    counts: np.ndarray,
    window_s: float,
) -> None:
    """Adds to `sums`/`counts` the frames whose centre falls in [core_start_s, core_end_s).

    frames: (T, L, D), frame_times: (T,) in absolute seconds.
    sums: (n_windows, L, D), counts: (n_windows,). Modified in place.
    """
    keep = (frame_times >= core_start_s) & (frame_times < core_end_s)
    if not keep.any():
        return
    idx = np.floor(frame_times[keep] / window_s).astype(np.int64)
    idx = np.clip(idx, 0, len(counts) - 1)
    np.add.at(sums, idx, frames[keep])
    np.add.at(counts, idx, 1)


def finalize_windows(sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Mean per window; a window without frames takes the value of the previous one."""
    out = np.zeros_like(sums)
    filled = counts > 0
    out[filled] = sums[filled] / counts[filled][:, None, None]
    for k in np.flatnonzero(~filled):
        if k > 0:
            out[k] = out[k - 1]
    return out


class MertExtractor:
    def __init__(self, cfg: MertConfig | None = None):
        import torch
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        self.cfg = cfg or MertConfig()
        self.torch = torch
        self.device = self.cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
            self.cfg.model_name, revision=self.cfg.revision, trust_remote_code=True
        )
        self.sr = getattr(self.processor, "sampling_rate", MERT_SR)
        self.model = AutoModel.from_pretrained(
            self.cfg.model_name, revision=self.cfg.revision, trust_remote_code=True
        )
        self.model.to(self.device).eval()

    def load_audio(self, path: str | Path) -> np.ndarray:
        return load_audio(path, self.sr)

    def _embed_segment(self, seg: np.ndarray) -> np.ndarray:
        """(n_samples,) -> (T, L, D) with the selected layers."""
        inputs = self.processor(seg, sampling_rate=self.sr, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            out = self.model(**inputs, output_hidden_states=True)
        hs = self.torch.stack(out.hidden_states, dim=0)[:, 0]  # (L, T, D)
        if self.cfg.layers is not None:
            hs = hs[self.cfg.layers]
        return hs.permute(1, 0, 2).float().cpu().numpy()

    def extract(self, wav: np.ndarray) -> np.ndarray:
        """Mono audio at self.sr -> (n_windows, n_layers, dim)."""
        cfg, sr = self.cfg, self.sr
        n = len(wav)
        n_win = n_windows(n / sr, cfg.window_s)
        chunk, ctx = int(cfg.chunk_s * sr), int(cfg.context_s * sr)
        min_len = sr  # évite les segments trop courts pour le CNN d'entrée

        sums, counts = None, np.zeros(n_win, dtype=np.int64)
        for core_start in range(0, n, chunk):
            core_end = min(core_start + chunk, n)
            a, b = max(0, core_start - ctx), min(n, core_end + ctx)
            seg = wav[a:b]
            if len(seg) < min_len:
                seg = np.pad(seg, (0, min_len - len(seg)))
            frames = self._embed_segment(seg)
            times = (a + (np.arange(len(frames)) + 0.5) * MERT_HOP) / sr
            if sums is None:
                sums = np.zeros((n_win, *frames.shape[1:]), dtype=np.float64)
            pool_frames_to_windows(
                frames, times, core_start / sr, core_end / sr, sums, counts, cfg.window_s
            )
        return finalize_windows(sums, counts).astype(cfg.save_dtype)

    def extract_file(self, path: str | Path) -> np.ndarray:
        return self.extract(self.load_audio(path))

    def metadata(self) -> dict:
        return {**asdict(self.cfg), "sr": self.sr, "hop": MERT_HOP}
