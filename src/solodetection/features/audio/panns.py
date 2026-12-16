"""AudioSet probabilities (PANNs Cnn14) and embeddings per 0.5 s window.

PANNs (Kong et al., 2020) is a CNN trained on AudioSet: for an audio clip it gives the probability of
527 classes (instruments, singing, applause, cheering, ...). It is used frozen, to know which instruments
are playing and what the sound context is (singing stops, applause around a solo).

For each 0.5 s window, Cnn14 receives a clip of `context_s` seconds centred on the window (Cnn14 needs
some context: it was trained on 10 s clips). Output per window:
  - probs : (527,) AudioSet probabilities (sigmoid, not a distribution)
  - emb   : (2048,) embedding of the penultimate layer

The model is rewritten here identically to the original (github.com/qiuqiangkong/audioset_tagging_cnn,
MIT licence) instead of using the `panns_inference` package, which downloads its files into ~/panns_data
as soon as it is imported. Weights and the class list go into the project's .cache/panns/.
The front-end (STFT + mel filters) is stored in the checkpoint itself, so no dependency on
torchlibrosa/librosa is needed.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from solodetection.features.audio.io import load_audio
from solodetection.features.windowing import DEFAULT_WINDOW_S, n_windows
from solodetection.utils.paths import REPO_ROOT

PANNS_SR = 32_000
N_CLASSES = 527
EMB_DIM = 2048

CACHE_DIR = REPO_ROOT / ".cache" / "panns"
CHECKPOINT_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
CHECKPOINT_NAME = "Cnn14_mAP=0.431.pth"
LABELS_URL = "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"
LABELS_NAME = "class_labels_indices.csv"


@dataclass
class PannsConfig:
    window_s: float = DEFAULT_WINDOW_S
    context_s: float = 2.0  # durée de l'extrait vu par Cnn14 pour chaque fenêtre
    batch_size: int = 32
    device: str | None = None
    save_dtype: str = "float16"


# --------------------------------------------------------------------------- modèle

def _build_cnn14():
    """Builds Cnn14 (same parameter names as the official checkpoint)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class Stft(nn.Module):
        """STFT as a 1D convolution, like torchlibrosa (weights read from the checkpoint)."""

        def __init__(self, n_fft: int, hop: int):
            super().__init__()
            self.n_fft, self.hop = n_fft, hop
            out = n_fft // 2 + 1
            self.conv_real = nn.Conv1d(1, out, n_fft, stride=hop, bias=False)
            self.conv_imag = nn.Conv1d(1, out, n_fft, stride=hop, bias=False)

        def forward(self, x):  # (B, N) -> deux (B, F, T)
            x = F.pad(x[:, None, :], (self.n_fft // 2, self.n_fft // 2), mode="reflect")
            return self.conv_real(x), self.conv_imag(x)

    class Spectrogram(nn.Module):
        def __init__(self, n_fft: int, hop: int):
            super().__init__()
            self.stft = Stft(n_fft, hop)

        def forward(self, x):  # (B, N) -> (B, 1, T, F) puissance
            real, imag = self.stft(x)
            return (real**2 + imag**2).transpose(1, 2)[:, None]

    class LogMel(nn.Module):
        def __init__(self, n_freq: int, n_mels: int):
            super().__init__()
            self.melW = nn.Parameter(torch.zeros(n_freq, n_mels))

        def forward(self, x):  # power_to_db avec ref=1, amin=1e-10, top_db=None
            return 10.0 * torch.log10(torch.clamp(x @ self.melW, min=1e-10))

    class ConvBlock(nn.Module):
        def __init__(self, cin: int, cout: int):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
            self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(cout)
            self.bn2 = nn.BatchNorm2d(cout)

        def forward(self, x, pool):
            x = F.relu_(self.bn1(self.conv1(x)))
            x = F.relu_(self.bn2(self.conv2(x)))
            return F.avg_pool2d(x, kernel_size=pool)

    class Cnn14(nn.Module):
        def __init__(self, n_fft=1024, hop=320, n_mels=64, n_classes=N_CLASSES):
            super().__init__()
            self.spectrogram_extractor = Spectrogram(n_fft, hop)
            self.logmel_extractor = LogMel(n_fft // 2 + 1, n_mels)
            self.bn0 = nn.BatchNorm2d(n_mels)
            chans = [1, 64, 128, 256, 512, 1024, 2048]
            for i in range(6):
                setattr(self, f"conv_block{i + 1}", ConvBlock(chans[i], chans[i + 1]))
            self.fc1 = nn.Linear(2048, 2048)
            self.fc_audioset = nn.Linear(2048, n_classes)

        def forward(self, wav):  # (B, N) à 32 kHz -> probs (B, 527), emb (B, 2048)
            x = self.logmel_extractor(self.spectrogram_extractor(wav))  # (B, 1, T, M)
            x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
            for i in range(6):
                x = getattr(self, f"conv_block{i + 1}")(x, (2, 2) if i < 5 else (1, 1))
            x = x.mean(dim=3)  # moyenne sur les fréquences
            x = x.max(dim=2).values + x.mean(dim=2)  # max + moyenne sur le temps
            emb = F.relu_(self.fc1(x))
            return torch.sigmoid(self.fc_audioset(emb)), emb

    return Cnn14()


# --------------------------------------------------------------------------- fichiers

def _download(url: str, dst: Path) -> Path:
    if not dst.exists():
        import torch

        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"Téléchargement de {dst.name} dans {dst.parent} ...")
        tmp = dst.with_suffix(dst.suffix + ".part")
        torch.hub.download_url_to_file(url, str(tmp), progress=True)
        tmp.rename(dst)
    return dst


def load_labels(path: Path | None = None) -> list[str]:
    path = path or _download(LABELS_URL, CACHE_DIR / LABELS_NAME)
    with open(path, encoding="utf-8", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["index"]))
    return [r["display_name"] for r in rows]


# --------------------------------------------------------------------------- fenêtres

def context_clips(wav: np.ndarray, sr: int, window_s: float, context_s: float) -> np.ndarray:
    """For each window, a clip of `context_s` s centred on it (zeros outside the signal).

    Returns (n_windows, round(context_s * sr)).
    """
    n_win = n_windows(len(wav) / sr, window_s)
    ctx = int(round(context_s * sr))
    half = ctx // 2
    centers = ((np.arange(n_win) + 0.5) * window_s * sr).round().astype(np.int64)
    # Le centre de la dernière fenêtre (partielle) peut dépasser la fin du signal :
    # on complète à droite jusqu'à couvrir l'extrait le plus tardif.
    right = max(ctx - half, int(centers.max()) + ctx - half - len(wav))
    padded = np.pad(wav, (half, right))
    starts = centers  # décalage de `half` absorbé par le padding de gauche
    idx = starts[:, None] + np.arange(ctx)[None, :]
    return padded[idx]


class PannsExtractor:
    name = "panns/Cnn14"

    def __init__(self, cfg: PannsConfig | None = None, checkpoint: Path | None = None, labels: list[str] | None = None):
        import torch

        self.cfg = cfg or PannsConfig()
        self.torch = torch
        self.device = self.cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sr = PANNS_SR
        self.model = _build_cnn14()
        ckpt_path = checkpoint or _download(CHECKPOINT_URL, CACHE_DIR / CHECKPOINT_NAME)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        # strict=True : toute différence avec l'architecture officielle lève une erreur.
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.labels = labels if labels is not None else load_labels()

    @classmethod
    def from_model(cls, model, cfg: PannsConfig | None = None, labels: list[str] | None = None):
        """Builds the extractor around an already loaded model (tests)."""
        import torch

        self = cls.__new__(cls)
        self.cfg = cfg or PannsConfig()
        self.torch = torch
        self.device = self.cfg.device or "cpu"
        self.sr = PANNS_SR
        self.model = model.to(self.device).eval()
        self.labels = labels or [f"class_{i}" for i in range(N_CLASSES)]
        return self

    def extract(self, wav: np.ndarray) -> dict[str, np.ndarray]:
        """Mono audio at 32 kHz -> {'probs': (n_windows, 527), 'emb': (n_windows, 2048)}."""
        clips = context_clips(wav, self.sr, self.cfg.window_s, self.cfg.context_s)
        probs, embs = [], []
        with self.torch.inference_mode():
            for i in range(0, len(clips), self.cfg.batch_size):
                batch = self.torch.from_numpy(np.ascontiguousarray(clips[i : i + self.cfg.batch_size]))
                p, e = self.model(batch.to(self.device))
                probs.append(p.float().cpu().numpy())
                embs.append(e.float().cpu().numpy())
        return {
            "probs": np.concatenate(probs).astype(self.cfg.save_dtype),
            "emb": np.concatenate(embs).astype(self.cfg.save_dtype),
        }

    def extract_file(self, path: str | Path) -> dict[str, np.ndarray]:
        return self.extract(load_audio(path, self.sr))

    def metadata(self) -> dict:
        return {**asdict(self.cfg), "sr": self.sr, "checkpoint": CHECKPOINT_NAME, "labels": self.labels}
