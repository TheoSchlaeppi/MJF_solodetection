"""Séquences de features par fenêtre de 0,5 s (audio + vidéo) + labels, prêtes pour le BiGRU.

Une `Sequence` = une vidéo entière : un tableau par modalité, tous de même longueur T
(l'audio et la vidéo peuvent différer d'une ou deux fenêtres en fin de vidéo : on coupe à la plus courte).

Modalités :
    mert   (T, 13, 768)  float16  toutes les couches de MERT (le modèle apprend leur mélange)
    panns  (T, 2048)     float16  embedding Cnn14
    video  (T, 38)       float32  24 features brutes traitées par VideoFeatureProcessor (fit sur le train)
    panns_ctx (T, 21)    float32  contraste au morceau + voix, depuis les probas PANNs (features/audio/context.py)
    mert_c (T, 13, 768)  float16  MERT CENTRÉ par morceau : moyenne de la vidéo retirée (pas d'écart-type)
    panns_c (T, 2048)    float16  idem pour l'embedding PANNs

`mert_c` / `panns_c` s'AJOUTENT à mert / panns (ex. --modalities mert,panns,video,mert_c,panns_c) : le
modèle voit le son tel quel ET ce qui change par rapport au reste du morceau. Remplacer l'absolu par du
relatif (song_norm) est moins bon ; l'ajouter à côté améliore une sonde linéaire hors fold sur toutes les
périodes (AP +0,02 MERT, +0,05 PANNs). Centrer sans diviser par l'écart-type n'amplifie pas le bruit
des vieux enregistrements peu contrastés (ce qui faisait échouer song_norm sur les années 70).

Option `song_norm` : MERT et PANNs sont centrés-réduits PAR VIDÉO (moyenne et écart-type sur toute la
vidéo, par dimension). Il ne reste que ce qui change par rapport au reste du morceau, et les différences
d'enregistrement entre concerts (1974 vs 2019) disparaissent. Aucune statistique du train : marche
aussi pour une nouvelle vidéo, entière.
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

MODALITIES = ("mert", "panns", "video", "panns_ctx", "mert_c", "panns_c")
AUDIO_DIRS = {"mert": "mert/MERT-v1-95M", "panns": "panns/Cnn14"}
SONG_NORM_MODALITIES = ("mert", "panns")
CENTERED = {"mert_c": "mert", "panns_c": "panns"}   # modalité centrée -> modalité brute d'origine


def song_normalize(x: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Centre-réduit chaque dimension sur l'axe du temps (axe 0) ; garde le dtype d'entrée."""
    x32 = np.asarray(x, np.float32)
    mu, sd = x32.mean(axis=0, keepdims=True), x32.std(axis=0, keepdims=True)
    return ((x32 - mu) / (sd + eps)).astype(x.dtype)


def song_center(x: np.ndarray) -> np.ndarray:
    """Retire la moyenne de la vidéo (axe du temps) à chaque dimension, sans réduire ; garde le dtype."""
    x32 = np.asarray(x, np.float32)
    return (x32 - x32.mean(axis=0, keepdims=True)).astype(x.dtype)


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
    """Features en cache d'une vidéo, non traitées. `panns_probs` et `video_raw` servent à la baseline."""
    out: dict[str, np.ndarray] = {}
    if "mert" in modalities or "mert_c" in modalities:
        out["mert"] = load_features(feature_file(feat_dir, AUDIO_DIRS["mert"], video_name))[0]["emb"]
    if "panns" in modalities or "panns_ctx" in modalities or "panns_c" in modalities:
        arrays, meta = load_features(feature_file(feat_dir, AUDIO_DIRS["panns"], video_name))
        out["panns_probs"] = arrays["probs"]
        if "panns" in modalities or "panns_c" in modalities:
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
    """Statistiques de traitement vidéo apprises sur les vidéos du TRAIN uniquement."""
    return VideoFeatureProcessor(names_in, window_s=window_s).fit([raw[n]["video_raw"] for n in train_names])


def make_sequence(name: str, raw: dict[str, np.ndarray], modalities, processor: VideoFeatureProcessor | None,
                  rec: Recording | None = None, window_s: float = 0.5, margin_s: float = 1.0,
                  song_norm: bool = False) -> Sequence:
    """Assemble les modalités demandées (coupées à la même longueur) + labels si `rec` est donné.
    song_norm : MERT et PANNs centrés-réduits sur la vidéo (voir en tête du module)."""
    feats: dict[str, np.ndarray] = {}
    for m in modalities:
        if m == "video":
            if processor is None:
                raise ValueError("modalité video : il faut un VideoFeatureProcessor (fit sur le train)")
            feats["video"] = processor.transform(raw["video_raw"])
        elif m in CENTERED:                        # toujours calculé depuis la modalité BRUTE
            feats[m] = song_center(raw[CENTERED[m]])
        elif song_norm and m in SONG_NORM_MODALITIES:
            feats[m] = song_normalize(raw[m])
        else:
            feats[m] = raw[m]
    extra = {k: raw[k] for k in ("panns_probs", "video_raw") if k in raw}
    T = min(len(a) for a in list(feats.values()) + list(extra.values()))
    feats = {k: v[:T] for k, v in feats.items()}
    extra = {k: v[:T] for k, v in extra.items()}
    seq = Sequence(name=name, feats=feats, rec=rec, extra=extra)
    if rec is not None:
        seq.y, seq.mask = window_labels(rec, T, window_s, margin_s)
        seq.inst = window_instruments(rec, T, window_s)
    return seq


def gt_segments(rec: Recording) -> list[tuple[float, float, int]]:
    """Solos annotés : (début s, fin s, indice de famille), triés."""
    from solodetection.data.instruments import family_index

    return sorted((s.start_s, s.end_s, family_index(s.instrument)) for s in rec.solos)


def sample_batch(seqs: list[Sequence], batch_size: int, crop: int, rng: np.random.Generator) -> dict:
    """Extraits aléatoires de `crop` fenêtres (vidéo tirée au prorata de sa durée), complétés par du padding.

    Renvoie des tableaux numpy : feats[m] (B, L, ...), y, mask, inst (B, L), lengths (B,).
    """
    lens = np.array([len(s) for s in seqs], dtype=np.float64)
    idx = rng.choice(len(seqs), size=batch_size, p=lens / lens.sum())
    parts = []
    for i in idx:
        s = seqs[i]
        L = min(crop, len(s))
        a = int(rng.integers(0, len(s) - L + 1))
        parts.append((s, a, L))
    return _pad([(s, a, a + L) for s, a, L in parts])


def full_batch(seq: Sequence) -> dict:
    """Une vidéo entière (batch de taille 1), pour la validation et la prédiction."""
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
