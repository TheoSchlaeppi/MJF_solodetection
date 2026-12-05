"""Séquences de features par fenêtre de 0,5 s (audio + vidéo) + labels, prêtes pour le BiGRU.

Une `Sequence` = une vidéo entière : un tableau par modalité, tous de même longueur T
(l'audio et la vidéo peuvent différer d'une ou deux fenêtres en fin de vidéo : on coupe à la plus courte).

Modalités :
    mert   (T, 13, 768)  float16  toutes les couches de MERT (le modèle apprend leur mélange)
    panns  (T, 2048)     float16  embedding Cnn14
    video  (T, 38)       float32  24 features brutes traitées par VideoFeatureProcessor (fit sur le train)
    panns_ctx (T, 21)    float32  contraste au morceau + voix, depuis les probas PANNs (features/audio/context.py)
    pos    (T, 4)        float32  position dans la vidéo (position_features) : calculée sur la vidéo ENTIÈRE,
                                  donc juste aussi dans les extraits de 2 min de l'entraînement
    pid    (T, 7)        float32  qui est à l'image : identités visage ArcFace + corps DINOv2 regroupées sur la
                                  vidéo entière (features/video/person_id.py), calculées après la coupe à T

Option `song_norm` : MERT et PANNs sont centrés-réduits PAR VIDÉO (moyenne et écart-type sur toute la
vidéo, par dimension). Il ne reste que ce qui change par rapport au reste du morceau, et les différences
d'enregistrement entre concerts (1974 vs 2019) disparaissent. Aucune statistique du train : marche
aussi pour une nouvelle vidéo, entière.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from solodetection.data.annotations import Recording
from solodetection.data.labels import window_boundaries, window_instruments, window_labels
from solodetection.features.audio.context import audio_context
from solodetection.features.store import load_features
from solodetection.features.video.processing import VideoFeatureProcessor
from solodetection.utils.paths import feature_file

MODALITIES = ("mert", "panns", "video", "panns_ctx", "pos", "pid")
PID_DIR = "person_id/arcface_dinov2"   # vecteurs de scripts/extract_person_id.py
AUDIO_DIRS = {"mert": "mert/MERT-v1-95M", "panns": "panns/Cnn14"}
SONG_NORM_MODALITIES = ("mert", "panns")
POS_SCALES_S = (30.0, 120.0)   # horizons de la modalité pos : les introductions, puis le début du morceau


def position_features(T: int, window_s: float = 0.5, scales_s=POS_SCALES_S) -> np.ndarray:
    """(T, 2 × len(scales_s)) float32 : pour chaque horizon H, min(t, H) / H et min(durée - t, H) / H,
    avec t le centre de la fenêtre. 0 = tout au bord de la vidéo, 1 = à plus de H secondes du bord.

    Le BiGRU apprend sur des extraits de 2 min tirés au hasard : chaque extrait commence comme un début
    de vidéo, il ne peut donc pas savoir seul qu'il est dans l'introduction (où les faux positifs
    s'accumulent : 11 des 26 zones courtes supprimées commencent dans les 10 premières secondes)."""
    t = (np.arange(T) + 0.5) * window_s
    rest = T * window_s - t
    cols = []
    for h in scales_s:
        cols += [np.minimum(t, h) / h, np.minimum(rest, h) / h]
    return np.stack(cols, axis=1).astype(np.float32) if T else np.zeros((0, 2 * len(scales_s)), np.float32)


def song_normalize(x: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Centre-réduit chaque dimension sur l'axe du temps (axe 0) ; garde le dtype d'entrée."""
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
    bound: np.ndarray | None = None        # (T,) float32, cible douce « frontière de solo » (0..1) ; en
                                           # dernier pour ne pas décaler les appels positionnels existants

    def __len__(self) -> int:
        arrays = list(self.feats.values()) or list(self.extra.values()) or [self.y]
        return len(arrays[0])


def load_raw(feat_dir, video_name: str, modalities, video_input: str = "video_v2",
             window_s: float = 0.5) -> dict[str, np.ndarray]:
    """Features en cache d'une vidéo, non traitées. `panns_probs` et `video_raw` servent à la baseline."""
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
    if "pid" in modalities:   # facultatif : plusieurs scripts demandent toutes les modalités d'un coup
        f = feature_file(feat_dir, PID_DIR, video_name)
        if f.is_file():
            out["pid_src"] = load_person_ids(f)
    return out


def load_person_ids(path) -> dict[str, np.ndarray]:
    """Vecteurs visage + corps d'une vidéo et ses identités (regroupées une fois, sur la vidéo entière)."""
    from solodetection.features.video.person_id import cluster_identities

    z = np.load(path)
    src = {k: z[k] for k in ("time_s", "face_emb", "face_ok", "body_emb")}
    src["labels"], _ = cluster_identities(src["face_emb"], src["face_ok"], src["body_emb"])
    return src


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
        if m in ("pos", "pid"):
            continue   # calculées après la coupe à la longueur commune (dépendent de T)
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
        feats["pos"] = position_features(T, window_s)
    if "pid" in modalities:
        from solodetection.features.video.person_id import window_features

        if "pid_src" not in raw:
            raise FileNotFoundError(f"modalité pid : pas de vecteurs {PID_DIR} pour {name} "
                                    "(lancer scripts/extract_person_id.py --videos all)")
        s = raw["pid_src"]
        feats["pid"] = window_features(s["time_s"], s["labels"], s["face_emb"], s["face_ok"], s["body_emb"],
                                       T, window_s)
    feats = {m: feats[m] for m in modalities}   # ordre des modalités demandé
    seq = Sequence(name=name, feats=feats, rec=rec, extra=extra)
    if rec is not None:
        seq.y, seq.mask = window_labels(rec, T, window_s, margin_s)
        seq.inst = window_instruments(rec, T, window_s)
        seq.bound = window_boundaries(rec, T, window_s)
    return seq


def gt_segments(rec: Recording) -> list[tuple[float, float, int]]:
    """Solos annotés : (début s, fin s, indice de famille), triés."""
    from solodetection.data.instruments import family_index

    return sorted((s.start_s, s.end_s, family_index(s.instrument)) for s in rec.solos)


def sample_batch(seqs: list[Sequence], batch_size: int, crop: int, rng: np.random.Generator) -> dict:
    """Extraits aléatoires de `crop` fenêtres (vidéo tirée au prorata de sa durée), complétés par du padding.

    Renvoie des tableaux numpy : feats[m] (B, L, ...), y, mask, inst, bound, valid (B, L), lengths (B,).
    `valid` = fenêtre réelle (pas du padding) ; la loss frontière l'utilise à la place de `mask`, qui
    ignore justement les fenêtres proches des frontières.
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
        out["valid"] = np.zeros((B, Lmax), bool)
        out["bound"] = np.zeros((B, Lmax), np.float32)
        for k, (s, a, b) in enumerate(items):
            out["y"][k, : b - a] = s.y[a:b]
            out["mask"][k, : b - a] = s.mask[a:b]
            out["inst"][k, : b - a] = s.inst[a:b]
            out["valid"][k, : b - a] = True
            if s.bound is not None:
                out["bound"][k, : b - a] = s.bound[a:b]
    return out
