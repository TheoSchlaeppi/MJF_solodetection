"""Features d'une NOUVELLE vidéo (hors dataset), avec les mêmes extracteurs et réglages que le dataset.

Rangées dans `cache_dir` avec la même convention que le cache partagé
(`<cache_dir>/<extracteur>/<nom de la vidéo>.npz`) : une vidéo déjà traitée n'est pas recalculée.
Durées indicatives sur GPU pour 7 min de musique : MERT ~20 s, PANNs ~2 s, vidéo ~1 min 20.
"""

from __future__ import annotations

import os
from pathlib import Path

from solodetection.data.dataset import AUDIO_DIRS
from solodetection.features.store import save_features
from solodetection.utils.paths import feature_file, repo_path


def extract_new_video(video_path: Path, cache_dir: Path, cfg: dict, device: str = "cuda",
                      modalities=("mert", "panns", "video"), video_input: str = "video_v2", log=print) -> None:
    """Calcule les features manquantes de `video_path` dans `cache_dir`."""
    name = video_path.name
    window_s = float(cfg["data"]["window_s"])
    torch_device = None if device == "cuda" else device

    if "mert" in modalities and not feature_file(cache_dir, AUDIO_DIRS["mert"], name).exists():
        from solodetection.features.audio.mert import MertConfig, MertExtractor

        log("MERT...")
        ex = MertExtractor(MertConfig(model_name=cfg["audio"]["mert_model"], revision=cfg["audio"].get("mert_revision"),
                                      window_s=window_s, device=torch_device))
        save_features(feature_file(cache_dir, AUDIO_DIRS["mert"], name), {"emb": ex.extract_file(video_path)},
                      {**ex.metadata(), "source": name})

    needs_panns = "panns" in modalities or "panns_ctx" in modalities   # panns_ctx = probas PANNs
    if needs_panns and not feature_file(cache_dir, AUDIO_DIRS["panns"], name).exists():
        from solodetection.features.audio.panns import PannsConfig, PannsExtractor

        log("PANNs...")
        ex = PannsExtractor(PannsConfig(window_s=window_s, context_s=cfg["audio"].get("panns_context_s", 2.0),
                                        device=torch_device))
        save_features(feature_file(cache_dir, AUDIO_DIRS["panns"], name), ex.extract_file(video_path),
                      {**ex.metadata(), "source": name})

    needs_video = "video" in modalities or "video_rel" in modalities   # video_rel = calculée depuis les 24 features
    if needs_video and not feature_file(cache_dir, video_input, name).exists():
        os.environ.setdefault("YOLO_AUTOINSTALL", "False")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(repo_path("outputs/ultralytics")))
        from solodetection.features.video.instruments import MusicianClassifier
        from solodetection.features.video.pose_tracking import load_tracks, save_tracks, track_video
        from solodetection.features.video.video_features import compute_video_features, video_metadata

        pose_path = feature_file(cache_dir, "pose", name)
        if pose_path.exists():
            tracks = load_tracks(pose_path)
        else:
            log("YOLO-Pose + tracking + CLIP...")
            yolo_device = "cpu" if device == "cpu" else "0"
            clip = MusicianClassifier(device="cpu" if device == "cpu" else "cuda:0")
            tracks = track_video(video_path, target_fps=float(cfg["video"]["fps"]), device=yolo_device,
                                 musician_classifier=clip)
            save_tracks(pose_path, tracks)
        X, cols = compute_video_features(tracks, window_s=window_s)
        save_features(feature_file(cache_dir, video_input, name), {"X": X},
                      {**video_metadata(tracks, cols, window_s), "source": name})
