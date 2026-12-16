"""CLI: extraction of video features (pose, framing, kinematics, instruments) into the cache.

For each video:
  1. YOLO-Pose + tracker (+ cuts, + CLIP if --instruments)
       -> $MJF_DATA_ROOT/features/pose/<video>.npz     (raw skeletons, slow to compute)
  2. vector of 24 features every 0.5 s
       -> $MJF_DATA_ROOT/features/video/<video>.npz    (X: windows x 24, fast)

Examples (from the repo root):
    .\\.venv\\python.exe scripts/extract_video_features.py --limit 1                 # try on 1 video
    .\\.venv\\python.exe scripts/extract_video_features.py --instruments             # all, with CLIP
    .\\.venv\\python.exe scripts/extract_video_features.py --features-only           # recompute the 24
                                                                                    # features without rerunning YOLO

Automatic resume: a video already processed is skipped. --overwrite to redo everything.
Without --instruments, the 7 instrument columns are 0.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Never let Ultralytics install packages by itself.
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
# Ultralytics settings inside the repo (outputs/, not versioned) rather than in AppData.
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / "outputs" / "ultralytics"))

import yaml  # noqa: E402

from solodetection.features.video.pose_tracking import (  # noqa: E402
    TRACKERS, load_tracks, save_tracks, track_video,
)
from solodetection.features.store import save_features  # noqa: E402
from solodetection.features.video.video_features import compute_video_features, video_metadata  # noqa: E402
from solodetection.utils.paths import data_root, feature_file, features_root, repo_path  # noqa: E402


def list_videos(csv_path: Path, split: str | None = None) -> dict[str, str]:
    """{video file name: recording_key}, unique videos in CSV order (only one split if given)."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return {row["video_filename"]: row["recording_key"] for row in csv.DictReader(f)
                if split is None or row.get("split") == split}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    p.add_argument("--video", help="process only this video (file name)")
    p.add_argument("--limit", type=int, help="process only the first N videos")
    p.add_argument("--split", choices=["dev", "train", "test"], default=None, help="process only one split")
    p.add_argument("--model", default="yolo11n-pose.pt", help="yolo11n-pose.pt (fast) or yolo11s-pose.pt")
    p.add_argument("--tracker", default="bytetrack", choices=sorted(TRACKERS),
                   help="bytetrack (fast) or botsort (tracks better when the camera moves, slower)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu", help="cpu, mps (Apple GPU), or 0 for the first NVIDIA GPU")
    p.add_argument("--instruments", action="store_true",
                   help="classify the main person with CLIP (~2 fps) for the 7 instrument features")
    p.add_argument("--cut-threshold", type=float, default=None, help="cut detection threshold (default 0.5)")
    p.add_argument("--features-only", action="store_true",
                   help="do not run YOLO: recompute the 24 features from the skeletons already extracted")
    p.add_argument("--output-name", default=None,
                   help="subfolder for the 24 features (default: data.video_features from the config, video_v2)")
    p.add_argument("--overwrite", action="store_true", help="redo even if the files exist")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    # Feature cache: the repo's features/ if it exists, otherwise $MJF_DATA_ROOT/features.
    features_dir = features_root(cfg["data"]["features_dir"])
    fps = float(cfg["video"]["fps"])
    args.output_name = args.output_name or cfg["data"].get("video_features", "video_v2")
    window_s = float(cfg["data"]["window_s"])

    if args.features_only:
        # No need for the videos: list of videos from the versioned copy of the CSV.
        videos_dir = None
        keys = list_videos(repo_path("annotations/solos_timecodes_split.csv"), args.split)
    else:
        root = data_root()
        videos_dir = root / cfg["data"]["videos_dir"]
        keys = list_videos(root / cfg["data"]["annotations_csv"], args.split)
    print(f"Feature cache: {features_dir}")
    names = [args.video] if args.video else list(keys)
    if args.limit:
        names = names[: args.limit]

    classifier = None
    if args.instruments and not args.features_only:
        from solodetection.features.video.instruments import MusicianClassifier
        clip_device = args.device if args.device in ("cpu", "mps") or args.device.startswith("cuda") else f"cuda:{args.device}"
        classifier = MusicianClassifier(device=clip_device)

    print(f"{len(names)} video(s) | {fps:g} fps | {args.model} | tracker {args.tracker} | "
          f"instruments {'from the skeletons' if args.features_only else ('CLIP' if classifier else 'no')} | "
          f"device {args.device}")
    n_pose = n_feat = skipped = 0
    failed: list[tuple[str, str]] = []
    for i, name in enumerate(names, 1):
        # Same convention as the audio: features/<extractor>/<video name>.npz
        pose_path = feature_file(features_dir, "pose", name)
        feat_path = feature_file(features_dir, args.output_name, name)
        if feat_path.exists() and not args.overwrite and not args.features_only:
            skipped += 1
            continue
        print(f"[{i}/{len(names)}] {name}")
        try:
            # 1. Skeletons: reuse the file if it already exists.
            if pose_path.exists() and (args.features_only or not args.overwrite):
                tracks = load_tracks(pose_path)
            elif args.features_only:
                failed.append((name, "no extracted skeletons (run without --features-only)"))
                continue
            else:
                src = videos_dir / name
                if not src.is_file():
                    failed.append((name, "file not found"))
                    continue
                t0 = time.time()
                tracks = track_video(src, model_name=args.model, target_fps=fps, tracker=args.tracker,
                                     imgsz=args.imgsz, device=args.device, cut_threshold=args.cut_threshold,
                                     musician_classifier=classifier)
                save_tracks(pose_path, tracks)
                n_img, dt = len(tracks["frames_analyzed"]), time.time() - t0
                print(f"    pose: {n_img} frames, {len(tracks['frame'])} detections, "
                      f"{int(tracks['cut'].sum())} cuts, {dt:.0f} s ({n_img / max(dt, 1e-9):.1f} img/s)")
                n_pose += 1

            # 2. Feature vector every 0.5 s.
            X, cols = compute_video_features(tracks, window_s=window_s)
            meta = {**video_metadata(tracks, cols, window_s), "source": name, "recording_key": keys.get(name, "")}
            save_features(feat_path, {"X": X}, meta)
            print(f"    features: {X.shape[0]} windows x {X.shape[1]} features")
            n_feat += 1
        except Exception as e:  # a broken video must not stop the whole batch
            failed.append((name, f"{type(e).__name__}: {e}"))

    print(f"\nDone: {n_pose} pose(s) extracted, {n_feat} feature vector(s), "
          f"{skipped} already done, {len(failed)} failed.")
    for name, why in failed:
        print(f"  FAILED {name}: {why}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
