"""Tests de pose_tracking sur données synthétiques (aucune vraie vidéo, aucun modèle requis).

    python tests/test_pose_tracking.py      (ou pytest si installé)
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from solodetection.features.video import pose_tracking as pt  # noqa: E402

TMP = REPO_ROOT / "outputs" / "_test_pose_tracking"  # outputs/ n'est pas versionné


class _Fake:
    """Imite juste ce qu'on lit dans un résultat Ultralytics."""
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __len__(self):
        return self._n


def _fake_result(n: int, with_ids: bool = True):
    rng = np.random.default_rng(n)
    boxes = _Fake(_n=n, id=np.arange(1, n + 1) if with_ids else None,
                  xyxyn=rng.random((n, 4)), conf=rng.random(n))
    kpts = _Fake(_n=n, xyn=rng.random((n, 17, 2)), conf=rng.random((n, 17)))
    return _Fake(boxes=boxes, keypoints=kpts)


def _write_synthetic_video(path: Path, n_frames: int = 50, fps: float = 25.0, size=(320, 240)) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n_frames):
        img = np.zeros((size[1], size[0], 3), np.uint8)
        cv2.circle(img, (10 + 5 * i % size[0], size[1] // 2), 20, (255, 255, 255), -1)
        w.write(img)
    w.release()


def test_frame_stride():
    assert pt.frame_stride(25, 10) == 2   # 25 fps -> 12,5 img/s
    assert pt.frame_stride(30, 10) == 3
    assert pt.frame_stride(50, 10) == 5
    assert pt.frame_stride(8, 10) == 1    # jamais 0


def test_result_to_detections_shapes_and_time():
    d = pt.result_to_detections(_fake_result(3), frame_idx=50, fps=25.0)
    assert d["kpt_xyn"].shape == (3, 17, 2) and d["kpt_conf"].shape == (3, 17)
    assert d["box_xyxyn"].shape == (3, 4)
    assert d["track_id"].tolist() == [1, 2, 3]
    assert np.allclose(d["time_s"], 2.0)


def test_unconfirmed_tracks_get_minus_one():
    d = pt.result_to_detections(_fake_result(2, with_ids=False), frame_idx=0, fps=25.0)
    assert d["track_id"].tolist() == [-1, -1]


def test_empty_frame():
    d = pt.result_to_detections(_Fake(boxes=None, keypoints=None), frame_idx=0, fps=25.0)
    assert all(len(v) == 0 for v in d.values())
    assert d["kpt_xyn"].shape == (0, 17, 2)


def test_concat_and_save_load_roundtrip():
    parts = [pt.result_to_detections(_fake_result(n), i * 2, 25.0) for i, n in enumerate([2, 0, 3])]
    parts[1] = pt.result_to_detections(_Fake(boxes=None), 2, 25.0)
    data = pt.concat_detections(parts)
    data["frames_analyzed"] = np.array([0, 2, 4], np.int32)
    data["model"] = np.str_("yolo11n-pose.pt")
    out = TMP / "roundtrip.npz"
    pt.save_tracks(out, data)
    back = pt.load_tracks(out)
    assert len(back["frame"]) == 5 and back["frame"].tolist() == [0, 0, 4, 4, 4]
    assert str(back["model"]) == "yolo11n-pose.pt"
    assert not out.with_suffix(".tmp.npz").exists()


def test_tracker_configs_load_in_ultralytics():
    """Nos configs MJF doivent être acceptées telles quelles par les trackers Ultralytics."""
    import os
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace

    assert pt.TRACK_CONF <= 0.1  # sinon la 2e passe de ByteTrack ne reçoit rien
    for name in pt.TRACKERS:
        cfg = IterableSimpleNamespace(**YAML.load(pt.tracker_config(name)))
        assert cfg.tracker_type == name
        assert cfg.track_low_thresh >= pt.TRACK_CONF
        tracker = TRACKER_MAP[cfg.tracker_type](args=cfg)  # ne doit pas lever d'erreur
        assert tracker.max_frames_lost == cfg.track_buffer  # compté en images analysées (~10/s)
    assert pt.tracker_config("custom.yaml") == "custom.yaml"


def test_probe_synthetic_video():
    path = TMP / "synthetic.avi"
    _write_synthetic_video(path, n_frames=50, fps=25.0, size=(320, 240))
    info = pt.probe_video(path)
    assert (info.width, info.height) == (320, 240)
    assert abs(info.fps - 25.0) < 0.5
    assert info.n_frames == 50


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    try:
        for t in tests:
            try:
                t()
                print(f"OK    {t.__name__}")
            except Exception as e:
                failed += 1
                print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n{len(tests) - failed}/{len(tests)} tests OK")
    sys.exit(1 if failed else 0)
