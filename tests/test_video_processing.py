"""Tests du traitement des features vidéo et des labels (données synthétiques).

    .\\.venv\\python.exe tests/test_video_processing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from solodetection.data.annotations import Recording, Solo  # noqa: E402
from solodetection.data.labels import window_labels  # noqa: E402
from solodetection.features.video import processing as P  # noqa: E402
from solodetection.features.video.video_features import FEATURE_NAMES  # noqa: E402


def fake_video(T: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.random((T, len(FEATURE_NAMES)))
    col = FEATURE_NAMES.index
    X[:, col("cut_in_window")] = (rng.random(T) < 0.1).astype(float)
    X[:, col("n_persons")] = rng.integers(0, 10, T)
    X[:, col("main_wrist_speed")] = rng.exponential(1.0, T)
    X[5, col("main_wrist_speed")] = 800.0                     # valeur aberrante
    X[:, col("motion_valid")] = (rng.random(T) > 0.3).astype(float)
    return X


def test_output_shape_and_names():
    p = P.VideoFeatureProcessor(FEATURE_NAMES).fit([fake_video(200, 0)])
    Z = p.transform(fake_video(150, 1))
    assert Z.shape == (150, 38) and len(p.names_out) == 38 and len(set(p.names_out)) == 38
    assert "zoom_rate" not in p.names_out and "main_id_stable" not in p.names_out
    assert "main_person_has_inst_ctx16s" in p.names_out and Z.dtype == np.float32
    assert not np.isnan(Z).any()


def test_train_is_standardized_binary_untouched():
    train = [fake_video(300, s) for s in range(3)]
    p = P.VideoFeatureProcessor(FEATURE_NAMES).fit(train)
    Z = np.concatenate([p.transform(X) for X in train])
    j_cut = p.names_out.index("cut_in_window")
    others = [j for j in range(Z.shape[1]) if j != j_cut]
    assert np.abs(Z[:, others].mean(0)).max() < 0.15        # ~0 (les NaN deviennent 0 = la moyenne)
    assert set(np.unique(Z[:, j_cut])) <= {0.0, 1.0}


def test_outlier_is_clipped_and_logged():
    p = P.VideoFeatureProcessor(FEATURE_NAMES).fit([fake_video(300, 0)])
    Z = p.transform(fake_video(300, 0))
    j = p.names_out.index("main_wrist_speed")
    assert Z[5, j] < 5                                        # 800 ne fait plus exploser l'échelle
    assert p.clip_["main_wrist_speed"] < 10


def test_missing_speed_becomes_train_mean():
    X = fake_video(100, 0)
    p = P.VideoFeatureProcessor(FEATURE_NAMES).fit([X])
    X2 = X.copy()
    X2[:, FEATURE_NAMES.index("motion_valid")] = 0            # aucune vitesse valide
    Z = p.transform(X2)
    for s in P.SPEED:
        assert np.all(Z[:, p.names_out.index(s)] == 0)       # 0 = moyenne du train, pas « immobile »


def test_stats_come_from_train_only():
    train, val = [fake_video(200, 0)], [fake_video(200, 9) * 50]
    p = P.VideoFeatureProcessor(FEATURE_NAMES).fit(train)
    mean_before = p.mean_.copy()
    p.transform(val[0])
    assert np.array_equal(mean_before, p.mean_)


def test_state_roundtrip():
    p = P.VideoFeatureProcessor(FEATURE_NAMES).fit([fake_video(200, 0)])
    q = P.VideoFeatureProcessor.from_state(p.state())
    X = fake_video(50, 3)
    assert np.allclose(p.transform(X), q.transform(X))


def test_rolling_nanmean():
    x = np.array([[1.0], [np.nan], [3.0], [5.0]])
    out = P.rolling_nanmean(x, 3)
    assert np.allclose(out[:, 0], [1.0, 2.0, 4.0, 4.0])
    assert np.isnan(P.rolling_nanmean(np.full((3, 1), np.nan), 3)).all()


def test_window_labels_and_margin():
    rec = Recording("k", "a", "t", 2000, "v.mp4", "v.wav", "2000-2009", "dev", 0,
                    solos=[Solo(start_s=5.0, end_s=10.0, instrument="sax")])
    y, m = window_labels(rec, n_windows=40, window_s=0.5, ignore_margin_s=1.0)
    t = (np.arange(40) + 0.5) * 0.5
    assert np.array_equal(y.astype(bool), (t >= 5) & (t < 10))
    assert not m[(np.abs(t - 5) < 1) | (np.abs(t - 10) < 1)].any()
    assert m[(t > 6.5) & (t < 8.5)].all() and m[t < 3].all()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"OK    {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests OK")
    sys.exit(1 if failed else 0)
