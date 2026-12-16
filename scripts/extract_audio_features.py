"""CLI: extraction of audio features into the cache $MJF_DATA_ROOT/<features_dir>/.

The file list comes from the annotation CSV (video_filename column): only labelled recordings are
extracted, and the audio is read directly from the .mp4 videos. Features are independent of the
train/val/test split, which is applied later at training. A failing file does not stop the extraction:
the list of failures is printed at the end.

Example:
    python scripts/extract_audio_features.py --extractor mert --limit 1
    python scripts/extract_audio_features.py --extractor mert --split test
    python scripts/extract_audio_features.py --extractor mert --model m-a-p/MERT-v1-330M
    python scripts/extract_audio_features.py --extractor panns --limit 1
"""

import argparse
import sys
import unicodedata
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.features.store import save_features  # noqa: E402
from solodetection.utils.config import load_config  # noqa: E402
from solodetection.utils.paths import data_root, feature_file, repo_path  # noqa: E402


def find_files(directory: Path, names: list[str]) -> tuple[dict[str, Path], list[str]]:
    """Maps each file name of the CSV to a file under `directory` (subfolders included).

    Names are compared in Unicode NFC form: the same accent can be encoded differently depending
    on the OS that created the file (macOS often writes NFD).
    """
    def norm(s: str) -> str:
        return unicodedata.normalize("NFC", s)

    index = {norm(p.name): p for p in directory.rglob("*") if p.is_file()} if directory.is_dir() else {}
    found = {n: index[norm(n)] for n in names if norm(n) in index}
    missing = [n for n in names if norm(n) not in index]
    return found, missing


def select_recordings(args, cfg: dict):
    """CSV recordings to process and the path of their video."""
    root = data_root()
    recs = load_recordings(root / cfg["data"]["annotations_csv"])
    if args.split:
        recs = [r for r in recs if r.split == args.split]
    counts = Counter((r.split, r.fold) for r in recs)
    print(f"{len(recs)} records in the CSV:",
          ", ".join(f"{s}{'' if f is None else f' f{f}'}={n}" for (s, f), n in sorted(counts.items(), key=str)))

    # Audio is read directly from the .mp4 videos: the dataset's .mp4.wav files contain
    # AAC copied as is into a WAV container, which neither libsndfile nor ffmpeg decode cleanly.
    video_dir = root / cfg["data"]["videos_dir"]
    found, missing = find_files(video_dir, [r.video_filename for r in recs])
    if missing:
        print(f"WARNING: {len(missing)} CSV videos not found in {video_dir}:")
        for name in missing:
            print(f"  - {name}")
    recs = [r for r in recs if r.video_filename in found]
    if not recs:
        n_files = sum(1 for p in video_dir.rglob("*") if p.is_file()) if video_dir.is_dir() else 0
        where = f"{n_files} files in {video_dir}" if video_dir.is_dir() else f"{video_dir} does not exist"
        raise SystemExit(f"No CSV video found ({where}). "
                         f"Check MJF_DATA_ROOT in .env and videos_dir in {args.config}.")
    if args.limit:
        recs = recs[: args.limit]
    return root, recs, found


def build_mert(args, cfg: dict):
    from solodetection.features.audio.mert import MertConfig, MertExtractor

    model = args.model or cfg["audio"]["mert_model"]
    mert_cfg = MertConfig(
        model_name=model,
        revision=cfg["audio"].get("mert_revision") if model == cfg["audio"]["mert_model"] else None,
        window_s=cfg["data"]["window_s"],
        chunk_s=args.chunk_s,
        device=args.device,
    )
    extractor = MertExtractor(mert_cfg)
    print(f"Model {model} on {extractor.device}")
    return f"mert/{model.split('/')[-1]}", extractor, lambda path: {"emb": extractor.extract_file(path)}


def build_panns(args, cfg: dict):
    from solodetection.features.audio.panns import PannsConfig, PannsExtractor

    panns_cfg = PannsConfig(
        window_s=cfg["data"]["window_s"],
        context_s=cfg["audio"].get("panns_context_s", 2.0),
        device=args.device,
    )
    extractor = PannsExtractor(panns_cfg)
    print(f"PANNs Cnn14 on {extractor.device} (context {panns_cfg.context_s} s per window)")
    return extractor.name, extractor, extractor.extract_file


BUILDERS = {"mert": build_mert, "panns": build_panns}


def run(args, cfg: dict) -> None:
    root, recs, found = select_recordings(args, cfg)
    subdir, extractor, extract = BUILDERS[args.extractor](args, cfg)
    features_dir = root / cfg["data"]["features_dir"]

    failed = []
    for i, rec in enumerate(recs, 1):
        tag = f"[{i}/{len(recs)}] {rec.split}{'' if rec.fold is None else f' f{rec.fold}'}"
        out = feature_file(features_dir, subdir, rec.video_filename)
        if out.exists() and not args.overwrite:
            print(f"{tag} already done: {out.name}")
            continue
        try:
            arrays = extract(found[rec.video_filename])
        except RuntimeError as e:
            print(f"{tag} FAILED {rec.video_filename}\n{e}")
            failed.append(rec.video_filename)
            continue
        meta = {**extractor.metadata(), "source": rec.video_filename, "recording_key": rec.recording_key}
        save_features(out, arrays, meta)
        shapes = ", ".join(f"{k} {v.shape}" for k, v in arrays.items())
        print(f"{tag} {rec.video_filename} -> {shapes}")

    if failed:
        print(f"\n{len(failed)} file(s) failed:")
        for name in failed:
            print(f"  - {name}")
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=repo_path("configs/default.yaml"))
    parser.add_argument("--extractor", choices=sorted(BUILDERS), required=True)
    parser.add_argument("--model", default=None, help="MERT: HF model (default: the one in the config)")
    parser.add_argument("--split", choices=["dev", "test"], default=None, help="Extract only one split")
    parser.add_argument("--chunk-s", type=float, default=10.0, help="MERT: chunk duration (s)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=0, help="Process only N files (debug)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run(args, cfg)


if __name__ == "__main__":
    main()
