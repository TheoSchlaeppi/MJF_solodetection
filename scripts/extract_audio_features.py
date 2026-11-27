"""CLI : extraction des features audio vers le cache $MJF_DATA_ROOT/<features_dir>/.

Exemple :
    python scripts/extract_audio_features.py --extractor mert
    python scripts/extract_audio_features.py --extractor mert --model m-a-p/MERT-v1-330M --limit 2
"""

import argparse
from pathlib import Path

from solodetection.utils.config import load_config
from solodetection.utils.paths import data_root, repo_path

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac"}


def run_mert(args, cfg: dict) -> None:
    from solodetection.features.audio.mert import MertConfig, MertExtractor, save_embeddings

    root = data_root()
    audio_dir = root / cfg["data"]["audio_dir"]
    mert_cfg = MertConfig(
        model_name=args.model,
        window_s=cfg["data"]["window_s"],
        chunk_s=args.chunk_s,
        device=args.device,
    )
    out_dir = root / cfg["data"]["features_dir"] / "mert" / args.model.split("/")[-1]

    files = sorted(p for p in audio_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if args.limit:
        files = files[: args.limit]
    print(f"{len(files)} fichiers audio dans {audio_dir}")

    extractor = MertExtractor(mert_cfg)
    print(f"Modèle {args.model} sur {extractor.device}")
    for i, path in enumerate(files, 1):
        out = out_dir / path.relative_to(audio_dir).with_suffix(".npz")
        if out.exists() and not args.overwrite:
            print(f"[{i}/{len(files)}] déjà fait : {out.name}")
            continue
        emb = extractor.extract_file(path)
        save_embeddings(out, emb, {**extractor.metadata(), "source": path.name})
        print(f"[{i}/{len(files)}] {path.name} -> {emb.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=repo_path("configs/default.yaml"))
    parser.add_argument("--extractor", choices=["mert"], default="mert")
    parser.add_argument("--model", default=None, help="Modèle HF (défaut : celui du config)")
    parser.add_argument("--chunk-s", type=float, default=10.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=0, help="Ne traiter que N fichiers (debug)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.extractor == "mert":
        args.model = args.model or cfg["audio"]["mert_model"]
        run_mert(args, cfg)


if __name__ == "__main__":
    main()
