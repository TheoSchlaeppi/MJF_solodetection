"""CLI : extraction des features audio vers le cache $MJF_DATA_ROOT/<features_dir>/.

La liste des fichiers vient du CSV d'annotations (colonne audio_filename) : on
n'extrait que les enregistrements labellisés. Les features sont indépendantes du
découpage train/val/test, qui est appliqué plus tard à l'entraînement.

Exemple :
    python scripts/extract_audio_features.py --extractor mert --limit 1
    python scripts/extract_audio_features.py --extractor mert --split test
    python scripts/extract_audio_features.py --extractor mert --model m-a-p/MERT-v1-330M
"""

import argparse
import unicodedata
from collections import Counter
from pathlib import Path

from solodetection.data.annotations import load_recordings
from solodetection.utils.config import load_config
from solodetection.utils.paths import data_root, feature_file, repo_path


def find_audio_files(audio_dir: Path, names: list[str]) -> tuple[dict[str, Path], list[str]]:
    """Associe chaque audio_filename du CSV à un fichier sous audio_dir (sous-dossiers compris).

    Les noms sont comparés en forme Unicode NFC : un même accent peut être encodé
    différemment selon l'OS qui a créé le fichier (macOS écrit souvent en NFD).
    """
    def norm(s: str) -> str:
        return unicodedata.normalize("NFC", s)

    index = {norm(p.name): p for p in audio_dir.rglob("*") if p.is_file()} if audio_dir.is_dir() else {}
    found = {n: index[norm(n)] for n in names if norm(n) in index}
    missing = [n for n in names if norm(n) not in index]
    return found, missing


def run_mert(args, cfg: dict) -> None:
    from solodetection.features.audio.mert import MertConfig, MertExtractor, save_embeddings

    recs = load_recordings(repo_path(cfg["data"]["annotations_csv"]))
    if args.split:
        recs = [r for r in recs if r.split == args.split]
    counts = Counter((r.split, r.fold) for r in recs)
    print(f"{len(recs)} enregistrements dans le CSV :",
          ", ".join(f"{s}{'' if f is None else f' f{f}'}={n}" for (s, f), n in sorted(counts.items(), key=str)))

    root = data_root()
    audio_dir = root / cfg["data"]["audio_dir"]
    found, missing = find_audio_files(audio_dir, [r.audio_filename for r in recs])
    if missing:
        print(f"ATTENTION : {len(missing)} fichiers du CSV introuvables dans {audio_dir} :")
        for name in missing:
            print(f"  - {name}")
    recs = [r for r in recs if r.audio_filename in found]
    if not recs:
        n_files = sum(1 for p in audio_dir.rglob("*") if p.is_file()) if audio_dir.is_dir() else 0
        where = f"{n_files} fichiers dans {audio_dir}" if audio_dir.is_dir() else f"{audio_dir} n'existe pas"
        raise SystemExit(f"Aucun fichier audio du CSV trouvé ({where}). "
                         f"Vérifier MJF_DATA_ROOT dans .env et audio_dir dans {args.config}.")
    if args.limit:
        recs = recs[: args.limit]

    mert_cfg = MertConfig(
        model_name=args.model,
        window_s=cfg["data"]["window_s"],
        chunk_s=args.chunk_s,
        device=args.device,
    )
    features_dir = root / cfg["data"]["features_dir"]
    extractor_name = f"mert/{args.model.split('/')[-1]}"

    extractor = MertExtractor(mert_cfg)
    print(f"Modèle {args.model} sur {extractor.device}")
    for i, rec in enumerate(recs, 1):
        out = feature_file(features_dir, extractor_name, rec.audio_filename)
        if out.exists() and not args.overwrite:
            print(f"[{i}/{len(recs)}] déjà fait : {out.name}")
            continue
        emb = extractor.extract_file(found[rec.audio_filename])
        meta = {**extractor.metadata(), "source": rec.audio_filename, "recording_key": rec.recording_key}
        save_embeddings(out, emb, meta)
        print(f"[{i}/{len(recs)}] {rec.split}{'' if rec.fold is None else f' f{rec.fold}'} "
              f"{rec.audio_filename} -> {emb.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=repo_path("configs/default.yaml"))
    parser.add_argument("--extractor", choices=["mert"], default="mert")
    parser.add_argument("--model", default=None, help="Modèle HF (défaut : celui du config)")
    parser.add_argument("--split", choices=["dev", "test"], default=None, help="N'extraire qu'un split")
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
