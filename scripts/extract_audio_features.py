"""CLI : extraction des features audio vers le cache $MJF_DATA_ROOT/<features_dir>/.

La liste des fichiers vient du CSV d'annotations (colonne video_filename) : on
n'extrait que les enregistrements labellisés, et l'audio est lu directement dans
les vidéos .mp4. Les features sont indépendantes du découpage train/val/test,
qui est appliqué plus tard à l'entraînement. Un fichier en échec n'arrête pas
l'extraction : la liste des échecs est affichée à la fin.

Exemple :
    python scripts/extract_audio_features.py --extractor mert --limit 1
    python scripts/extract_audio_features.py --extractor mert --split test
    python scripts/extract_audio_features.py --extractor mert --model m-a-p/MERT-v1-330M
    python scripts/extract_audio_features.py --extractor panns --limit 1
"""

import argparse
import unicodedata
from collections import Counter
from pathlib import Path

from solodetection.data.annotations import load_recordings
from solodetection.features.store import save_features
from solodetection.utils.config import load_config
from solodetection.utils.paths import data_root, feature_file, repo_path


def find_files(directory: Path, names: list[str]) -> tuple[dict[str, Path], list[str]]:
    """Associe chaque nom de fichier du CSV à un fichier sous `directory` (sous-dossiers compris).

    Les noms sont comparés en forme Unicode NFC : un même accent peut être encodé
    différemment selon l'OS qui a créé le fichier (macOS écrit souvent en NFD).
    """
    def norm(s: str) -> str:
        return unicodedata.normalize("NFC", s)

    index = {norm(p.name): p for p in directory.rglob("*") if p.is_file()} if directory.is_dir() else {}
    found = {n: index[norm(n)] for n in names if norm(n) in index}
    missing = [n for n in names if norm(n) not in index]
    return found, missing


def select_recordings(args, cfg: dict):
    """Enregistrements du CSV à traiter et chemin de leur vidéo."""
    root = data_root()
    recs = load_recordings(root / cfg["data"]["annotations_csv"])
    if args.split:
        recs = [r for r in recs if r.split == args.split]
    counts = Counter((r.split, r.fold) for r in recs)
    print(f"{len(recs)} enregistrements dans le CSV :",
          ", ".join(f"{s}{'' if f is None else f' f{f}'}={n}" for (s, f), n in sorted(counts.items(), key=str)))

    # L'audio est lu directement dans les vidéos .mp4 : les .mp4.wav du dataset contiennent
    # de l'AAC copié tel quel dans un conteneur WAV, que ni libsndfile ni ffmpeg ne décodent proprement.
    video_dir = root / cfg["data"]["videos_dir"]
    found, missing = find_files(video_dir, [r.video_filename for r in recs])
    if missing:
        print(f"ATTENTION : {len(missing)} vidéos du CSV introuvables dans {video_dir} :")
        for name in missing:
            print(f"  - {name}")
    recs = [r for r in recs if r.video_filename in found]
    if not recs:
        n_files = sum(1 for p in video_dir.rglob("*") if p.is_file()) if video_dir.is_dir() else 0
        where = f"{n_files} fichiers dans {video_dir}" if video_dir.is_dir() else f"{video_dir} n'existe pas"
        raise SystemExit(f"Aucune vidéo du CSV trouvée ({where}). "
                         f"Vérifier MJF_DATA_ROOT dans .env et videos_dir dans {args.config}.")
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
    print(f"Modèle {model} sur {extractor.device}")
    return f"mert/{model.split('/')[-1]}", extractor, lambda path: {"emb": extractor.extract_file(path)}


def build_panns(args, cfg: dict):
    from solodetection.features.audio.panns import PannsConfig, PannsExtractor

    panns_cfg = PannsConfig(
        window_s=cfg["data"]["window_s"],
        context_s=cfg["audio"].get("panns_context_s", 2.0),
        device=args.device,
    )
    extractor = PannsExtractor(panns_cfg)
    print(f"PANNs Cnn14 sur {extractor.device} (contexte {panns_cfg.context_s} s par fenêtre)")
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
            print(f"{tag} déjà fait : {out.name}")
            continue
        try:
            arrays = extract(found[rec.video_filename])
        except RuntimeError as e:
            print(f"{tag} ÉCHEC {rec.video_filename}\n{e}")
            failed.append(rec.video_filename)
            continue
        meta = {**extractor.metadata(), "source": rec.video_filename, "recording_key": rec.recording_key}
        save_features(out, arrays, meta)
        shapes = ", ".join(f"{k} {v.shape}" for k, v in arrays.items())
        print(f"{tag} {rec.video_filename} -> {shapes}")

    if failed:
        print(f"\n{len(failed)} fichier(s) en échec :")
        for name in failed:
            print(f"  - {name}")
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=repo_path("configs/default.yaml"))
    parser.add_argument("--extractor", choices=sorted(BUILDERS), required=True)
    parser.add_argument("--model", default=None, help="MERT : modèle HF (défaut : celui du config)")
    parser.add_argument("--split", choices=["dev", "test"], default=None, help="N'extraire qu'un split")
    parser.add_argument("--chunk-s", type=float, default=10.0, help="MERT : durée des morceaux (s)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=0, help="Ne traiter que N fichiers (debug)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run(args, cfg)


if __name__ == "__main__":
    main()
