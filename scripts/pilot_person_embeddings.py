"""Pilote « qui joue ? » (1/2) : embeddings CLIP de la personne principale, sur quelques vidéos.

Par défaut : les vidéos de DEV qui contiennent deux solos consécutifs du même instrument (écart <= 20 s),
la cible du pilote. Le test n'est jamais traité.

Pour chaque vidéo : la personne principale vient des squelettes déjà extraits (features/pose/), seules
~2 images par seconde sont décodées, découpées autour de cette personne et passées dans CLIP. Seuls les
embeddings sont enregistrés (aucune image) :
    data/features/person_clip/ViT-B-32/<vidéo>.npz   time_s, frame, box_xyxyn, area, shot, emb (N, 512) float16
(même rangement que mert/MERT-v1-95M, panns/Cnn14 : <extracteur>/<modèle>/<vidéo>.npz)

Les vidéos sont lues dans $MJF_DATA_ROOT/<data.videos_dir> (voir .env.example), hors du repo.
Ensuite : scripts/pilot_identity_report.py (ne lit que ces .npz).

    .venv/bin/python scripts/pilot_person_embeddings.py              # les vidéos du pilote
    .venv/bin/python scripts/pilot_person_embeddings.py --device cpu
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.instruments import family_index  # noqa: E402
from solodetection.features.video.identity import ClipEmbedder, embed_samples, plan_samples  # noqa: E402
from solodetection.features.video.pose_tracking import load_tracks  # noqa: E402
from solodetection.utils.paths import data_root, feature_file, features_root, repo_path  # noqa: E402

EXTRACTOR = "person_clip/ViT-B-32"   # dossier dans features/ (embedding CLIP de la personne principale)
PAIR_GAP_S = 20.0


def pilot_videos(max_gap_s: float = PAIR_GAP_S) -> list[str]:
    """Vidéos de dev avec deux solos consécutifs de la même famille d'instrument, écart <= max_gap_s."""
    out = []
    for r in load_recordings(repo_path("annotations/solos_timecodes_split.csv")):
        if r.split != "dev":
            continue
        ss = sorted(r.solos, key=lambda s: s.start_s)
        if any(0 <= b.start_s - a.end_s <= max_gap_s and family_index(a.instrument) == family_index(b.instrument)
               for a, b in zip(ss, ss[1:])):
            out.append(r.video_filename)
    return out


def default_device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    p.add_argument("--device", default=None, help="mps, cuda, cpu (défaut : le meilleur disponible)")
    p.add_argument("--every-s", type=float, default=0.5, help="une image analysée toutes les N secondes")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    videos_dir = data_root() / cfg["data"]["videos_dir"]
    feat_dir = features_root(cfg["data"]["features_dir"])
    device = args.device or default_device()
    names = pilot_videos()
    out_dir = feat_dir / EXTRACTOR
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(names)} vidéo(s) du pilote | une image toutes les {args.every_s:g} s | device {device}")

    embed = ClipEmbedder(device=device)
    failed = []
    for i, name in enumerate(names, 1):
        out = feature_file(feat_dir, EXTRACTOR, name)
        if out.exists() and not args.overwrite:
            print(f"[{i}/{len(names)}] déjà fait : {out.name}")
            continue
        src = videos_dir / name
        pose = feature_file(feat_dir, "pose", name)
        if not src.is_file():
            failed.append((name, "vidéo introuvable dans MJF_DATA_ROOT")); continue
        if not pose.is_file():
            failed.append((name, "squelettes introuvables (features/pose)")); continue
        t0 = time.time()
        plan = plan_samples(load_tracks(pose), every_s=args.every_s)
        keep, E = embed_samples(src, plan, embed)
        np.savez_compressed(out, emb=E, **{k: v[keep] for k, v in plan.items()})
        print(f"[{i}/{len(names)}] {Path(name).stem[:60]} : {len(keep)} images | {time.time() - t0:.0f} s")
    for name, why in failed:
        print(f"ÉCHEC {name} : {why}")
    print(f"Embeddings dans {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
