"""Vecteurs « qui est à l'image » : visage ArcFace + corps DINOv2 de la personne principale.

Pour chaque vidéo : la personne principale vient des squelettes déjà extraits (features/pose/) ; ~2 images
par seconde sont décodées et découpées autour d'elle ; on garde son vecteur de visage (si un visage est
visible) et son vecteur de corps. Aucune image n'est enregistrée :
    data/features/person_id/arcface_dinov2/<vidéo>.npz
        time_s, frame, box_xyxyn, area, shot         image échantillonnée et personne principale
        face_emb (N, 512) float16, face_ok, face_score, face_px    ArcFace (buffalo_l)
        body_emb (N, 768) float16                    DINOv2 (facebook/dinov2-base)
Les identités (musicien A, B, ...) sont regroupées ensuite, sans relire les vidéos, et deviennent la
modalité « pid » du modèle (scripts/train.py --modalities mert,panns,video,pid) ; diagnostic rapide :
scripts/person_id_report.py.

Les vidéos sont lues dans $MJF_DATA_ROOT/<data.videos_dir>. Poids téléchargés au premier lancement dans
weights/ (ignoré par git) : InsightFace buffalo_l (~300 Mo, usage recherche non commercial) et DINOv2 (~350 Mo).

    MJF_DATA_ROOT=... .venv/bin/python scripts/extract_person_id.py                 # toutes les vidéos (99)
    MJF_DATA_ROOT=... .venv/bin/python scripts/extract_person_id.py --videos pilot  # 11 vidéos, pour un essai
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from pilot_person_embeddings import default_device, pilot_videos  # noqa: E402
from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.features.video.identity import plan_samples  # noqa: E402
from solodetection.features.video.person_id import (  # noqa: E402
    BODY_MODEL, FACE_MODEL, BodyEmbedder, FaceEmbedder, extract_person_vectors)
from solodetection.features.video.pose_tracking import load_tracks  # noqa: E402
from solodetection.utils.paths import data_root, feature_file, features_root, repo_path  # noqa: E402

EXTRACTOR = "person_id/arcface_dinov2"


def video_list(which: str) -> list[str]:
    if which == "pilot":
        return pilot_videos()
    recs = load_recordings(repo_path("annotations/solos_timecodes_split.csv"))
    return [r.video_filename for r in recs if which == "all" or r.split == "dev"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    p.add_argument("--videos", choices=("all", "dev", "pilot"), default="all")
    p.add_argument("--device", default=None, help="DINOv2 : mps, cuda, cpu (défaut : le meilleur disponible)")
    p.add_argument("--every-s", type=float, default=0.5, help="une image analysée toutes les N secondes")
    p.add_argument("--det-size", type=int, default=320, help="résolution du détecteur de visages")
    p.add_argument("--face-coreml", action="store_true", help="visages sur CoreML (défaut : CPU, plus sûr)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    videos_dir = data_root() / cfg["data"]["videos_dir"]
    feat_dir = features_root(cfg["data"]["features_dir"])
    out_dir = feat_dir / EXTRACTOR
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or default_device()
    names = video_list(args.videos)
    print(f"{len(names)} vidéo(s) | visage {FACE_MODEL} | corps {BODY_MODEL} sur {device} | "
          f"une image toutes les {args.every_s:g} s")

    face = FaceEmbedder(det_size=args.det_size, coreml=args.face_coreml)
    body = BodyEmbedder(device=device)
    failed = []
    for i, name in enumerate(names, 1):
        out = feature_file(feat_dir, EXTRACTOR, name)
        if out.exists() and not args.overwrite:
            print(f"[{i}/{len(names)}] déjà fait : {out.name}")
            continue
        src, pose = videos_dir / name, feature_file(feat_dir, "pose", name)
        if not src.is_file():
            failed.append((name, "vidéo introuvable dans MJF_DATA_ROOT")); continue
        if not pose.is_file():
            failed.append((name, "squelettes introuvables (features/pose)")); continue
        t0 = time.time()
        plan = plan_samples(load_tracks(pose), every_s=args.every_s)
        v = extract_person_vectors(src, plan, face, body)
        keep = v.pop("keep")
        np.savez_compressed(out, **{k: a[keep] for k, a in plan.items()}, **v,
                            face_model=FACE_MODEL, body_model=BODY_MODEL, every_s=args.every_s)
        print(f"[{i}/{len(names)}] {Path(name).stem[:55]} : {len(keep)} images, "
              f"visage sur {v['face_ok'].mean() * 100 if len(keep) else 0:.0f} % | {time.time() - t0:.0f} s")
    for name, why in failed:
        print(f"ÉCHEC {name} : {why}")
    print(f"Vecteurs dans {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
