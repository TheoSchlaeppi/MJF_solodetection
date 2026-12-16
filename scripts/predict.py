"""CLI: a concert video -> timecodes of the solos + instrument of the soloist.

The video can be:
  - any .mp4 file: its features are computed (MERT, PANNs, YOLO-Pose + CLIP, a few minutes on GPU)
    and kept in outputs/predict_cache/;
  - the name of a dataset video: the features of the shared cache are used directly.

    .venv\\Scripts\\python.exe scripts/predict.py --run outputs/runs/bigru_mert_panns_video --video "C:\\...\\concert.mp4"
    .venv\\Scripts\\python.exe scripts/predict.py --run outputs/runs/bigru_mert_panns_video --video "Al Mouzon - Earth - ....mp4"

Prints a table and writes outputs/predictions/<video>.json and .csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from solodetection.data.dataset import load_raw  # noqa: E402
from solodetection.evaluation.metrics import is_intro_solo  # noqa: E402
from solodetection.inference.extract import extract_new_video  # noqa: E402
from solodetection.inference.predictor import DECODERS, Ensemble, format_time  # noqa: E402
from solodetection.utils.config import load_config  # noqa: E402
from solodetection.utils.paths import feature_file, features_root, repo_path  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder (outputs/runs/<name>)")
    p.add_argument("--video", required=True, help="path to an .mp4, or name of a dataset video")
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=str(repo_path("outputs/predictions")))
    p.add_argument("--decoder", choices=DECODERS, default="auto",
                   help="auto = semi-HMM if the run has semihmm_params.json, otherwise the rules")
    args = p.parse_args()

    cfg = load_config(args.config)
    ens = Ensemble(Path(args.run), args.device, args.decoder)
    print(f"Decoding: {ens.decoder}")
    path = Path(args.video)
    name = path.name
    shared = features_root(cfg["data"]["features_dir"]) if not path.is_file() else None
    if shared is not None and feature_file(shared, ens.video_input, name).exists():
        cache = shared
        print(f"Dataset video: features read from {cache}")
    elif path.is_file():
        cache = repo_path("outputs/predict_cache")
        print(f"New video: features computed in {cache} (skipped if already done)")
        extract_new_video(path, cache, cfg, args.device, ens.modalities, ens.video_input)
    else:
        raise SystemExit(f"Not found: neither a file nor a video in the feature cache: {args.video}")

    raw = load_raw(cache, name, ens.modalities, ens.video_input, ens.window_s)
    p_solo, p_inst = ens.probabilities(name, raw)
    segs = ens.segments(p_solo, p_inst)

    rows = [{"debut": format_time(s.start_s), "fin": format_time(s.end_s), "debut_s": round(s.start_s, 1),
             "fin_s": round(s.end_s, 1), "instrument": ens.families[s.family],
             "proba_instrument": round(s.family_probs[s.family], 3), "confiance_solo": round(s.confidence, 3),
             # at the very start of the video: intro or solo, cannot be decided (README, intro/solo rule)
             "type": "intro_solo" if is_intro_solo(s.start_s) else "solo"}
            for s in segs]
    print(f"\n{name}: {len(rows)} solo(s) detected ({len(p_solo) * ens.window_s / 60:.1f} min)")
    for i, r in enumerate(rows, 1):
        print(f"  {i:2d}. {r['debut']:>8} -> {r['fin']:>8}  {r['instrument']:10s} "
              f"(p instrument {r['proba_instrument']:.2f}, solo confidence {r['confiance_solo']:.2f})"
              + ("  [intro/solo: start of video]" if r["type"] == "intro_solo" else ""))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem
    (out / f"{stem}.json").write_text(json.dumps(
        {"video": name, "run": str(args.run), "decoder": ens.decoder, "decode_params": ens.params.to_dict(), "solos": rows,
         "families": ens.families, "segments_family_probs": [s.family_probs for s in segs]},
        ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / f"{stem}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["debut", "fin", "instrument"])
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out / (stem + '.json')} and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
