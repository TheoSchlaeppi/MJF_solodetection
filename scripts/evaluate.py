"""CLI: evaluation of a run (ensemble of its fold models) on the TEST split.

Run it only once, at the end, when all choices (modalities, hyperparameters) have been made on
cross-validation: otherwise the test set is no longer a test.

    .venv\\Scripts\\python.exe scripts/evaluate.py --run outputs/runs/bigru_mert_panns_video

Writes <run>/test_report.json and prints the metrics (see evaluation/report.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from solodetection.data.annotations import load_recordings  # noqa: E402
from solodetection.data.dataset import MODALITIES, load_raw, make_sequence, video_feature_names  # noqa: E402
from solodetection.evaluation.report import evaluate, summary  # noqa: E402
from solodetection.features.store import load_features  # noqa: E402
from solodetection.inference.predictor import DECODERS, Ensemble  # noqa: E402
from solodetection.utils.config import load_config  # noqa: E402
from solodetection.utils.paths import feature_file, features_root, repo_path  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder (outputs/runs/<name>)")
    p.add_argument("--config", default=str(repo_path("configs/default.yaml")))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--decoder", choices=DECODERS, default="auto",
                   help="auto = semi-HMM if the run has semihmm_params.json, otherwise the rules")
    args = p.parse_args()

    cfg = load_config(args.config)
    ens = Ensemble(Path(args.run), args.device, args.decoder)
    feat_dir = features_root(cfg["data"]["features_dir"])
    test = [r for r in load_recordings(repo_path("annotations/solos_timecodes_split.csv")) if r.split == "test"]
    print(f"{len(ens.members)} model(s) | {len(test)} test videos | decoding {ens.decoder} {ens.params.to_dict()}")

    items = []
    for r in test:
        raw = load_raw(feat_dir, r.video_filename, MODALITIES, ens.video_input, ens.window_s)
        ps, pi = ens.probabilities(r.video_filename, raw)
        # Annotated sequence (labels + raw features for the baseline), no model: no video processing.
        seq = make_sequence(r.video_filename, raw, [], None, r, ens.window_s)
        items.append((seq, ps, pi))

    names_in = video_feature_names(feat_dir, test[0].video_filename, ens.video_input)
    labels = load_features(feature_file(feat_dir, "panns/Cnn14", test[0].video_filename))[1]["labels"]
    report = evaluate(items, ens.params, ens.families, ens.window_s, labels, names_in, ens.segments)
    report["decoder"] = ens.decoder
    out = Path(args.run) / "test_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TEST\n" + summary(report))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
