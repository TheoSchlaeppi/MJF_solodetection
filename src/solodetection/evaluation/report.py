"""Rapport d'évaluation sur un ensemble de vidéos annotées (validation ou test).

Pour chaque vidéo : p(solo), p(instrument) du modèle + solos annotés. Le rapport contient :
  frame        métriques par fenêtre (AUC, AP, F1 à 0,5)
  segments     solos détectés vs annotés (IoU >= 0,5) : précision, rappel, F1, F1 avec le bon
               instrument, erreur médiane sur le début / la fin
  instrument   sur les solos ANNOTÉS : tête apprise vs baseline zero-shot (PANNs + CLIP)
  per_video    détail par vidéo
"""

from __future__ import annotations

import numpy as np

from solodetection.baselines.zero_shot import audio_family_probs, video_family_probs, zero_shot_family
from solodetection.data.dataset import Sequence, gt_segments
from solodetection.evaluation.metrics import aggregate_segments, frame_metrics, instrument_metrics, match_segments
from solodetection.inference.postprocess import DecodeParams, decode


def evaluate(items: list[tuple[Sequence, np.ndarray, np.ndarray]], params: DecodeParams, families: list[str],
             window_s: float = 0.5, panns_labels: list[str] | None = None,
             video_names: list[str] | None = None, decode_fn=None) -> dict:
    """items : [(séquence annotée, p_solo (T,), p_inst (T, K))].
    decode_fn(p_solo, p_inst) -> solos ; None = règles de postprocess.decode avec `params`."""
    K = len(families)
    P = np.concatenate([p for _, p, _ in items])
    Y = np.concatenate([s.y[: len(p)] for s, p, _ in items])
    M = np.concatenate([s.mask[: len(p)] for s, p, _ in items])

    seg_stats, per_video = [], []
    true, learned, zshot = [], [], []
    for seq, ps, pi in items:
        gt = gt_segments(seq.rec)
        pred = decode_fn(ps, pi) if decode_fn else decode(ps, pi, window_s, params)
        st = match_segments(pred, gt)
        seg_stats.append(st)
        per_video.append({"video": seq.name, "n_gt": st["n_gt"], "n_pred": st["n_pred"], "tp": st["tp"],
                          "tp_inst": st["tp_inst"]})

        a_fam = (audio_family_probs(seq.extra["panns_probs"][: len(ps)], panns_labels)
                 if panns_labels and "panns_probs" in seq.extra else None)
        v_fam = (video_family_probs(seq.extra["video_raw"][: len(ps)], video_names)
                 if video_names and "video_raw" in seq.extra else None)
        for start, end, fam in gt:
            a, b = int(start / window_s), min(len(ps), int(np.ceil(end / window_s)))
            if b <= a:
                continue
            true.append(fam)
            learned.append(int(pi[a:b].mean(0).argmax()))
            if a_fam is not None or v_fam is not None:
                zshot.append(zero_shot_family(a_fam, v_fam, slice(a, b)))

    report = {
        "frame": frame_metrics(P, Y, M),
        "segments": aggregate_segments(seg_stats),
        "instrument": {"families": list(families), "learned": instrument_metrics(true, learned, K)},
        "decode_params": params.to_dict(),
        "per_video": per_video,
    }
    if len(zshot) == len(true) and zshot:
        report["instrument"]["zero_shot"] = instrument_metrics(true, zshot, K)
    return report


def summary(report: dict) -> str:
    f, s, i = report["frame"], report["segments"], report["instrument"]
    lines = [
        f"  Fenêtres : AUC {f['auc']:.3f} | AP {f['ap']:.3f} | F1 {f['f1']:.3f}",
        f"  Solos    : F1 {s['f1']:.3f} (précision {s['precision']:.3f}, rappel {s['recall']:.3f}) | "
        f"F1 avec instrument {s['f1_inst']:.3f} | {s['tp']}/{s['n_gt']} trouvés, {s['n_pred']} prédits",
        f"             erreur médiane début {s['onset_err_median_s']:.1f} s, fin {s['offset_err_median_s']:.1f} s",
        f"  Avec la règle intro/solo : F1 {s['f1_intro']:.3f} | F1 avec instrument {s['f1_inst_intro']:.3f} | "
        f"{s['n_intro']} solo(s) prédit(s) au début non compté(s) comme fausse alarme",
        f"  Instrument (sur les solos annotés) : appris {i['learned']['acc']:.3f} "
        f"(équilibré {i['learned']['balanced_acc']:.3f})",
    ]
    if "zero_shot" in i:
        z = i["zero_shot"]
        lines[-1] += f" | zero-shot {z['acc']:.3f} (équilibré {z['balanced_acc']:.3f})"
    return "\n".join(lines)
