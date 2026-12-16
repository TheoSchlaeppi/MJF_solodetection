"""Métriques par fenêtre et par segment de solo.

- Par fenêtre (les fenêtres masquées, à ±1 s d'une borne, sont ignorées) : AUC, précision moyenne (AP), F1.
- Par segment : un solo prédit et un solo annoté se correspondent si leur IoU (intersection / union
  en temps) est >= 0,5 ; appariement un-à-un, plus grand IoU d'abord. On en déduit précision, rappel,
  F1, l'erreur sur le début et la fin, et `f1_inst` (le segment compte seulement si l'instrument est bon).
- Instrument seul (`instrument_metrics`) : sur les solos ANNOTÉS (segmentation parfaite), pour juger la
  tête instrument indépendamment de la détection.
"""

from __future__ import annotations

import numpy as np


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata

    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float("nan")
    r = rankdata(scores)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(scores: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    if not y.any():
        return float("nan")
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = y[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].mean())


def frame_metrics(p: np.ndarray, y: np.ndarray, mask: np.ndarray, threshold: float = 0.5) -> dict:
    p, y = np.asarray(p)[mask], np.asarray(y)[mask].astype(bool)
    pred = p >= threshold
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    return {"auc": auc(p, y), "ap": average_precision(p, y), "f1": _f1(tp, fp, fn),
            "acc": float((pred == y).mean()) if len(y) else float("nan")}


def _f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")


def iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


# Règle « intro/solo » (voir README, « Deux scores : strict et avec la règle intro/solo ») : un solo prédit qui
# COMMENCE dans les INTRO_START_S premières secondes de la vidéo et ne touche AUCUN solo annoté n'est pas compté comme
# fausse alarme dans le score « avec intros » (intro qu'on peut confondre avec un solo, ou solo non annoté).
# Le score strict ne change pas et reste celui qui sert à régler le décodage.
INTRO_START_S = 15.0


def is_intro_solo(start_s: float, intro_s: float = INTRO_START_S) -> bool:
    """Un solo prédit qui commence au tout début de la vidéo : étiqueté « intro_solo » en sortie."""
    return start_s <= intro_s


def match_segments(pred, gt, min_iou: float = 0.5, intro_s: float = INTRO_START_S) -> dict:
    """pred : segments prédits (objets avec start_s, end_s, family) ; gt : [(début, fin, famille)].
    n_intro : solos prédits non appariés, qui commencent avant intro_s et ne chevauchent aucun solo annoté
    (comptés dans n_pred pour le score strict, retirés pour le score « avec intros »)."""
    pairs = sorted(((iou((p.start_s, p.end_s), g[:2]), i, j)
                    for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    used_p, used_g, matches = set(), set(), []
    for v, i, j in pairs:
        if v < min_iou:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((i, j))
    n_intro = sum(1 for i, p in enumerate(pred)
                  if i not in used_p and is_intro_solo(p.start_s, intro_s)
                  and not any(min(p.end_s, g[1]) > max(p.start_s, g[0]) for g in gt))
    return {
        "n_pred": len(pred), "n_gt": len(gt), "tp": len(matches), "n_intro": n_intro,
        "tp_inst": sum(pred[i].family == gt[j][2] for i, j in matches),
        "onset_err": [abs(pred[i].start_s - gt[j][0]) for i, j in matches],
        "offset_err": [abs(pred[i].end_s - gt[j][1]) for i, j in matches],
    }


def aggregate_segments(stats: list[dict]) -> dict:
    tp = sum(s["tp"] for s in stats)
    tpi = sum(s["tp_inst"] for s in stats)
    n_pred, n_gt = sum(s["n_pred"] for s in stats), sum(s["n_gt"] for s in stats)
    n_intro = sum(s.get("n_intro", 0) for s in stats)
    n_pred_i = n_pred - n_intro   # score « avec intros » : les intro/solo ne sont pas des fausses alarmes
    on = [e for s in stats for e in s["onset_err"]]
    off = [e for s in stats for e in s["offset_err"]]
    return {
        "precision": tp / n_pred if n_pred else float("nan"),
        "recall": tp / n_gt if n_gt else float("nan"),
        "f1": _f1(tp, n_pred - tp, n_gt - tp),
        "f1_inst": _f1(tpi, n_pred - tpi, n_gt - tpi),
        "inst_acc_matched": tpi / tp if tp else float("nan"),
        "onset_err_median_s": float(np.median(on)) if on else float("nan"),
        "offset_err_median_s": float(np.median(off)) if off else float("nan"),
        "n_pred": n_pred, "n_gt": n_gt, "tp": tp,
        "n_intro": n_intro,
        "precision_intro": tp / n_pred_i if n_pred_i else float("nan"),
        "f1_intro": _f1(tp, n_pred_i - tp, n_gt - tp),
        "f1_inst_intro": _f1(tpi, n_pred_i - tpi, n_gt - tpi),
    }


def instrument_metrics(true: list[int], pred: list[int], n_classes: int) -> dict:
    """Exactitude, exactitude équilibrée (moyenne du rappel par classe présente) et matrice de confusion."""
    true, pred = np.asarray(true, int), np.asarray(pred, int)
    cm = np.zeros((n_classes, n_classes), int)
    for t, p in zip(true, pred):
        cm[t, p] += 1
    present = cm.sum(1) > 0
    recall = np.diag(cm)[present] / cm.sum(1)[present]
    return {"acc": float((true == pred).mean()) if len(true) else float("nan"),
            "balanced_acc": float(recall.mean()) if present.any() else float("nan"),
            "n": int(len(true)), "confusion": cm.tolist()}
