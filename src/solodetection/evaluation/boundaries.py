"""Solo boundaries evaluated apart from the segment F1, as in the Jazz Structure Dataset (Balke et al., TISMIR
2022): a predicted start (or end) is right if it falls within ± tolerance of an annotated start (end).

The F1 at IoU >= 0.5 mixes two errors: "solo missed" and "solo found but badly cut". Here only the boundaries are
looked at, starts and ends separately:
- `hit_rate`: one-to-one matching between predicted and annotated boundaries within ± tol (closest first, like
  mir_eval.segment.detection), hence precision, recall, F1;
- `signed_errors`: for each annotated boundary, the signed gap (predicted - annotated) to the closest predicted
  boundary. Negative = early, positive = late. Tells whether the model misses the START of the solo (start late).
"""

from __future__ import annotations

import numpy as np

TOLERANCES_S = (0.5, 3.0, 5.0)


def match_boundaries(pred: list[float], ref: list[float], tol: float) -> list[tuple[int, int]]:
    """Pairs (i predicted, j annotated) with |gap| <= tol, one-to-one, closest first."""
    pairs = sorted((abs(p - r), i, j) for i, p in enumerate(pred) for j, r in enumerate(ref) if abs(p - r) <= tol)
    used_p, used_r, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            out.append((i, j))
    return out


def hit_rate(pred: list[float], ref: list[float], tol: float) -> dict:
    """Counts for ONE video: {'tp', 'n_pred', 'n_ref'}."""
    return {"tp": len(match_boundaries(pred, ref, tol)), "n_pred": len(pred), "n_ref": len(ref)}


def signed_errors(pred: list[float], ref: list[float], max_s: float = 30.0) -> list[float | None]:
    """For each annotated boundary: predicted - annotated for the closest predicted boundary, None if none within ± max_s."""
    out = []
    for r in ref:
        d = [p - r for p in pred if abs(p - r) <= max_s]
        out.append(min(d, key=abs) if d else None)
    return out


def prf(stats: list[dict]) -> dict:
    tp = sum(s["tp"] for s in stats)
    n_pred, n_ref = sum(s["n_pred"] for s in stats), sum(s["n_ref"] for s in stats)
    return {"precision": tp / n_pred if n_pred else float("nan"),
            "recall": tp / n_ref if n_ref else float("nan"),
            "f1": 2 * tp / (n_pred + n_ref) if n_pred + n_ref else float("nan"),
            "tp": tp, "n_pred": n_pred, "n_ref": n_ref}


def error_profile(errors: list[float | None], tol: float = 3.0) -> dict:
    """Breakdown of the signed gaps: right (± tol), early, late, no boundary nearby."""
    e = [x for x in errors if x is not None]
    n = len(errors)
    return {"n": n,
            "ok": sum(abs(x) <= tol for x in e),
            "early": sum(x < -tol for x in e),
            "late": sum(x > tol for x in e),
            "none": n - len(e),
            "median_signed_s": float(np.median(e)) if e else float("nan"),
            "median_abs_s": float(np.median(np.abs(e))) if e else float("nan")}
