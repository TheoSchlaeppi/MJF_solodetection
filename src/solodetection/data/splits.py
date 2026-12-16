"""Train/val/test split from the `split` and `fold` columns of the CSV.

The split itself (stratified by period, grouped by recording_key, i.e. by song) is computed once by scripts/make_splits.ps1
and stored in solos_timecodes_split.csv. Here it is only read:
  - test  : split == "test" (never used during development)
  - val   : split == "dev" and fold == val_fold
  - train : the other dev folds, + split == "train" (added data, e.g. MJF songs from YouTube):
            always in train, never in validation, so the validation folds stay comparable
  - exclu : excluded video (truncated file, undecidable annotation), in no group

Features are extracted for all files independently of the split (the extractors are frozen,
so there is no leak): changing fold requires no re-extraction.
"""

from __future__ import annotations

from solodetection.data.annotations import Recording


def dev_folds(recs: list[Recording]) -> list[int]:
    return sorted({r.fold for r in recs if r.split == "dev" and r.fold is not None})


def split_recordings(
    recs: list[Recording], val_fold: int | None
) -> dict[str, list[Recording]]:
    """Returns {'train', 'val', 'test'}. val_fold=None -> the whole dev set in train (final training)."""
    unknown = {r.split for r in recs} - {"dev", "train", "test", "exclu"}
    if unknown:
        raise ValueError(f"Unknown split values: {unknown}")
    if val_fold is not None and val_fold not in dev_folds(recs):
        raise ValueError(f"Fold {val_fold} not found (folds: {dev_folds(recs)})")
    out = {"train": [], "val": [], "test": []}
    for r in recs:
        if r.split == "exclu":
            continue
        if r.split == "test":
            out["test"].append(r)
        elif r.split == "dev" and val_fold is not None and r.fold == val_fold:
            out["val"].append(r)
        else:
            out["train"].append(r)
    return out
