"""Traitement des 24 features vidéo brutes avant le modèle.

Les statistiques (seuils, moyennes, écarts-types) sont apprises sur le TRAIN uniquement (`fit`),
puis appliquées telles quelles à la validation et au test (`transform`) : aucune fuite.

Étapes, dans l'ordre :
  1. retirer les features sans signal (zoom_rate, main_id_stable : AUC 0,50 partout) ;
  2. valeurs manquantes : vitesses inconnues quand motion_valid = 0 (« pas d'info » ≠ « immobile ») ;
  3. vitesses : coupure au 99e percentile du train puis log(1 + x) ; comptages : log(1 + x) ;
  4. contexte : moyennes glissantes centrées sur 4 s et 16 s des 8 features les plus utiles
     (un solo dure ~1 min : la tendance compte plus que l'instant) ;
  5. normalisation : moyenne 0, écart-type 1 (stats du train) ; une valeur manquante devient 0,
     c'est-à-dire la moyenne du train. Les features binaires (cut_in_window) restent 0/1.

24 features brutes -> 22 de base + 8 x 2 de contexte = 38 colonnes.
"""

from __future__ import annotations

import numpy as np

DROP = ("zoom_rate", "main_id_stable")
SPEED = ("main_wrist_speed", "wrist_speed_max", "main_wrist_asym")
COUNTS = ("n_persons", "n_moving_persons")
BINARY = ("cut_in_window",)
CONTEXT = (
    "main_person_has_inst", "main_area", "main_dominance", "inst_saxophone",
    "inst_cuivres", "n_persons", "n_moving_persons", "main_wrist_speed",
)
CONTEXT_S = (4.0, 16.0)
CLIP_PERCENTILE = 99.0


def rolling_nanmean(x: np.ndarray, size: int) -> np.ndarray:
    """Moyenne glissante centrée sur `size` lignes (axe 0), en ignorant les NaN.

    Aux bords, la fenêtre est tronquée. NaN si toutes les valeurs de la fenêtre sont NaN.
    """
    x = np.asarray(x, dtype=np.float64)
    if size <= 1:
        return x.copy()
    T = len(x)
    ok = ~np.isnan(x)
    csum = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(np.where(ok, x, 0.0), axis=0)])
    ccnt = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(ok, axis=0)])
    lo = np.clip(np.arange(T) - size // 2, 0, T)
    hi = np.clip(np.arange(T) - size // 2 + size, 0, T)
    s, n = csum[hi] - csum[lo], ccnt[hi] - ccnt[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


class VideoFeatureProcessor:
    """fit(vidéos du train) puis transform(une vidéo) -> (fenêtres, 38) prêt pour le modèle."""

    def __init__(self, names: list[str], window_s: float = 0.5,
                 drop=DROP, context=CONTEXT, context_s=CONTEXT_S):
        self.names_in = list(names)
        self.window_s = float(window_s)
        self.drop = [d for d in drop if d in self.names_in]
        self.base_names = [n for n in self.names_in if n not in self.drop]
        self.context = [c for c in context if c in self.base_names]
        self.context_s = [float(s) for s in context_s]
        self.names_out = self.base_names + [
            f"{c}_ctx{int(s)}s" for s in self.context_s for c in self.context
        ]
        self.clip_: dict[str, float] = {}
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    # --- étapes -----------------------------------------------------------------------
    def _base(self, X: np.ndarray) -> np.ndarray:
        """Étapes 1 à 3 : (T, 24) brut -> (T, 22) avec NaN pour les valeurs manquantes."""
        X = np.asarray(X, dtype=np.float64).copy()
        col = {n: j for j, n in enumerate(self.names_in)}
        if "motion_valid" in col:
            no_motion = X[:, col["motion_valid"]] <= 0
            for s in SPEED:
                if s in col:
                    X[no_motion, col[s]] = np.nan
        for s in SPEED:
            if s in col:
                X[:, col[s]] = np.log1p(np.clip(X[:, col[s]], 0.0, self.clip_.get(s, np.inf)))
        for c in COUNTS:
            if c in col:
                X[:, col[c]] = np.log1p(np.clip(X[:, col[c]], 0.0, None))
        return X[:, [col[n] for n in self.base_names]]

    def _features(self, X: np.ndarray) -> np.ndarray:
        """Étapes 1 à 4 : (T, 24) brut -> (T, 38), pas encore normalisé."""
        B = self._base(X)
        ctx_idx = [self.base_names.index(c) for c in self.context]
        parts = [B] + [rolling_nanmean(B[:, ctx_idx], max(1, round(s / self.window_s)))
                       for s in self.context_s]
        return np.concatenate(parts, axis=1)

    # --- API ------------------------------------------------------------------------------
    def fit(self, Xs: list[np.ndarray]) -> "VideoFeatureProcessor":
        """Apprend les seuils et la normalisation sur les vidéos du TRAIN uniquement."""
        raw = np.concatenate([np.asarray(X, dtype=np.float64) for X in Xs], axis=0)
        col = {n: j for j, n in enumerate(self.names_in)}
        valid = raw[:, col["motion_valid"]] > 0 if "motion_valid" in col else np.ones(len(raw), bool)
        for s in SPEED:
            if s in col:
                v = raw[valid, col[s]]
                self.clip_[s] = float(np.percentile(v, CLIP_PERCENTILE)) if v.size else np.inf
        F = np.concatenate([self._features(X) for X in Xs], axis=0)
        mean, std = np.nanmean(F, axis=0), np.nanstd(F, axis=0)
        for j, n in enumerate(self.names_out):
            if n in BINARY:
                mean[j], std[j] = 0.0, 1.0
        self.mean_ = np.nan_to_num(mean)
        self.std_ = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Appeler fit() sur le train avant transform().")
        Z = (self._features(X) - self.mean_) / self.std_
        return np.nan_to_num(Z, nan=0.0).astype(np.float32)

    def state(self) -> dict:
        """Paramètres appris, sérialisables en JSON (pour les sauvegarder avec les données)."""
        return {
            "names_in": self.names_in, "names_out": self.names_out, "window_s": self.window_s,
            "drop": self.drop, "context": self.context, "context_s": self.context_s,
            "clip": self.clip_, "mean": self.mean_.tolist(), "std": self.std_.tolist(),
        }

    @classmethod
    def from_state(cls, st: dict) -> "VideoFeatureProcessor":
        p = cls(st["names_in"], st["window_s"], st["drop"], st["context"], st["context_s"])
        p.clip_ = {k: float(v) for k, v in st["clip"].items()}
        p.mean_, p.std_ = np.asarray(st["mean"]), np.asarray(st["std"])
        return p
