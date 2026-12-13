"""Baseline apprise SANS modèle temporel : régression logistique fenêtre par fenêtre.

Mêmes features, mêmes folds, même décodage que le BiGRU : seule la lecture du temps change.
Comparer les deux dit ce que le BiGRU apporte.

    variante 0 (context_s = 0)  chaque fenêtre de 0,5 s est classée seule ;
    variante ctx (context_s > 0) on ajoute la moyenne des features sur ± context_s / 2 autour de la
                                 fenêtre : du contexte, mais fixe et sans réseau récurrent.
Si la variante ctx rattrape le BiGRU, c'est le contexte qui compte plus que l'architecture.

Deux modèles :
    solo        LogisticRegression binaire sur les fenêtres non ignorées (mask), comme la BCE du BiGRU ;
    instrument  LogisticRegression multinomiale sur les fenêtres de solo, classes équilibrées.
MERT : moyenne des 13 couches (le BiGRU apprend leur mélange, ici pas de paramètre en plus).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from solodetection.data.dataset import Sequence
from solodetection.inference.postprocess import moving_average


def window_features(seq: Sequence, context_s: float = 0.0, window_s: float = 0.5) -> np.ndarray:
    """(T, D) float32 : modalités de la séquence concaténées (+ moyenne glissante si context_s > 0)."""
    parts = []
    for m, x in seq.feats.items():
        x = np.asarray(x, np.float32)
        if m in ("mert", "mert_c"):
            x = x.mean(axis=1)                       # (T, 13, 768) -> (T, 768)
        parts.append(x.reshape(len(x), -1))
    X = np.concatenate(parts, axis=1)
    if context_s > 0:
        X = np.concatenate([X, moving_average(X, max(1, int(round(context_s / window_s)))).astype(np.float32)], 1)
    return X


@dataclass
class LogisticBaseline:
    scaler: StandardScaler
    solo: LogisticRegression
    inst: LogisticRegression | None
    n_instruments: int
    context_s: float
    window_s: float

    def predict(self, seq: Sequence) -> tuple[np.ndarray, np.ndarray]:
        """p_solo (T,), p_inst (T, K) — même format que trainer.predict pour le BiGRU."""
        X = self.scaler.transform(window_features(seq, self.context_s, self.window_s))
        p_solo = self.solo.predict_proba(X)[:, 1]
        p_inst = np.full((len(X), self.n_instruments), 1.0 / self.n_instruments)
        if self.inst is not None:
            p_inst[:] = 0.0                         # classe absente du train : probabilité 0
            p_inst[:, self.inst.classes_] = self.inst.predict_proba(X)
        return p_solo.astype(np.float32), p_inst.astype(np.float32)


def fit_logistic(seqs: list[Sequence], n_instruments: int, context_s: float = 0.0, window_s: float = 0.5,
                 C: float = 0.01, max_iter: int = 300, seed: int = 42) -> LogisticBaseline:
    """Apprend les deux régressions sur les séquences du TRAIN (statistiques de normalisation comprises)."""
    X = np.concatenate([window_features(s, context_s, window_s) for s in seqs])
    y = np.concatenate([s.y for s in seqs]).astype(int)
    mask = np.concatenate([s.mask for s in seqs])
    inst = np.concatenate([s.inst for s in seqs])
    scaler = StandardScaler().fit(X)
    X = scaler.transform(X).astype(np.float32)

    solo = LogisticRegression(C=C, max_iter=max_iter, random_state=seed).fit(X[mask], y[mask])
    sel = inst >= 0
    inst_model = None
    if len(np.unique(inst[sel])) >= 2:
        inst_model = LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced",
                                        random_state=seed).fit(X[sel], inst[sel])
    return LogisticBaseline(scaler, solo, inst_model, n_instruments, context_s, window_s)
