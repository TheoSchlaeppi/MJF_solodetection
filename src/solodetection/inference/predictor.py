"""Ensemble des modèles des folds -> solos d'une vidéo.

`train.py --folds all` produit un modèle par fold de validation croisée (chacun arrêté sur son propre
fold de validation). On ne réentraîne pas de modèle final : on fait la moyenne des probabilités des
5 modèles (plus stable qu'un seul modèle, et chaque modèle a vu 4/5 du dev).
Décodage, avec des paramètres choisis sur les prédictions hors-fold :
- "semi_hmm" (`semihmm_params.json`, écrit par scripts/eval_semihmm.py) : choisi d'office s'il existe ;
- "regles" (`decode_params.json`) : seuil, lissage, durées minimales.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from solodetection.data.dataset import make_sequence
from solodetection.features.video.processing import VideoFeatureProcessor
from solodetection.inference.postprocess import DecodeParams, Segment, decode
from solodetection.inference.semi_hmm import PARAMS_FILE, decode_semi_hmm, load_semi_hmm
from solodetection.training.trainer import load_checkpoint, predict


DECODERS = ("auto", "semi_hmm", "regles")


class Ensemble:
    def __init__(self, run_dir: Path, device="cpu", decoder: str = "auto"):
        if decoder not in DECODERS:
            raise ValueError(f"decoder : {decoder!r} (attendu : {', '.join(DECODERS)})")
        self.run_dir = Path(run_dir)
        paths = sorted(self.run_dir.glob("fold*/model.pt"))
        if not paths:
            raise FileNotFoundError(f"Aucun modèle dans {self.run_dir}/fold*/model.pt (lancer scripts/train.py)")
        self.device = device
        self.members = []
        for p in paths:
            model, ck = load_checkpoint(p, device)
            proc = VideoFeatureProcessor.from_state(ck["video_processor"]) if ck.get("video_processor") else None
            self.members.append((model, proc, ck))
        ck0 = self.members[0][2]
        self.families: list[str] = ck0["families"]
        self.window_s: float = ck0["window_s"]
        self.video_input: str = ck0.get("video_input", "video_v2")
        self.modalities = sorted({m for model, _, _ in self.members for m in model.modalities})
        params_path, hmm_path = self.run_dir / "decode_params.json", self.run_dir / PARAMS_FILE
        if decoder == "auto":
            decoder = "semi_hmm" if hmm_path.exists() else "regles"
        self.decoder, self.prior = decoder, None
        if decoder == "semi_hmm":
            if not hmm_path.exists():
                raise FileNotFoundError(f"{hmm_path} absent (lancer scripts/eval_semihmm.py --run {self.run_dir})")
            self.params, self.prior = load_semi_hmm(hmm_path)
        elif params_path.exists():
            self.params = DecodeParams(**json.loads(params_path.read_text(encoding="utf-8")))
        else:  # un seul fold entraîné : ses propres paramètres
            self.params = DecodeParams(**ck0["decode_params"])

    def probabilities(self, name: str, raw: dict) -> tuple[np.ndarray, np.ndarray]:
        """Moyenne des p(solo), p(instrument) des modèles. `raw` : sortie de dataset.load_raw."""
        outs = []
        for model, proc, ck in self.members:
            seq = make_sequence(name, raw, model.modalities, proc, window_s=self.window_s,
                                song_norm=bool(ck.get("song_norm", False)))
            outs.append(predict(model, seq, self.device))
        T = min(len(o[0]) for o in outs)
        return (np.mean([o[0][:T] for o in outs], axis=0), np.mean([o[1][:T] for o in outs], axis=0))

    def segments(self, p_solo: np.ndarray, p_inst: np.ndarray) -> list[Segment]:
        if self.decoder == "semi_hmm":
            return decode_semi_hmm(p_solo, p_inst, self.prior, self.params, self.window_s)
        return decode(p_solo, p_inst, self.window_s, self.params)


def format_time(s: float) -> str:
    m, s = divmod(int(round(s)), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
