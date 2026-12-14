"""Entraînement, validation et checkpoints du SoloDetector.

Loss = BCE(solo) sur les fenêtres non masquées
     + inst_loss_weight × CE(instrument) sur les fenêtres de solo seulement,
       avec des poids de classe ∝ 1/√fréquence (65 guitares contre 4 flûtes).
Entraînement sur des extraits aléatoires de `crop_s` secondes ; validation sur les vidéos entières.

Choix de la meilleure époque (`select_on`) :
  loss     (défaut) loss de validation.
  ap       précision moyenne de p(solo) sur les fenêtres de validation.
  ap_inst  moyenne de l'AP et de l'exactitude instrument (fenêtres de solo, équilibrée par classe).
Essai en validation croisée (5 folds) : `ap` améliore l'AP des fenêtres (0,790 -> 0,816) mais dégrade
le F1 des solos avec instrument (0,585 -> 0,535) : classer les fenêtres ne suffit pas à bien découper
les solos, et l'instrument n'est pas regardé. D'où `loss` par défaut.
Arrêt quand ce critère ne s'améliore plus depuis `patience` époques ; on garde la meilleure époque.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from solodetection.data.dataset import Sequence, full_batch, sample_batch
from solodetection.evaluation.metrics import average_precision
from solodetection.models import SoloDetector

DEFAULT_TRAIN = {
    "crop_s": 120.0, "batch_size": 16, "steps_per_epoch": 50, "max_epochs": 150, "patience": 20,
    "lr": 1e-3, "weight_decay": 1e-2, "inst_loss_weight": 0.5, "grad_clip": 1.0, "seed": 42,
    "select_on": "loss", "start_crop_p": 0.0,
}
SELECT_ON = ("ap", "ap_inst", "loss")


def to_torch(batch: dict, device) -> dict:
    out = {"feats": {m: torch.from_numpy(a).to(device) for m, a in batch["feats"].items()},
           "lengths": torch.from_numpy(batch["lengths"])}
    for k in ("y", "mask", "inst", "weight"):
        if k in batch:
            out[k] = torch.from_numpy(batch[k]).to(device)
    return out


def class_weights(seqs: list[Sequence], n_classes: int) -> np.ndarray:
    """Poids ∝ 1/√(nombre de fenêtres de solo de la classe), moyenne 1.

    Une classe absente du train reçoit le plus grand poids (jamais 0 : une vidéo de validation qui
    n'aurait que cette classe donnerait une loss NaN).
    """
    counts = np.bincount(np.concatenate([s.inst[s.inst >= 0] for s in seqs]), minlength=n_classes)
    present = counts > 0
    w = np.where(present, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    w = w / w[present].mean()
    w[~present] = w[present].max()
    return w


def compute_loss(solo_logit, inst_logit, b: dict, cw: torch.Tensor, inst_w: float) -> tuple[torch.Tensor, dict]:
    m = b["mask"]
    if not m.any():
        bce = solo_logit.sum() * 0
    elif "weight" in b:   # piste frontières : moyenne pondérée (seulement les extraits d'entraînement en ont)
        w = b["weight"][m]
        bce = (F.binary_cross_entropy_with_logits(solo_logit[m], b["y"][m], reduction="none") * w).sum() / w.sum()
    else:
        bce = F.binary_cross_entropy_with_logits(solo_logit[m], b["y"][m])
    sel = m & (b["inst"] >= 0)
    ce = (F.cross_entropy(inst_logit[sel], b["inst"][sel], weight=cw) if sel.any() else inst_logit.sum() * 0)
    return bce + inst_w * ce, {"bce": float(bce.detach()), "ce": float(ce.detach())}


@torch.no_grad()
def predict(model: SoloDetector, seq: Sequence, device) -> tuple[np.ndarray, np.ndarray]:
    """Vidéo entière -> p(solo) (T,), p(instrument) (T, K)."""
    model.eval()
    b = to_torch(full_batch(seq), device)
    solo, inst = model(b["feats"], b["lengths"])
    return torch.sigmoid(solo)[0].cpu().numpy(), inst.softmax(-1)[0].cpu().numpy()


@torch.no_grad()
def evaluate_val(model, seqs: list[Sequence], cw, inst_w: float, device) -> dict:
    """Loss (moyenne par vidéo) + AP de p(solo) + exactitude instrument équilibrée, sur la validation."""
    model.eval()
    tot, parts, n = 0.0, {"bce": 0.0, "ce": 0.0}, 0
    P, Y, M, I_true, I_pred = [], [], [], [], []
    for s in seqs:
        b = to_torch(full_batch(s), device)
        solo, inst = model(b["feats"], b["lengths"])
        loss, d = compute_loss(solo, inst, b, cw, inst_w)
        tot += float(loss)
        parts = {k: parts[k] + d[k] for k in parts}
        n += 1
        P.append(torch.sigmoid(solo)[0].cpu().numpy())
        Y.append(s.y)
        M.append(s.mask)
        sel = s.mask & (s.inst >= 0)
        I_true.append(s.inst[sel])
        I_pred.append(inst[0].argmax(-1).cpu().numpy()[sel])
    P, Y, M = np.concatenate(P), np.concatenate(Y), np.concatenate(M)
    t, p = np.concatenate(I_true), np.concatenate(I_pred)
    recalls = [float((p[t == k] == k).mean()) for k in np.unique(t)]
    ap = average_precision(P[M], Y[M])
    inst_bacc = float(np.mean(recalls)) if recalls else float("nan")
    return {"loss": tot / max(n, 1), **{k: v / max(n, 1) for k, v in parts.items()},
            "ap": ap, "inst_bacc": inst_bacc, "ap_inst": (ap + inst_bacc) / 2}


def selection_score(val: dict, select_on: str) -> float:
    """Plus grand = meilleur."""
    return -val["loss"] if select_on == "loss" else val[select_on]


def train(model: SoloDetector, train_seqs: list[Sequence], val_seqs: list[Sequence], tcfg: dict,
          device, window_s: float = 0.5, log=print) -> dict:
    """Entraîne `model` (modifié en place : poids de la meilleure époque) et renvoie l'historique."""
    c = {**DEFAULT_TRAIN, **(tcfg or {})}
    rng = np.random.default_rng(c["seed"])
    torch.manual_seed(c["seed"])
    model.to(device)
    K = model.inst_head.out_features
    cw = torch.tensor(class_weights(train_seqs, K), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    crop = max(1, int(round(c["crop_s"] / window_s)))
    select_on = c["select_on"] if val_seqs else "loss"   # sans validation : la loss de train
    if select_on not in SELECT_ON:
        raise ValueError(f"select_on = {select_on!r} inconnu (possibles : {SELECT_ON})")

    history, best, best_state, best_epoch, bad = [], -float("inf"), None, 0, 0
    for epoch in range(1, int(c["max_epochs"]) + 1):
        t0 = time.time()
        model.train()
        tr = []
        for _ in range(int(c["steps_per_epoch"])):
            b = to_torch(sample_batch(train_seqs, int(c["batch_size"]), crop, rng, float(c["start_crop_p"])), device)
            loss, _ = compute_loss(*model(b["feats"], b["lengths"]), b, cw, c["inst_loss_weight"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            opt.step()
            tr.append(float(loss.detach()))
        val = (evaluate_val(model, val_seqs, cw, c["inst_loss_weight"], device) if val_seqs
               else {"loss": float(np.mean(tr))})
        history.append({"epoch": epoch, "train_loss": float(np.mean(tr)), **{f"val_{k}": v for k, v in val.items()}})
        score = selection_score(val, select_on)
        improved = score > best + 1e-4
        if improved:
            best, best_state, best_epoch, bad = score, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
        nan = float("nan")
        log(f"  époque {epoch:3d} | train {np.mean(tr):.4f} | val {val['loss']:.4f} "
            f"(bce {val.get('bce', nan):.4f}, ce {val.get('ce', nan):.4f}) | "
            f"AP {val.get('ap', nan):.3f} inst {val.get('inst_bacc', nan):.3f}"
            f"{' *' if improved else ''} | {time.time() - t0:.1f} s")
        if bad >= int(c["patience"]):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"history": history, "best_epoch": best_epoch, "select_on": select_on,
            "best_score": best, "train_cfg": c}


def save_checkpoint(path: Path, model: SoloDetector, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_cfg": model.config(), "state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path: Path, device="cpu") -> tuple[SoloDetector, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = SoloDetector(**ck["model_cfg"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck
