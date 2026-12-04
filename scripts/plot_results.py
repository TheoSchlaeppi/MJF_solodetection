"""CLI : graphique des résultats de validation croisée de tous les runs (outputs/runs/*/cv_report.json).

    (a) F1 des solos avec le bon instrument (IoU >= 0,5), le chiffre principal, trié ;
    (b) AP par fenêtre vs F1 avec instrument : un gain par fenêtre ne se traduit pas forcément en solos.
BiGRU en bleu, baselines (régression logistique) en orange. Écrit outputs/figures/cv_results.png.

    .venv\\Scripts\\python.exe scripts/plot_results.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from solodetection.utils.paths import repo_path  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"          # palette validée (dataviz), BiGRU / baseline
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LABELS = {   # nom lisible ; les runs inconnus gardent leur nom de dossier
    "bigru_mert_panns_video": "BiGRU (MERT + PANNs + vidéo)",
    "bigru_mert_panns_video_panns_ctx": "BiGRU + contraste/voix (panns_ctx)",
    "bigru_ap": "BiGRU, époque choisie sur l'AP",
    "bigru_reg": "BiGRU plus petit (régularisé)",
    "bigru_mert_panns_video_songnorm": "BiGRU, audio normalisé par morceau",
    "logreg_mert_panns_video": "Rég. logistique (fenêtre seule)",
    "logreg_ctx16_mert_panns_video": "Rég. logistique + contexte ±8 s",
    "logreg_mert_panns_video_songnorm": "Rég. logistique, audio normalisé",
}
LEFT_LABELS = {LABELS["bigru_mert_panns_video_songnorm"]}   # étiquettes placées à gauche du point (panneau b)


def load_runs(runs_dir: Path) -> list[dict]:
    out = []
    for d in sorted(runs_dir.iterdir()):
        f = d / "cv_report.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        out.append({"name": LABELS.get(d.name, d.name), "baseline": d.name.startswith("logreg"),
                    "f1_inst": r["segments"]["f1_inst"], "ap": r["frame"]["ap"],
                    "precision": r["segments"]["precision"], "recall": r["segments"]["recall"]})
    return out


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_axisbelow(True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default=str(repo_path("outputs/runs")))
    p.add_argument("--out", default=str(repo_path("outputs/figures/cv_results.png")))
    args = p.parse_args()

    runs = sorted(load_runs(Path(args.runs)), key=lambda r: r["f1_inst"])
    if not runs:
        raise SystemExit(f"Aucun cv_report.json dans {args.runs}")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 0.42 * len(runs) + 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor("white")

    # (a) barres horizontales, triées, valeur écrite au bout
    y = range(len(runs))
    a.barh(y, [r["f1_inst"] for r in runs], height=0.6, color=[ORANGE if r["baseline"] else BLUE for r in runs],
           edgecolor="white", linewidth=2)
    for i, r in enumerate(runs):
        a.text(r["f1_inst"] + 0.006, i, f"{r['f1_inst']:.3f}", va="center", fontsize=9, color=INK)
    a.set_yticks(list(y), [r["name"] for r in runs], fontsize=9, color=INK)
    a.set_xlim(0, max(r["f1_inst"] for r in runs) * 1.15)
    a.set_xlabel("F1 des solos avec le bon instrument (IoU ≥ 0,5)", fontsize=9, color=INK2)
    a.set_title("(a) Chiffre principal, validation croisée 5 folds", fontsize=10, color=INK, loc="left")
    a.grid(axis="x", color=GRID, linewidth=0.8)
    style(a)

    # (b) AP par fenêtre vs F1 avec instrument, chaque point étiqueté
    for r in runs:
        b.scatter(r["ap"], r["f1_inst"], s=70, color=ORANGE if r["baseline"] else BLUE,
                  edgecolor="white", linewidth=2, zorder=3)
        left = r["name"] in LEFT_LABELS                # sinon chevauche l'étiquette d'un voisin
        b.annotate(r["name"], (r["ap"], r["f1_inst"]), xytext=(-8, -3) if left else (6, 4),
                   textcoords="offset points", ha="right" if left else "left", fontsize=8, color=INK2)
    b.set_xlabel("AP par fenêtre de 0,5 s (p(solo))", fontsize=9, color=INK2)
    b.set_ylabel("F1 avec instrument", fontsize=9, color=INK2)
    b.set_title("(b) Mieux par fenêtre ≠ mieux en solos", fontsize=10, color=INK, loc="left")
    xs = [r["ap"] for r in runs]
    b.set_xlim(min(xs) - 0.02, max(xs) + 0.09)
    b.grid(color=GRID, linewidth=0.8)
    style(b)

    handles = [plt.Line2D([], [], marker="s", ls="", color=BLUE, markersize=9, label="BiGRU"),
               plt.Line2D([], [], marker="s", ls="", color=ORANGE, markersize=9,
                          label="Baseline : régression logistique (sans modèle temporel)")]
    fig.legend(handles=handles, loc="upper left", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.01, 1.0))
    fig.text(0.01, 0.005, f"79 vidéos de dev, 175 solos, prédictions hors-fold. Bruit entre deux runs : 2 à 3 points.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"{len(runs)} runs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
