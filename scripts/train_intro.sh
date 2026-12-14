#!/usr/bin/env bash
# Entraînements de la piste « intros » (branche bigru-introduction), les uns après les autres, puis le comptage
# des intros prises pour des solos (scripts/intro_report.py) sur tous les runs. Version macOS / Linux de
# train_intro.ps1, mêmes runs. Chaque run écrit dans outputs/logs/<run>.log ; un run déjà terminé
# (cv_report.json présent) est sauté : on peut relancer après une interruption.
#
#   ./scripts/train_intro.sh                 # les 4 runs, dans l'ordre de priorité
#   ./scripts/train_intro.sh 1 2             # seulement les runs 1 et 2
#   DEVICE=cpu ./scripts/train_intro.sh      # forcer le device (défaut de train.py : cuda, sinon mps, sinon cpu)
#   FOLDS=0,1 MAX_EPOCHS=1 SUFFIX=_essai ./scripts/train_intro.sh 1    # essai rapide (quelques minutes)
#
# Suivre un log en direct (autre terminal) :
#   tail -f outputs/logs/bigru_mert_panns_video_pos_start25.log
#
# Runs (même modèle que la référence bigru_mert_panns_video, 5 folds) :
#   1. + pos + 25 % d'extraits au début de la vidéo   (la piste complète)
#   2. + pos seul                                      (ce que la position apporte sans changer les extraits)
#   3. = 1 avec une autre graine                       (variance d'un entraînement à l'autre)
#   4. référence sans pos, même graine que 3           (pour comparer 3 à graine égale)
set -u
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
[ -x "$PYTHON" ] || { echo "python du venv introuvable : $PYTHON (variable PYTHON=...)"; exit 1; }
FOLDS="${FOLDS:-all}"; MAX_EPOCHS="${MAX_EPOCHS:-0}"; SUFFIX="${SUFFIX:-}"; DEVICE="${DEVICE:-}"
ONLY="${*:-1 2 3 4}"
export PYTHONIOENCODING=utf-8
mkdir -p outputs/logs

run_args() {
  case "$1" in
    1) echo "bigru_mert_panns_video_pos_start25 --modalities mert,panns,video,pos --start-crop-p 0.25" ;;
    2) echo "bigru_mert_panns_video_pos --modalities mert,panns,video,pos" ;;
    3) echo "bigru_mert_panns_video_pos_start25_seed1 --modalities mert,panns,video,pos --start-crop-p 0.25 --seed 1" ;;
    4) echo "bigru_mert_panns_video_seed1 --modalities mert,panns,video --seed 1" ;;
    *) return 1 ;;
  esac
}

done_runs=()
for k in 1 2 3 4; do
  case " $ONLY " in *" $k "*) ;; *) continue ;; esac
  set -- $(run_args "$k")
  name="$1$SUFFIX"; shift
  dir="outputs/runs/$name"
  if [ -f "$dir/cv_report.json" ]; then
    echo "[$k] $name : déjà terminé, sauté"; done_runs+=("$dir"); continue
  fi
  extra=(--folds "$FOLDS" --name "$name")
  [ "$MAX_EPOCHS" != 0 ] && extra+=(--max-epochs "$MAX_EPOCHS")
  [ -n "$DEVICE" ] && extra+=(--device "$DEVICE")
  echo "[$k] $name : démarre $(date +%H:%M), log outputs/logs/$name.log"
  if "$PYTHON" scripts/train.py "$@" "${extra[@]}" > "outputs/logs/$name.log" 2> "outputs/logs/$name.log.err"; then
    echo "[$k] $name : terminé $(date +%H:%M)"; done_runs+=("$dir")
  else
    echo "[$k] $name : ÉCHEC, voir outputs/logs/$name.log.err"
  fi
done

all=()
[ -z "$SUFFIX" ] && [ -f outputs/runs/bigru_mert_panns_video/fold0/val_preds.npz ] && all+=(outputs/runs/bigru_mert_panns_video)
all+=("${done_runs[@]+"${done_runs[@]}"}")
if [ ${#all[@]} -gt 0 ]; then
  echo; echo "Comptage des intros sur : ${all[*]}"
  "$PYTHON" scripts/intro_report.py --run "${all[@]}" | tee outputs/logs/intro_report.log
fi
