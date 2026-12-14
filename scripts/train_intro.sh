#!/usr/bin/env bash
# Piste « intros » (branche bigru-introduction), version macOS / Linux de train_intro.ps1, mêmes runs.
# La position dans la vidéo (modalité pos) + 25 % d'extraits d'entraînement qui partent de 0:00 aident-ils le
# modèle à ne plus prendre les intros pour des solos ?
#
# Comparaison sur 3 graines, à graine égale (un entraînement seul varie de 0,08 à 0,11 en F1) :
#   base       = bigru_mert_panns_video_seed{1,2,3}                (sans pos)
#   pos_debut  = bigru_mert_panns_video_pos_start25_seed{1,2,3}    (pos + 25 % d'extraits au début)
# puis scripts/compare_runs.py (moyenne ± écart-type) et scripts/intro_report.py (intros prises, solos du début).
#
#   ./scripts/train_intro.sh                 # les 6 runs (alternés base / pos_debut), puis les deux rapports
#   ./scripts/train_intro.sh 1 2             # seulement la graine 1
#   ./scripts/train_intro.sh 7 8 9           # en plus : pos SEUL, graines 1-3 (si pos_debut aide)
#   FOLDS=0 MAX_EPOCHS=1 SUFFIX=_essai ./scripts/train_intro.sh 1 2    # essai rapide (quelques minutes)
#   DEVICE=cpu ./scripts/train_intro.sh      # forcer le device (défaut de train.py : cuda, sinon mps, sinon cpu)
#
# Un run terminé (semihmm_report.json présent) est sauté : on peut relancer après une interruption.
# Suivre un run en direct : tail -f outputs/logs/bigru_mert_panns_video_seed1.log
set -u
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
[ -x "$PYTHON" ] || { echo "python du venv introuvable : $PYTHON (variable PYTHON=...)"; exit 1; }
FOLDS="${FOLDS:-all}"; MAX_EPOCHS="${MAX_EPOCHS:-0}"; SUFFIX="${SUFFIX:-}"; DEVICE="${DEVICE:-}"
ONLY="${*:-1 2 3 4 5 6}"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p outputs/logs
command -v caffeinate >/dev/null && { caffeinate -i -w $$ & }   # macOS : pas de veille pendant le calcul

run_args() {
  case "$1" in
    1|3|5) s=$(( ($1 + 1) / 2 )); echo "bigru_mert_panns_video_seed$s --modalities mert,panns,video --seed $s" ;;
    2|4|6) s=$(( $1 / 2 )); echo "bigru_mert_panns_video_pos_start25_seed$s --modalities mert,panns,video,pos --start-crop-p 0.25 --seed $s" ;;
    7|8|9) s=$(( $1 - 6 )); echo "bigru_mert_panns_video_pos_seed$s --modalities mert,panns,video,pos --seed $s" ;;
    *) return 1 ;;
  esac
}

done_runs=()
for k in 1 2 3 4 5 6 7 8 9; do
  case " $ONLY " in *" $k "*) ;; *) continue ;; esac
  set -- $(run_args "$k")
  name="$1$SUFFIX"; shift
  dir="outputs/runs/$name"
  if [ -f "$dir/semihmm_report.json" ]; then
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

[ ${#done_runs[@]} -gt 0 ] || { echo "Aucun run terminé : pas de rapport."; exit 1; }

echo; echo "=== Comparaison à graine égale (moyenne ± écart-type) ==="
groups=("base=outputs/runs/bigru_mert_panns_video_seed[0-9]$SUFFIX"
        "pos_debut=outputs/runs/bigru_mert_panns_video_pos_start25_seed[0-9]$SUFFIX")
case " $ONLY " in *" 7 "*|*" 8 "*|*" 9 "*) groups+=("pos_seul=outputs/runs/bigru_mert_panns_video_pos_seed[0-9]$SUFFIX") ;; esac
"$PYTHON" scripts/compare_runs.py "${groups[@]}" | tee outputs/logs/intro_compare.log

echo; echo "=== Intros prises pour des solos (quelques minutes par run) ==="
"$PYTHON" scripts/intro_report.py --run "${done_runs[@]}" | tee outputs/logs/intro_report.log
