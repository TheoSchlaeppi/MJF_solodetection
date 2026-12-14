#!/usr/bin/env bash
# Piste « vidéo relative » (branche bigru-video-rel), version macOS / Linux de train_video_rel.ps1, mêmes runs.
# La caméra montre le soliste (scripts/diagnose_video.py), y compris pour 14 des 18 solos que le modèle n'entend pas :
# modalité video_rel = instrument vu à l'image, écart à la moyenne de la vidéo et hausse par rapport aux 30 s d'avant.
#
#   base       = bigru_mert_panns_video_seed{1,2,3}
#   video_rel  = bigru_mert_panns_video_video_rel_seed{1,2,3}
# puis scripts/diagnose_errors.py sur chaque run et scripts/compare_runs.py (dont la comparaison à graine égale).
#
#   ./scripts/train_video_rel.sh 1 2             # test : graine 1 seulement (base sautée si déjà faite)
#   ./scripts/train_video_rel.sh                 # les 6 runs
#   FOLDS=0 MAX_EPOCHS=1 SUFFIX=_essai ./scripts/train_video_rel.sh 1 2    # essai rapide
#
# Un run terminé (semihmm_report.json présent) est sauté. Suivre un run : tail -f outputs/logs/<run>.log
set -u
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
[ -x "$PYTHON" ] || { echo "python du venv introuvable : $PYTHON (variable PYTHON=...)"; exit 1; }
FOLDS="${FOLDS:-all}"; MAX_EPOCHS="${MAX_EPOCHS:-0}"; SUFFIX="${SUFFIX:-}"; DEVICE="${DEVICE:-}"
ONLY="${*:-1 2 3 4 5 6}"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p outputs/logs
command -v caffeinate >/dev/null && { caffeinate -i -w $$ & }   # macOS : pas de veille pendant le calcul

done_runs=()
for k in 1 2 3 4 5 6; do
  case " $ONLY " in *" $k "*) ;; *) continue ;; esac
  if [ $((k % 2)) -eq 1 ]; then s=$(( (k + 1) / 2 )); name="bigru_mert_panns_video_seed$s$SUFFIX"; mods=mert,panns,video
  else s=$(( k / 2 )); name="bigru_mert_panns_video_video_rel_seed$s$SUFFIX"; mods=mert,panns,video,video_rel; fi
  dir="outputs/runs/$name"
  if [ -f "$dir/semihmm_report.json" ]; then echo "[$k] $name : déjà terminé, sauté"; done_runs+=("$dir"); continue; fi
  opts=(--folds "$FOLDS" --modalities "$mods" --seed "$s" --name "$name")
  [ "$MAX_EPOCHS" != 0 ] && opts+=(--max-epochs "$MAX_EPOCHS")
  [ -n "$DEVICE" ] && opts+=(--device "$DEVICE")
  echo "[$k] $name : démarre $(date +%H:%M), log outputs/logs/$name.log"
  if "$PYTHON" scripts/train.py "${opts[@]}" < /dev/null > "outputs/logs/$name.log" 2> "outputs/logs/$name.log.err"; then
    echo "[$k] $name : terminé $(date +%H:%M)"; done_runs+=("$dir")
  else
    echo "[$k] $name : ÉCHEC, voir outputs/logs/$name.log.err"
  fi
done

[ ${#done_runs[@]} -gt 0 ] || { echo "Aucun run terminé : pas de rapport."; exit 1; }

echo; echo "=== Causes des erreurs, run par run ==="
for d in "${done_runs[@]}"; do
  # un run de base fait avant la règle intro/solo : relancer le semi-HMM pour avoir les deux scores
  grep -q f1_inst_intro "$d/semihmm_report.json" || "$PYTHON" scripts/eval_semihmm.py --run "$d" < /dev/null > /dev/null
  # sortie complète dans un log (couper le flux arrêterait le script avant qu'il écrive diagnostic.json)
  log="outputs/logs/$(basename "$d")_diagnostic.log"
  "$PYTHON" scripts/diagnose_errors.py --run "$d" < /dev/null > "$log"; head -10 "$log"
done

echo; echo "=== Comparaison à graine égale (moyenne ± écart-type) ==="
"$PYTHON" scripts/compare_runs.py "base=outputs/runs/bigru_mert_panns_video_seed[0-9]$SUFFIX" \
  "video_rel=outputs/runs/bigru_mert_panns_video_video_rel_seed[0-9]$SUFFIX" < /dev/null | tee outputs/logs/video_rel_compare.log
