#!/usr/bin/env bash
# Piste « frontières » (branche bigru-frontieres), version macOS / Linux de train_frontieres.ps1, mêmes runs.
# À l'entraînement seulement : centre des trous courts entre deux solos gardé dans la loss, et poids GAP_WEIGHT
# pour les fenêtres hors solo à moins de 10 s d'un solo.
#
#   base  = bigru_mert_panns_video_seed{1,2,3}     gapw = bigru_mert_panns_video_gapw3_seed{1,2,3}
# puis scripts/diagnose_errors.py sur chaque run et scripts/compare_runs.py.
#
#   ./scripts/train_frontieres.sh                   # les 6 runs (alternés base / gapw), puis les rapports
#   ./scripts/train_frontieres.sh 2 4 6             # seulement les runs gapw (base déjà faite)
#   GAP_WEIGHT=5 ./scripts/train_frontieres.sh      # un autre poids
#   FOLDS=0 MAX_EPOCHS=1 SUFFIX=_essai ./scripts/train_frontieres.sh 1 2    # essai rapide
#
# Un run terminé (semihmm_report.json présent) est sauté. Suivre un run : tail -f outputs/logs/<run>.log
set -u
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
[ -x "$PYTHON" ] || { echo "python du venv introuvable : $PYTHON (variable PYTHON=...)"; exit 1; }
FOLDS="${FOLDS:-all}"; MAX_EPOCHS="${MAX_EPOCHS:-0}"; SUFFIX="${SUFFIX:-}"; DEVICE="${DEVICE:-}"
GW="${GAP_WEIGHT:-3}"
ONLY="${*:-1 2 3 4 5 6}"
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p outputs/logs
command -v caffeinate >/dev/null && { caffeinate -i -w $$ & }   # macOS : pas de veille pendant le calcul

done_runs=()
for k in 1 2 3 4 5 6; do
  case " $ONLY " in *" $k "*) ;; *) continue ;; esac
  if [ $((k % 2)) -eq 1 ]; then s=$(( (k + 1) / 2 )); name="bigru_mert_panns_video_seed$s$SUFFIX"; extra=()
  else s=$(( k / 2 )); name="bigru_mert_panns_video_gapw${GW}_seed$s$SUFFIX"; extra=(--gap-weight "$GW"); fi
  dir="outputs/runs/$name"
  if [ -f "$dir/semihmm_report.json" ]; then echo "[$k] $name : déjà terminé, sauté"; done_runs+=("$dir"); continue; fi
  opts=(--folds "$FOLDS" --modalities mert,panns,video --seed "$s" --name "$name" ${extra[@]+"${extra[@]}"})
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
  "gapw$GW=outputs/runs/bigru_mert_panns_video_gapw${GW}_seed[0-9]$SUFFIX" < /dev/null | tee outputs/logs/frontieres_compare.log
