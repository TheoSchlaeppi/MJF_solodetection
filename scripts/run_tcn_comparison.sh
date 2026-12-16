#!/usr/bin/env bash
# Comparaison BiGRU vs TCN sur 3 graines (6 runs de 5 folds), puis tableau des moyennes.
# Pensé pour macOS (Mac Studio, GPU Apple = MPS), marche aussi sous Linux.
#
#   ./scripts/run_tcn_comparison.sh                 # tout, sur le GPU Apple
#   DEVICE=cpu ./scripts/run_tcn_comparison.sh      # si MPS pose problème
#   SEEDS="1 2" ./scripts/run_tcn_comparison.sh     # autres graines
#   CHECK_ONLY=1 ./scripts/run_tcn_comparison.sh    # seulement la vérification (quelques minutes)
#
# - Vérifie d'abord les features, puis fait 1 époque sur le fold 0 pour chaque modèle (quelques minutes) :
#   une erreur de device apparaît tout de suite, pas après des heures.
# - Reprend où il s'était arrêté : un run qui a déjà son semihmm_report.json est sauté.
# - Empêche le Mac de se mettre en veille pendant le calcul (caffeinate).
# - Journaux : outputs/logs/<run>.log ; tableau final : outputs/logs/tcn_comparison.txt
set -uo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
SEEDS="${SEEDS-1 2 3}"   # SEEDS="" = aucune graine
MODALITIES="mert,panns,video"
DEVICE_ARGS=()
[ -n "${DEVICE:-}" ] && DEVICE_ARGS=(--device "$DEVICE")
export PYTORCH_ENABLE_MPS_FALLBACK=1   # une opération absente sur MPS passe sur le CPU au lieu d'échouer
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs

if [ ! -x "$PYTHON" ]; then
  echo "Python introuvable : $PYTHON (créer le venv, voir README « Piste TCN », ou PYTHON=... $0)"; exit 1
fi

# Features nécessaires : le cache local du repo (data/features) ou $MJF_DATA_ROOT/features.
FEAT="$("$PYTHON" -c "import sys; sys.path.insert(0, 'src')
from solodetection.utils.paths import features_root; print(features_root())" 2>/dev/null)"
for d in mert/MERT-v1-95M panns/Cnn14 video_v2; do
  if [ -z "$FEAT" ] || [ ! -d "$FEAT/$d" ]; then
    echo "Features manquantes : ${FEAT:-<aucun dossier de features>}/$d"
    echo "Copier data/features/ (mert, panns, video_v2, ~2,1 Go) depuis la machine d'extraction."; exit 1
  fi
done
echo "Features : $FEAT"
"$PYTHON" -c "import torch; print('torch', torch.__version__, '| mps', torch.backends.mps.is_available(),
'| cuda', torch.cuda.is_available())"

command -v caffeinate >/dev/null && { caffeinate -i -w $$ & }

echo "=== Vérification : 1 époque sur le fold 0 pour chaque modèle ==="
for t in bigru tcn; do
  if ! "$PYTHON" scripts/train.py --folds 0 --modalities "$MODALITIES" --temporal "$t" --seed 1 \
       --max-epochs 1 --name "_check_$t" ${DEVICE_ARGS[@]+"${DEVICE_ARGS[@]}"} > "outputs/logs/_check_$t.log" 2>&1; then
    echo "Échec de la vérification ($t) : voir outputs/logs/_check_$t.log. Essayer DEVICE=cpu $0"; exit 1
  fi
  grep -a "poque   1" "outputs/logs/_check_$t.log" | head -1
  rm -rf "outputs/runs/_check_$t"
done
if [ -n "${CHECK_ONLY:-}" ]; then echo "Vérification OK (CHECK_ONLY : pas de run lancé)"; exit 0; fi

failed=()
for s in $SEEDS; do
  for t in bigru tcn; do
    run="${t}_${MODALITIES//,/_}_seed$s"
    if [ -f "outputs/runs/$run/semihmm_report.json" ]; then
      echo "=== $run : déjà fait, sauté ==="; continue
    fi
    echo "=== $run : début $(date '+%H:%M') (journal : outputs/logs/$run.log) ==="
    if "$PYTHON" scripts/train.py --folds all --modalities "$MODALITIES" --temporal "$t" --seed "$s" \
         ${DEVICE_ARGS[@]+"${DEVICE_ARGS[@]}"} > "outputs/logs/$run.log" 2>&1; then
      echo "    fin $(date '+%H:%M')"
    else
      echo "    ÉCHEC : voir outputs/logs/$run.log"; failed+=("$run")
    fi
  done
done

echo "=== Comparaison ==="
"$PYTHON" scripts/compare_runs.py bigru="outputs/runs/bigru_${MODALITIES//,/_}_seed*" \
                                  tcn="outputs/runs/tcn_${MODALITIES//,/_}_seed*" | tee outputs/logs/tcn_comparison.txt
if [ ${#failed[@]} -gt 0 ]; then
  echo "Runs en échec : ${failed[*]} (relancer le script : les runs finis sont sautés)"; exit 1
fi
