#!/bin/bash
# Autosubmit/finalize driver: wait for the submitted jobs, regenerate figures/tables as they
# land, resubmit a failed job ONCE (GPU congestion), and finalize when every target exists.
cd "$(dirname "$0")/.."
mkdir -p logs .driver

# target output file  ->  sbatch script to (re)submit if the target is still missing
declare -A TARGET_SCRIPT=(
  ["results/hard_adaptive_hard_test_ood.json"]="scripts/sbatch_hard_eval.sh"
  ["results/rma_s2_hard_test_ood.json"]="scripts/sbatch_hard_eval.sh"
  ["results/vbc_s0_test.json"]="scripts/sbatch_vision.sh"
  ["results/dinovbc_s0_test.json"]="scripts/sbatch_dino.sh"
  ["results/smolvla_test.json"]="scripts/sbatch_smolvla.sh"
)

round=0
while [ $round -lt 40 ]; do
  round=$((round + 1))
  # Wait until no cxr jobs remain in the queue.
  while squeue -h -u "$USER" -o "%j" 2>/dev/null | grep -q "cxr-"; do sleep 180; done
  echo "[$(date)] round $round: queue clear; regenerating figures"
  sh scripts/make_all_figures.sh > logs/figures_round${round}.log 2>&1 || true

  missing=0
  for target in "${!TARGET_SCRIPT[@]}"; do
    [ -f "$target" ] && continue
    missing=$((missing + 1))
    script="${TARGET_SCRIPT[$target]}"
    marker=".driver/$(basename "$script").resubmitted"
    if [ ! -f "$marker" ]; then
      echo "[$(date)] missing $target -> resubmitting $script (once)"
      dep=""
      [ "$script" = "scripts/sbatch_dino.sh" ] && [ ! -f results/vbc_s0_test.json ] && dep="--dependency=singleton"
      sbatch $dep "$script" && touch "$marker"
    else
      echo "[$(date)] missing $target but $script already resubmitted once; leaving it"
    fi
  done

  if [ $missing -eq 0 ]; then
    echo "[$(date)] ALL TARGETS PRESENT. Final figures:"; sh scripts/make_all_figures.sh 2>&1 | tail -20
    echo "[$(date)] DRIVER DONE"; exit 0
  fi
  # If nothing new was resubmitted and things are still missing, wait before re-checking.
  sleep 120
done
echo "[$(date)] driver hit round cap; some targets may still be missing"; sh scripts/make_all_figures.sh 2>&1 | tail -20
