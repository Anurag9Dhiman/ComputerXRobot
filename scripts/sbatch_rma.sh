#!/bin/bash
#SBATCH --job-name=cxr-rma
#SBATCH --account=iitm
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/cxr-rma-%j.out
#SBATCH --error=logs/cxr-rma-%j.out

# Experiment 1: the learned online-adaptation agent (rma, learning/rma.py). Collects a
# dynamics-labelled hard_train (same episodes/seed as the hard baselines, plus labels), trains
# the policy over seeds, and evaluates on hard_test + hard_test_ood against bc-gru / adaptive.
set -e
cd "$SLURM_SUBMIT_DIR"
export PATH=/home/ma25m004/.conda/envs/robot-sim/bin:$PATH
export MUJOCO_GL=disable SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 OMP_NUM_THREADS=1
mkdir -p data checkpoints results logs

WORKERS=${WORKERS:-24}
SEEDS=${SEEDS:-0 1 2}
PER_TASK_DEMOS=${PER_TASK_DEMOS:-80}
EPOCHS=${EPOCHS:-50}
AUX=${AUX:-0.5}

echo "[$(date)] collecting dynamics-labelled hard_train ($PER_TASK_DEMOS/task)"
[ -f data/rma_hard_train.npz ] || \
  python -m benchmark collect --split hard_train --per-task "$PER_TASK_DEMOS" --seed 1 --out data/rma_hard_train.npz

for s in $SEEDS; do
  echo "[$(date)] train rma seed $s (aux=$AUX)"
  [ -f checkpoints/rma_s$s.pt ] || \
    python -m learning.rma --data data/rma_hard_train.npz --epochs "$EPOCHS" --aux "$AUX" --seed "$s" --out checkpoints/rma_s$s.pt
done

echo "[$(date)] evaluate rma on hard_test + hard_test_ood"
for s in $SEEDS; do
  python -m benchmark run --agent rma:checkpoints/rma_s$s.pt --name rma --tag rma_s$s --all-hard --workers "$WORKERS" --out-dir results
done

echo "[$(date)] report (rma vs the learned baselines)"
python -m benchmark report results/hard_bcr_*.json results/rma_*.json results/hard_adaptive.json --table hard || \
  python -m benchmark report results/rma_*.json --table splits
echo "[$(date)] DONE"
