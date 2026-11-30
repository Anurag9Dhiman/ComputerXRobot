#!/bin/bash
#SBATCH --job-name=cxr-std
#SBATCH --account=iitm
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=10:00:00
#SBATCH --output=logs/cxr-std-%j.out
#SBATCH --error=logs/cxr-std-%j.out

# Standard-tier baselines on the SCALED (13-task) benchmark: oracle demos -> BC ->
# evaluate random / oracle / bc on test + the three OOD scene splits -> report.
set -e
cd "$SLURM_SUBMIT_DIR"
# State track needs no camera rendering; CPU nodes have no EGL/GL, so disable the GL backend.
export PATH=/home/ma25m004/.conda/envs/robot-sim/bin:$PATH
export MUJOCO_GL=disable SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 OMP_NUM_THREADS=1
mkdir -p data checkpoints results logs

PER_TASK_DEMOS=${PER_TASK_DEMOS:-60}
WORKERS=${WORKERS:-16}
SEED=${SEED:-0}

echo "[$(date)] collecting $PER_TASK_DEMOS demos/task on train content"
[ -f data/train_s${SEED}.npz ] || \
  python -m benchmark collect --split train --per-task "$PER_TASK_DEMOS" --seed "$SEED" --out data/train_s${SEED}.npz

echo "[$(date)] training BC (seed $SEED)"
[ -f checkpoints/bc_s${SEED}.pt ] || \
  python main.py train --data data/train_s${SEED}.npz --seed "$SEED" --out checkpoints/bc_s${SEED}.pt

echo "[$(date)] evaluating on standard splits"
for SPLIT in test test_layout test_visual test_dynamics; do
  python -m benchmark run --agent random  --split "$SPLIT" --workers "$WORKERS" --tag std-random --out-dir results
  python -m benchmark run --agent oracle  --split "$SPLIT" --workers "$WORKERS" --tag std-oracle --out-dir results
  python -m benchmark run --agent bc:checkpoints/bc_s${SEED}.pt --split "$SPLIT" --workers "$WORKERS" --tag std-bc --out-dir results
done

echo "[$(date)] report"
python -m benchmark report results/std-*.json --table splits
echo "[$(date)] DONE"
