#!/bin/bash
#SBATCH --job-name=cxr-hard
#SBATCH --account=iitm
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/cxr-hard-%j.out
#SBATCH --error=logs/cxr-hard-%j.out

# Core HARD-tier baselines on the SCALED (13-task) benchmark: establishes the headline claim
# (naive imitation collapses OOD; the online-adaptive expert does not). DAgger and the learned
# online-adapter (Experiment 1) are separate follow-up jobs.
set -e
cd "$SLURM_SUBMIT_DIR"
export PATH=/home/ma25m004/.conda/envs/robot-sim/bin:$PATH
export MUJOCO_GL=disable SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 OMP_NUM_THREADS=1
mkdir -p data checkpoints results logs

WORKERS=${WORKERS:-24}
SEEDS=${SEEDS:-0 1 2}
PER_TASK_DEMOS=${PER_TASK_DEMOS:-80}
BC_EPOCHS=${BC_EPOCHS:-80}
GRU_EPOCHS=${GRU_EPOCHS:-50}

echo "[$(date)] collecting hard_train demos ($PER_TASK_DEMOS/task, hidden dynamics)"
[ -f data/hard_train.npz ] || \
  python -m benchmark collect --split hard_train --per-task "$PER_TASK_DEMOS" --seed 1 --out data/hard_train.npz

for s in $SEEDS; do
  echo "[$(date)] train bc seed $s"
  [ -f checkpoints/hard_bc_s$s.pt ] || \
    python main.py train --data data/hard_train.npz --epochs "$BC_EPOCHS" --seed "$s" --out checkpoints/hard_bc_s$s.pt
  echo "[$(date)] train bc-gru seed $s"
  [ -f checkpoints/hard_bcr_s$s.pt ] || \
    python main.py train --recurrent --data data/hard_train.npz --epochs "$GRU_EPOCHS" --seed "$s" --out checkpoints/hard_bcr_s$s.pt
done

echo "[$(date)] evaluate scripted agents on hard_test + hard_test_ood"
for a in oracle random adaptive fixed; do
  python -m benchmark run --agent $a --all-hard --workers "$WORKERS" --tag hard_$a --out-dir results
done

echo "[$(date)] evaluate learned agents (per seed)"
for s in $SEEDS; do
  python -m benchmark run --agent bc:checkpoints/hard_bc_s$s.pt  --name bc     --tag hard_bc_s$s  --all-hard --workers "$WORKERS" --out-dir results
  python -m benchmark run --agent bc:checkpoints/hard_bcr_s$s.pt --name bc-gru --tag hard_bcr_s$s --all-hard --workers "$WORKERS" --out-dir results
done

echo "[$(date)] report"
python -m benchmark report results/hard_*.json --table hard || python -m benchmark report results/hard_*.json --table splits
echo "[$(date)] DONE"
