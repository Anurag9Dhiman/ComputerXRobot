#!/bin/bash
#SBATCH --job-name=cxr-heval
#SBATCH --account=iitm
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=6:00:00
#SBATCH --output=logs/cxr-heval-%j.out
#SBATCH --error=logs/cxr-heval-%j.out

# Re-run ONLY the hard-tier + RMA evaluation (training already done; the earlier eval crashed
# on a non-typeable char, now fixed). Uses the existing checkpoints.
set -e
cd "$SLURM_SUBMIT_DIR"
export PATH=/home/ma25m004/.conda/envs/robot-sim/bin:$PATH
export MUJOCO_GL=disable SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 OMP_NUM_THREADS=1
W=${WORKERS:-24}; SEEDS=${SEEDS:-0 1 2}

echo "[$(date)] scripted agents"
for a in oracle random adaptive fixed; do
  python -m benchmark run --agent $a --all-hard --workers "$W" --tag hard_$a --out-dir results
done
echo "[$(date)] learned agents (bc, bc-gru, rma) per seed"
for s in $SEEDS; do
  python -m benchmark run --agent bc:checkpoints/hard_bc_s$s.pt  --name bc     --tag hard_bc_s$s  --all-hard --workers "$W" --out-dir results
  python -m benchmark run --agent bc:checkpoints/hard_bcr_s$s.pt --name bc-gru --tag hard_bcr_s$s --all-hard --workers "$W" --out-dir results
  python -m benchmark run --agent rma:checkpoints/rma_s$s.pt     --name rma    --tag rma_s$s      --all-hard --workers "$W" --out-dir results
done
echo "[$(date)] report"
python -m benchmark report results/hard_*.json results/rma_*.json --table hard || \
  python -m benchmark report results/hard_*.json results/rma_*.json --table splits
echo "[$(date)] DONE"
