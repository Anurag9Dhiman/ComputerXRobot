#!/bin/bash
#SBATCH --job-name=cxr-dino
#SBATCH --account=iitm
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=6:00:00
#SBATCH --output=logs/cxr-dino-%j.out
#SBATCH --error=logs/cxr-dino-%j.out

# Frozen-DINOv2 vision baseline (learning/vision_dino.py). Reuses the vision demos collected by
# the vbc job. Trains the head (features precomputed on GPU) and evaluates on a SUBSET (per-step
# DINOv2 eval is heavy). Compare against the from-scratch vbc on the same subset.
set -e
cd "$SLURM_SUBMIT_DIR"
export PATH=/home/ma25m004/.conda/envs/robot-sim/bin:$PATH
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 OMP_NUM_THREADS=2
export HF_HOME=/scratch/ma25m004/huggingface_cache
mkdir -p checkpoints results logs

python -c "import torch;print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
TASKS="type_key switch_app type_text append_text search edit_text"   # subset, one+ per level
DATA=$(for t in type_key open_app close_window switch_app type_text clear_text open_file append_text close_via_menu search open_result edit_text write_note; do \
         [ -f data/vision_train_$t.npz ] && printf 'data/vision_train_%s.npz ' $t; done)
echo "training data: $DATA"

echo "[$(date)] train dino-vbc"
[ -f checkpoints/dinovbc_s0.pt ] || \
  python -m learning.vision_dino train --data $DATA --epochs 25 --seed 0 --out checkpoints/dinovbc_s0.pt

echo "[$(date)] evaluate dino-vbc on a subset (test + test_dynamics)"
for SPLIT in test test_dynamics; do
  python -m benchmark run --agent dinovbc:checkpoints/dinovbc_s0.pt --name dino-vbc --tag dinovbc_s0 \
    --tasks $TASKS --per-task 5 --split "$SPLIT" --workers 2 --out-dir results
  # matched from-scratch vbc on the SAME subset, for a fair comparison
  [ -f checkpoints/vbc_s0.pt ] && python -m benchmark run --agent vbc:checkpoints/vbc_s0.pt --name vbc-subset \
    --tag vbcsub_s0 --tasks $TASKS --per-task 5 --split "$SPLIT" --workers 2 --out-dir results
done
echo "[$(date)] report"
python -m benchmark report results/dinovbc_*.json results/vbcsub_*.json --table splits || true
echo "[$(date)] DONE"
