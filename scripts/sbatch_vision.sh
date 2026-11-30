#!/bin/bash
#SBATCH --job-name=cxr-vis
#SBATCH --account=iitm
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=logs/cxr-vis-%j.out
#SBATCH --error=logs/cxr-vis-%j.out

# Vision-track baseline (learning/vision.py) on the SCALED 13-task benchmark: behaviour cloning
# from pixels. Collection + evaluation render four cameras per step (EGL on the GPU node);
# training uses the GPU. Reduced recipe for the deadline: 1 seed, fewer epochs.
set -e
cd "$SLURM_SUBMIT_DIR"
export PATH=/home/ma25m004/.conda/envs/robot-sim/bin:$PATH
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 OMP_NUM_THREADS=1
mkdir -p data checkpoints results logs

python -c "import torch;print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

N=${PER_TASK:-60}
EPOCHS=${EPOCHS:-20}
SEEDS=${SEEDS:-0}
W=${WORKERS:-8}
TASKS="type_key open_app close_window switch_app type_text clear_text open_file append_text close_via_menu search open_result edit_text write_note"

echo "[$(date)] collecting vision demos (one process per task)"
i=0
for t in $TASKS; do
  [ -f data/vision_train_$t.npz ] || \
    python -m benchmark collect --split train --tasks $t --per-task $N --seed $((200 + i)) --vision \
      --out data/vision_train_$t.npz > data/vision_train_$t.log 2>&1 &
  i=$((i + 1))
  # cap concurrency to the cpus we hold
  if [ $((i % 8)) -eq 0 ]; then wait; fi
done
wait
DATA=$(for t in $TASKS; do printf 'data/vision_train_%s.npz ' $t; done)

for s in $SEEDS; do
  echo "[$(date)] train vbc seed $s ($EPOCHS epochs)"
  [ -f checkpoints/vbc_s$s.pt ] || \
    python -m learning.vision train --data $DATA --epochs $EPOCHS --seed $s --out checkpoints/vbc_s$s.pt
  echo "[$(date)] evaluate vbc seed $s on the test splits"
  python -m benchmark run --agent vbc:checkpoints/vbc_s$s.pt --tag vbc_s$s --all-test --workers $W --out-dir results
done

echo "[$(date)] report"
python -m benchmark report results/vbc_*.json --table splits || true
echo "[$(date)] DONE"
