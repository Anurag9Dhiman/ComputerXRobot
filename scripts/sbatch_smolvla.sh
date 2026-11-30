#!/bin/bash
#SBATCH --job-name=cxr-vla
#SBATCH --account=iitm
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --time=18:00:00
#SBATCH --output=logs/cxr-vla-%j.out
#SBATCH --error=logs/cxr-vla-%j.out

# Fine-tune SmolVLA on ComputerXRobot (SUBSET) and evaluate it. Runs entirely in the lerobot
# env (which also runs the sim). Pipeline: collect vision demos -> LeRobotDataset -> lerobot-train
# fine-tune from smolvla_base -> evaluate the fine-tuned policy on the benchmark.
set -e
cd "$SLURM_SUBMIT_DIR"
LE=/scratch/ma25m004/latent_repr/envs/lerobot
PY=$LE/bin/python
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 OMP_NUM_THREADS=2
export HF_HOME=/scratch/ma25m004/huggingface_cache
export HF_LEROBOT_HOME=/scratch/ma25m004/lerobot_home
export PATH=/home/ma25m004/.local/bin:$PATH
mkdir -p data checkpoints results logs

$PY -c "import torch;print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

TASKS="type_key switch_app type_text append_text search"   # subset, >=1 per level
N=${PER_TASK:-40}
STEPS=${STEPS:-4000}
ROOT=/scratch/ma25m004/lerobot_home/cxr/vla
CKPT_DIR=$SLURM_SUBMIT_DIR/checkpoints/smolvla_run

echo "[$(date)] 1) collect vision demos (subset)"
i=0
for t in $TASKS; do
  [ -f data/vla_vision_$t.npz ] || \
    $PY -m benchmark collect --split train --tasks $t --per-task $N --seed $((300+i)) --vision \
      --out data/vla_vision_$t.npz > data/vla_vision_$t.log 2>&1 &
  i=$((i+1)); [ $((i%5)) -eq 0 ] && wait
done
wait
DATA=$(for t in $TASKS; do printf 'data/vla_vision_%s.npz ' $t; done)

echo "[$(date)] 2) convert to LeRobotDataset"
$PY -m learning.smolvla_convert --data $DATA --repo-id cxr/vla --root $ROOT

echo "[$(date)] 3) fine-tune SmolVLA from smolvla_base ($STEPS steps)"
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=cxr/vla --dataset.root=$ROOT \
  --batch_size=32 --steps=$STEPS --num_workers=4 \
  --output_dir=$CKPT_DIR --save_freq=$STEPS --log_freq=100 \
  --policy.push_to_hub=false --policy.device=cuda --wandb.enable=false

PRETRAINED=$(ls -d $CKPT_DIR/checkpoints/*/pretrained_model | sort | tail -1)
echo "[$(date)] 4) evaluate SmolVLA ($PRETRAINED) on a subset (test), workers=1 (single GPU)"
$PY -m benchmark run --agent smolvla:$PRETRAINED --name smolvla --tag smolvla \
  --tasks $TASKS --per-task 3 --split test --workers 1 --out-dir results

echo "[$(date)] report"
$PY -m benchmark report results/smolvla_*.json --table splits || true
echo "[$(date)] DONE"
