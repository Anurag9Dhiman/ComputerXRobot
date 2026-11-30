#!/bin/bash
#SBATCH --job-name=cxr-dagger
#SBATCH --account=iitm
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/cxr-dagger-%j.out
#SBATCH --error=logs/cxr-dagger-%j.out

# DAgger for the recurrent agents on the hard tier: bc-gru and rma (our learned online-adapter).
# The oracle's actions depend on hidden state the policy cannot see, so a BC student drifts;
# DAgger rolls out the student, the oracle labels the states it visits, and we retrain. This is
# what lifts the recurrent / rma agents to competitive OOD performance.
set -e
cd "$SLURM_SUBMIT_DIR"
export PATH=/home/ma25m004/.conda/envs/robot-sim/bin:$PATH
export MUJOCO_GL=disable SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 OMP_NUM_THREADS=1
mkdir -p data checkpoints results logs

W=${WORKERS:-24}; SEEDS=${SEEDS:-0 1}; N=${DAGGER_PER_TASK:-20}; EPOCHS=${EPOCHS:-50}

base_data() { [ "$1" = rma ] && echo data/rma_hard_train.npz || echo data/hard_train.npz; }
retrain() {  # $1=variant $2=out $3..=data
  v=$1; out=$2; shift 2
  if [ "$v" = rma ]; then python -m learning.rma --data "$@" --epochs $EPOCHS --seed $SEED --out "$out"
  else python main.py train --recurrent --data "$@" --epochs $EPOCHS --seed $SEED --out "$out"; fi
}

for s in $SEEDS; do
  SEED=$s
  for v in bcr rma; do
    student=checkpoints/hard_${v}_s$s.pt
    data=$(base_data $v)
    for i in 1 2; do
      [ -f data/dagger_${v}_s${s}_$i.npz ] || \
        python -m benchmark collect --split hard_train --per-task $N --student $student --workers $W \
          --out data/dagger_${v}_s${s}_$i.npz
      data="$data data/dagger_${v}_s${s}_$i.npz"
      [ -f checkpoints/hard_${v}_dagger${i}_s$s.pt ] || retrain $v checkpoints/hard_${v}_dagger${i}_s$s.pt $data
      student=checkpoints/hard_${v}_dagger${i}_s$s.pt
    done
  done
done

echo "[$(date)] evaluate DAgger agents on hard_test + hard_test_ood"
for s in $SEEDS; do
  python -m benchmark run --agent bc:checkpoints/hard_bcr_dagger2_s$s.pt --name bc-gru-dagger --tag hard_bcrd_s$s --all-hard --workers $W --out-dir results
  python -m benchmark run --agent rma:checkpoints/hard_rma_dagger2_s$s.pt --name rma-dagger --tag hard_rmad_s$s --all-hard --workers $W --out-dir results
done
echo "[$(date)] DONE"
