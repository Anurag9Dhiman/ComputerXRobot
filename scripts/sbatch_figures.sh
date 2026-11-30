#!/bin/bash
#SBATCH --job-name=cxr-fig
#SBATCH --account=iitm
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=2:00:00
#SBATCH --output=logs/cxr-fig-%j.out
#SBATCH --error=logs/cxr-fig-%j.out

# Paper figures: robot-movement filmstrips, perception overlays with ground-truth boxes, and
# dashboard stills. Rendering needs a real GL context -> EGL on a GPU node.
set -e
cd "$SLURM_SUBMIT_DIR"
export PATH=/home/ma25m004/.conda/envs/robot-sim/bin:$PATH
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
mkdir -p docs/figures logs

python -c "import torch;print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "[$(date)] perception GIF: a NEW task (edit_text) + an old one (search)"
python main.py demo --view perception \
  --task edit_text --text "meeting at 10=>meeting at 11" \
  --task search --text "mouse control" \
  --gif docs/figures/fig_perception_newtasks.gif --gif-width 960 --speed 1.25

echo "[$(date)] dashboard GIF: 3D scene + robot cam + screen + task status"
python main.py demo --view dashboard --task append_text --text "ship it" \
  --gif docs/figures/fig_dashboard_append.gif --speed 1.5

echo "[$(date)] annotation stills (ground-truth boxes) per camera"
for cam in keyboard_cam screen_cam mouse_cam; do
  python main.py annotate --camera $cam --out docs/figures/fig_annot_$cam.png || true
done

echo "[$(date)] DONE"
ls -la docs/figures