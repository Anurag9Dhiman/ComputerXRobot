#!/bin/sh
# Regenerate every paper figure and plot from whatever is on disk. Re-run as jobs land.
# Plots are CPU-only (robot-sim env). The rendered GIFs/stills need a GPU node (EGL): run
# scripts/sbatch_figures.sh for those.
set -e
cd "$(dirname "$0")/.."
export PATH=/home/ma25m004/.conda/envs/robot-sim/bin:$PATH
export MUJOCO_GL=disable PYGAME_HIDE_SUPPORT_PROMPT=1
mkdir -p docs/figures

echo "== result plots =="
# Standard tier (bc / random / oracle across the four scene splits)
ls results/std-*.json >/dev/null 2>&1 && \
  python -m benchmark.plot results/std-*.json --out docs/figures/results_standard.png && echo "  standard ok"
# Hard tier (bc, bc-gru, rma, adaptive ... on hard_test / hard_test_ood)
ls results/hard_*.json >/dev/null 2>&1 && \
  python -m benchmark.plot results/hard_*.json results/rma_*.json --hard --out docs/figures/results_hard.png && echo "  hard ok"
# Vision track (vbc, dino-vbc, smolvla)
ls results/vbc_*.json results/dinovbc_*.json results/smolvla_*.json >/dev/null 2>&1 && \
  python -m benchmark.plot results/vbc_*.json results/dinovbc_*.json results/smolvla_*.json results/vbcsub_*.json \
    --vision --out docs/figures/results_vision.png && echo "  vision ok"

echo "== result tables (markdown) =="
python -m benchmark report results/std-*.json --table splits > docs/figures/table_standard.md 2>/dev/null && echo "  table_standard"
ls results/hard_*.json >/dev/null 2>&1 && \
  python -m benchmark report results/hard_*.json results/rma_*.json --table hard > docs/figures/table_hard.md 2>/dev/null && echo "  table_hard"

echo "== inventory of figures =="
ls -la docs/figures
