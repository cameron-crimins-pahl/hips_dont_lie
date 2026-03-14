#!/usr/bin/env bash
#SBATCH --job-name=trex-sac
#SBATCH --partition=long           # up to 20 days — enough for 20M steps
#SBATCH --time=10-00:00:00         # 10 days; adjust if needed
#SBATCH --ntasks=8                 # CPU cores for environment stepping
#SBATCH --gres=gpu:l40s:1          # 1 L40S GPU (preferred for ML workloads)
#SBATCH --mem=32G
#SBATCH --output=logs/trex-%j.out  # stdout  (%j = job ID)
#SBATCH --error=logs/trex-%j.err   # stderr

# ── Headless GPU rendering (required — no display on compute nodes) ────────────
export MUJOCO_GL=egl

# ── Point all scratch output to /scratch for faster I/O ───────────────────────
export SCRATCH_DIR=/scratch/$USER/trex-sac-$SLURM_JOB_ID
mkdir -p $SCRATCH_DIR

# ── Activate Python environment ───────────────────────────────────────────────
source /software/builds/uv/env
cd ~/trex-project

# ── Print job info for the log ────────────────────────────────────────────────
echo "========================================"
echo "Job ID:        $SLURM_JOB_ID"
echo "Node:          $SLURMD_NODENAME"
echo "Scratch dir:   $SCRATCH_DIR"
echo "Started:       $(date)"
echo "========================================"
nvidia-smi   # confirm GPU is visible

# ── Run training ──────────────────────────────────────────────────────────────
uv run python test_trex_SAC.py

# ── Copy outputs back to home when done (scratch is not backed up) ────────────
echo "Training finished at $(date). Copying results home..."
cp -r $SCRATCH_DIR/saved_models   ~/trex-project/results/
cp -r $SCRATCH_DIR/training_videos ~/trex-project/results/
cp -r $SCRATCH_DIR/tensorboard_logs ~/trex-project/results/
echo "Done. Results copied to ~/trex-project/results/"
