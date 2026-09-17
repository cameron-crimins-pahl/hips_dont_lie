#!/usr/bin/env bash
#SBATCH --job-name=trex-sac
#SBATCH --partition=long           # max 7 days
#SBATCH --time=7-00:00:00         #  adjust if needed
#SBATCH --ntasks=8                 # CPU cores for environment stepping
#SBATCH --gres=gpu:a30:1         # 1 A30 GPU
#SBATCH --mem=32G
#SBATCH --output=logs/trex-%j.out  # stdout  (%j = job ID)
#SBATCH --error=logs/trex-%j.err   # stderr

# ── Headless GPU rendering (required — no display on compute nodes) ────────────
export MUJOCO_GL=egl

# ── wandb logging: offline until compute-node internet access is confirmed ────
# Writes local run files only, no network calls. Sync later from a machine
# that has internet: `wandb sync $SCRATCH_DIR/wandb/offline-run-...`
# (or from results/wandb/... after this script copies it home below).
# Flip to "online" here once compute-node egress is confirmed, for live
# dashboards with zero manual syncing.
export WANDB_MODE=offline

# ── Point all scratch output to /scratch for faster I/O ───────────────────────
export SCRATCH_DIR=$HOME/scratch/trex-sac-$SLURM_JOB_ID
mkdir -p $SCRATCH_DIR

# ── Activate Python environment ───────────────────────────────────────────────
module load uv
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
cp -r $SCRATCH_DIR/wandb ~/trex-project/results/
echo "Done. Results copied to ~/trex-project/results/"
echo "To upload this run's wandb data: wandb sync ~/trex-project/results/wandb/offline-run-*"
