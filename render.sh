#!/usr/bin/env bash
#SBATCH --job-name=trex-render
#SBATCH --partition=long
#SBATCH --time=00:30:00
#SBATCH --ntasks=4
#SBATCH --gres=gpu:a30:1
#SBATCH --mem=16G
#SBATCH --output=logs/render-%j.out
#SBATCH --error=logs/render-%j.err

export MUJOCO_GL=egl
module load uv
cd ~/trex-project

uv run python make_videos.py --model best_models/sac-130514-4de47ae-52M.zip \
    --cameras fixed_track --features hud,gaitstrobe --max-steps 500