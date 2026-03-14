#!/usr/bin/env bash
#SBATCH --job-name=trex-test
#SBATCH --partition=short          # 4 hour max — fine for a smoke test
#SBATCH --time=00:30:00
#SBATCH --ntasks=2
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=16G
#SBATCH --output=logs/trex-test-%j.out
#SBATCH --error=logs/trex-test-%j.err

export MUJOCO_GL=egl
export SCRATCH_DIR=/scratch/$USER/trex-test-$SLURM_JOB_ID
mkdir -p $SCRATCH_DIR

source /software/builds/uv/env
cd ~/trex-project

echo "=== SMOKE TEST ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURMD_NODENAME"
nvidia-smi

# Run only 5000 steps to verify everything loads and renders without errors
uv run python -c "
import os
os.environ['MUJOCO_GL'] = 'egl'
os.environ['SCRATCH_DIR'] = '$SCRATCH_DIR'

from test_trex_SAC import TRexGymWrapper
from stable_baselines3 import SAC
from config import XML_PATH

print('Loading environment...')
env = TRexGymWrapper(XML_PATH)
obs, _ = env.reset()
print(f'Obs shape: {obs.shape}')
print(f'Action size: {env.action_space.shape}')

model = SAC('MlpPolicy', env, verbose=1)
print('Running 5000 training steps...')
model.learn(total_timesteps=5000, progress_bar=True)
env.close()
print('SUCCESS: Environment and training loop work correctly.')

# Test headless render
print('Testing headless render...')
render_env = TRexGymWrapper(XML_PATH, render_mode='rgb_array')
render_env.reset()
frame = render_env.render()
print(f'Frame shape: {frame.shape}')
render_env.close()
print('SUCCESS: Headless rendering works.')
"

echo "Smoke test completed at $(date)"
