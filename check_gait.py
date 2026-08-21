import os
import glob
import re
from test_trex_SAC import generate_multi_camera_videos, RenderConfig, resolve_features
from config import BEST_MODEL_DIR

def latest_checkpoint(pattern="best_models/*.zip"):
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError("No checkpoints found")
    return max(files, key=os.path.getmtime)

if __name__ == "__main__":
    model_path = latest_checkpoint()
    print(f"Rendering from: {model_path}", flush=True)
    generate_multi_camera_videos(
        model_path,
        viz=RenderConfig(features=resolve_features("hud,gaitstrobe"), cameras=("side","top","front","diagonal")),
    )