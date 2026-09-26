"""
config.py — centralized paths for the T-Rex SAC project.
Edit BASE_DIR to match where you uploaded the project on ORCA.
Everything else resolves automatically.
"""
import os

# ── Root of your project on ORCA ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── MuJoCo XML model ──────────────────────────────────────────────────────────
# TREX_XML overrides the body for one command, e.g. to render an old checkpoint with the body it was
# trained on:  TREX_XML=trexml_GOLD22.xml uv run python make_videos.py --model ...
XML_PATH = os.path.join(BASE_DIR, os.environ.get("TREX_XML", "trexml_GOLD22_7500kg_pd.xml"))

# ── Output directories (use /scratch for speed; copied home when done) ────────
SCRATCH_ROOT = os.environ.get("SCRATCH_DIR", os.path.join(BASE_DIR, "scratch"))

SAVED_MODELS_DIR    = os.path.join(BASE_DIR, "saved_models")
BEST_MODEL_DIR      = os.path.join(BASE_DIR, "best_models")
TRAINING_VIDEOS_DIR = os.path.join(SCRATCH_ROOT, "training_videos")
TEST_VIDEOS_DIR     = os.path.join(SCRATCH_ROOT, "test_videos")
TENSORBOARD_LOG_DIR = os.path.join(SCRATCH_ROOT, "tensorboard_logs")
LOG_DIR             = os.path.join(SCRATCH_ROOT, "logs")

# Create all output dirs on import
for _d in [SAVED_MODELS_DIR, BEST_MODEL_DIR, TRAINING_VIDEOS_DIR,
           TEST_VIDEOS_DIR, TENSORBOARD_LOG_DIR, LOG_DIR]:
    os.makedirs(_d, exist_ok=True)