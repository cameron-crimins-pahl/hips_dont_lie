#!/usr/bin/env bash
#SBATCH --job-name=trex-render
#SBATCH --partition=long
#SBATCH --time=00:30:00
#SBATCH --ntasks=4
#SBATCH --gres=gpu:a30:1
#SBATCH --mem=16G
#SBATCH --output=logs/render-%j.out
#SBATCH --error=logs/render-%j.err

# Render result videos on a GPU node. The login node has no GPU, so MuJoCo falls back to a
# software renderer there and the floor comes out glitchy. Submit from ~/trex-project;
# everything after the script name goes straight to make_videos.py:
#
#   sbatch render.sh --model best_models/sac-193040-c15dd99-57M.zip --cameras top_down --clean
#
# Sue-bodied models ("-sue-straight-", "-sue-") get the Sue XMLs (model_building/build_sue_body.py).
# Straight-trackway models (names containing "-straight-") get the straight XML automatically, and
# wider-neck models ("-wideneck-", "-neck20-", "-skull25-") their own XML. Models from commit fe2ec82 (e.g. the
# straight-trackway run sac-185288-fe2ec82) predate the trackway-relative inputs and midline start, so they get
# the straight XML and TREX_LEGACY_FRAME=1 (see trex_env.py).
# Videos land in ~/trex-project/scratch/test_videos/; progress is in logs/render-<job id>.out

if [ $# -eq 0 ]; then
    echo "usage: sbatch render.sh --model best_models/<model>.zip [make_videos.py options]"
    exit 1
fi
case "$*" in
    *-sue-straight-*) export TREX_XML=${TREX_XML:-trexml_GOLD22_sue_pd_straight.xml} ;;
    *-sue-*) export TREX_XML=${TREX_XML:-trexml_GOLD22_sue_pd.xml} ;;
    *-straight-*) export TREX_XML=${TREX_XML:-trexml_GOLD22_7500kg_pd_straight.xml} ;;
    *-wideneck-*) export TREX_XML=${TREX_XML:-trexml_GOLD22_7500kg_pd_wideneck.xml} ;;
    *-neck20-*) export TREX_XML=${TREX_XML:-trexml_GOLD22_7500kg_pd_neck20.xml} ;;
    *-skull25-*) export TREX_XML=${TREX_XML:-trexml_GOLD22_7500kg_pd_skull25.xml} ;;
    *-fe2ec82-*) export TREX_XML=${TREX_XML:-trexml_GOLD22_7500kg_pd_straight.xml} TREX_LEGACY_FRAME=${TREX_LEGACY_FRAME:-1} ;;
esac

export MUJOCO_GL=egl
module load uv
cd ~/trex-project
echo "Node: $SLURMD_NODENAME   XML: ${TREX_XML:-default (curved)}   legacy frame: ${TREX_LEGACY_FRAME:-0}   args: $*"

uv run python make_videos.py "$@"
