#!/usr/bin/env python
"""
Bare-bones CLI for rendering T. rex result videos from a saved policy .zip,
with per-feature overlay toggles. Runs headless (fine on ORCA / SLURM).

Examples
--------
# everything on, a few cameras:
python make_videos.py --model saved_models/trex_sac_final.zip \
    --cameras side,front,fixed_track

# clean biomechanics look: forces + gait diagram + Froude, no numeric HUD:
python make_videos.py --model saved_models/best_model.zip \
    --features grf,trail,gait --cameras side

# quick low-res preview (half size, short):
python make_videos.py --model saved_models/trex_sac_10000000_steps.zip \
    --features hud --width 960 --height 540 --max-steps 200

# compare two checkpoints (run twice; files are tagged by model name):
python make_videos.py --model saved_models/trex_sac_10000000_steps.zip --cameras side
python make_videos.py --model saved_models/trex_sac_final.zip           --cameras side

Feature tokens: hud, grf, trail, trackway, froude, chronogram
  aliases: 'all' (everything except minimap), 'none', 'gait' (= froude + chronogram)
Run `python make_videos.py --list-features` for the annotated list.
"""
import argparse
import os
import sys

from test_trex_SAC import (
    generate_multi_camera_videos,
    RenderConfig,
    resolve_features,
    ALL_FEATURES,
)

FEATURE_HELP = {
    "hud":        "numeric overlay + dwell ticker (top-left)",
    "grf":        "ground-reaction-force arrows at the feet",
    "trail":      "CoM ribbon + ground-projected balance dot",
    "trackway":   "footprints light up green as the correct foot lands",
    "froude":     "speed / Froude number / WALK-RUN verdict (top-right)",
    "chronogram": "scrolling footfall gait strip (bottom)",
    "minimap":    "top-down trackway: target prints vs prints actually made (not in 'all'; add it by name)",
    "hipcompass": "hip yaw relative to the trackway direction (top-right)",
}


def build_parser():
    p = argparse.ArgumentParser(
        description="Render T. rex result videos with toggleable overlays.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--model", help="path to a saved SAC .zip")
    p.add_argument("--cameras", default="fixed_track,side,front",
                   help="comma list (default: fixed_track,side,front). "
                        "options: diagonal,target,side,front,top,fixed_track")
    p.add_argument("--features", default="all",
                   help="comma list of overlays, or all/none/gait (default: all = everything except "
                        "minimap; use 'all,minimap' to include it)")
    p.add_argument("--outdir", default=None,
                   help="output dir (default: TEST_VIDEOS_DIR from config)")
    p.add_argument("--max-steps", type=int, default=500,
                   help="policy steps per video (20 steps = 1 s of simulated time; default 500 = 25 s)")
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--speed", type=float, default=1.0,
                   help="playback speed vs simulated real time, at any --fps (default 1 = real time). "
                        "e.g. '--speed 0.3' = slow motion. Physics ticks 200x/s, so the slowest "
                        "allowed speed is fps/200 (0.3x at 60 fps). '--speed 0' switches to the "
                        "old one-frame-per-step mode controlled by --frames-per-step.")
    p.add_argument("--frames-per-step", type=int, default=1, choices=[1, 2, 5, 10],
                   help="only with --speed 0: frames rendered per policy step. Sim runs at 20 "
                        "steps/s, so playback speed = fps / (20 * frames-per-step).")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--list-features", action="store_true",
                   help="print the available feature toggles and exit")
    return p


def main():
    args = build_parser().parse_args()

    if args.list_features:
        print("Available features:")
        for k in ALL_FEATURES:
            print(f"  {k:<11} {FEATURE_HELP[k]}")
        print("  aliases: all (everything except minimap), none, gait (= froude + chronogram)")
        return

    if not args.model:
        print("error: --model is required (path to a .zip).\n", file=sys.stderr)
        build_parser().print_usage(sys.stderr)
        sys.exit(2)

    if not os.path.exists(args.model) and not os.path.exists(args.model + ".zip"):
        print(f"error: model not found: {args.model}", file=sys.stderr)
        sys.exit(2)

    try:
        features = resolve_features(args.features)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)

    viz = RenderConfig(
        features=features,
        cameras=tuple(c.strip() for c in args.cameras.split(",") if c.strip()),
        max_steps=args.max_steps,
        fps=args.fps,
        frames_per_step=args.frames_per_step,
        speed=args.speed,
        width=args.width,
        height=args.height,
    )

    generate_multi_camera_videos(args.model, viz=viz, output_dir=args.outdir)


if __name__ == "__main__":
    main()
