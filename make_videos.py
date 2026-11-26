#!/usr/bin/env python
"""
Bare-bones CLI for rendering T. rex result videos from a saved policy .zip,
with per-feature overlay toggles. Runs headless (fine on ORCA / SLURM).

Examples
--------
# everything on, a few cameras:
python make_videos.py --model saved_models/trex_sac_final.zip \
    --cameras follow_hips,front,fixed_track

# clean biomechanics look: forces + gait diagram + Froude, no numeric HUD:
python make_videos.py --model saved_models/best_model.zip \
    --features grf,trail,gait --cameras follow_hips

# clean versions of the usual videos: no overlays, markers or text at all (files end in _clean):
python make_videos.py --model best_models/<model>.zip --clean

# only the fixed overhead view of the whole trackway (like the minimap, but the real scene):
python make_videos.py --model best_models/<model>.zip --cameras top_down --clean

# for the paper: a journal-sized H.264 copy of each video, plus still figures (TIFF):
python make_videos.py --model best_models/<model>.zip --cameras follow_hips \
    --features none --journal --stills

# quick low-res preview (half size, short):
python make_videos.py --model saved_models/trex_sac_10000000_steps.zip \
    --features hud --width 960 --height 540 --max-steps 200

# compare two checkpoints (run twice; files are tagged by model name):
python make_videos.py --model saved_models/trex_sac_10000000_steps.zip --cameras follow_hips
python make_videos.py --model saved_models/trex_sac_final.zip           --cameras follow_hips

Feature tokens: hud, grf, trail, trackway, froude, chronogram
  aliases: 'all' (everything except minimap), 'none', 'gait' (= froude + chronogram)
Run `python make_videos.py --list-features` for the annotated list.
"""
import argparse
import os
import sys

from test_trex_SAC import (
    generate_multi_camera_videos,
    use_gaze_settings_of,
    RenderConfig,
    resolve_features,
    ALL_FEATURES,
)
from config import XML_PATH, TEST_VIDEOS_DIR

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
    p.add_argument("--cameras", default="fixed_track,follow_hips,front,top_down",
                   help="comma list, or 'none' for no videos (default: fixed_track,follow_hips,front,top_down). "
                        "Model cameras: diagonal, diag_front, front, top, foot, fixed_track, "
                        "fixed_track_middle, track, follow_close. Travelling cameras that stay beside "
                        "the animal along the trackway, seen from its right: follow_hips, follow_head. "
                        "Travelling camera ahead of the animal, looking back at its face: follow_front. Travelling "
                        "three-quarter front view from its left on a black background, framed like Tippett Studio's "
                        "go-motion T. rex walk test for Jurassic Park (use with --clean): tippett. Fixed "
                        "map-style view straight down on the whole trackway: top_down")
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
    p.add_argument("--clean", action="store_true",
                   help="no overlays or markers at all: no HUD or text, minimap, gait strip, compass, centre of "
                        "mass, contact or joint markers, or toe collision spheres; just the animal, the ground and "
                        "the footprints. Files end in _clean, so they don't overwrite the annotated versions")
    p.add_argument("--fleshed", action="store_true",
                   help="draw the three trunk segments as solid bodies (each rib cage's convex hull) instead of bare "
                        "ribs. Drawing only: the physics and the walk are unchanged. Files get _fleshed in the name")
    p.add_argument("--ribs", nargs="?", const="smooth", default="", choices=("smooth", "blocky"),
                   help="draw a fuller rib cage: three ribs a side on each trunk segment instead of one, tapering "
                        "toward the hips; '--ribs' or '--ribs smooth' for round ribs (files get _ribs), '--ribs blocky' "
                        "for ribs built of 4 cm blocks (files get _blockyribs). Drawing only: the physics and the walk "
                        "are unchanged")
    p.add_argument("--spines", action="store_true",
                   help="draw a neural arch and spine on every vertebra, chevrons under the front two-thirds of the tail and a "
                        "pair of short cervical ribs under each neck vertebra, as flat-faced blocks: spines are plates, low on the "
                        "neck, tall with a wider top on the trunk, leaning back further and getting lower along the tail; "
                        "chevrons are slim rods leaning back and widening into a blade. Rough tyrannosaur shapes, not a "
                        "specimen's measurements. Drawing only: the physics and the walk are unchanged. Files get _spines in the name")
    p.add_argument("--gastralia", action="store_true",
                   help="draw pseudo-gastralia: rows of slim belly ribs from the pubic boot forward to the front of the rib "
                        "cage, each a U across the belly from one flank to the other (blocks with '--ribs blocky', round "
                        "otherwise). Not a specific specimen's gastral basket. Drawing only: the physics and the walk are "
                        "unchanged. Files get _gastralia in the name")
    p.add_argument("--journal", action="store_true",
                   help="also write <video>_journal.mp4: H.264, 720p (480p if needed), no bigger than "
                        "--journal-mb, for journal Supporting Information")
    p.add_argument("--journal-mb", type=float, default=9.5,
                   help="size limit for --journal videos in MB (default 9.5; PLOS prefers <= 10)")
    p.add_argument("--stills", action="store_true",
                   help="also write still figures for the paper (PLOS TIFF + PNG preview) to "
                        "<outdir>/figures_<model>: a filmstrip, a gait diagram, and a footfall map")
    p.add_argument("--still-frames", type=int, default=6,
                   help="number of filmstrip frames, evenly spaced along the path (default 6)")
    p.add_argument("--still-camera", default="follow_hips",
                   help="camera for the filmstrip (default follow_hips)")
    return p


def main():
    args = build_parser().parse_args()
    if args.model:
        use_gaze_settings_of(args.model)  # same head-orientation setup the model was trained with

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

    cameras = () if args.cameras.strip().lower() == "none" else \
        tuple(c.strip() for c in args.cameras.split(",") if c.strip())
    viz = RenderConfig(
        features=features,
        cameras=cameras,
        max_steps=args.max_steps,
        fps=args.fps,
        frames_per_step=args.frames_per_step,
        speed=args.speed,
        width=args.width,
        height=args.height,
        clean=args.clean,
        fleshed=args.fleshed,
        ribs=args.ribs,
        spines=args.spines,
        gastralia=args.gastralia,
    )

    outdir = args.outdir or TEST_VIDEOS_DIR
    videos = generate_multi_camera_videos(args.model, viz=viz, output_dir=outdir)

    if args.journal or args.stills:
        from paper_figures import export_journal_video, make_stills
    if args.journal:
        for path in videos:
            dst = os.path.splitext(path)[0] + "_journal.mp4"
            print(f"Saved {dst} ({export_journal_video(path, dst, max_mb=args.journal_mb):.1f} MB)", flush=True)
    if args.stills:
        from stable_baselines3 import SAC
        tag = os.path.splitext(os.path.basename(args.model))[0]
        make_stills(SAC.load(args.model), XML_PATH, os.path.join(outdir, f"figures_{tag}"), tag,
                    max_steps=args.max_steps, n_frames=args.still_frames, camera=args.still_camera, clean=args.clean)


if __name__ == "__main__":
    main()
