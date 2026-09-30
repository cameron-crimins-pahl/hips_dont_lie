"""Journal-ready media from a trained policy (used by make_videos.py --journal / --stills).

- export_journal_video: an H.264 MP4 copy of a video, small enough for PLOS Supporting
  Information (they prefer <= 10 MB per video and accept < 20 MB).
- make_stills: still figures as PLOS figure files (TIFF, LZW, RGB, 300 dpi, <= 7.5 in wide,
  Arial): a filmstrip of frames at evenly spaced points along the path, a footfall gait
  diagram, and a map of where the feet landed against the target prints. A PNG preview is
  written next to each TIFF. Captions go in the manuscript, not in the figures.
"""
import io
import os
import shutil
import subprocess
import tempfile

import cv2
import mujoco
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

from test_trex_SAC import TRexGymWrapper, RenderConfig, render_frame
from viz_extras import foot_stance, FOLLOW_CAMERAS, follow_camera, track_point, clean_scene

LEFT, RIGHT = "#2a78d6", "#eb6834"        # left / right foot (colour-blind-safe pair)
NEUTRAL, INK, INK_2 = "#9a9893", "#0b0b0b", "#52514e"
DPI = 300
MAX_W_PX, MAX_H_PX = 2250, 2625           # PLOS limits at 300 dpi (7.5 x 8.75 in)
FOOT_GEOM = {"Left": "toe_3_1_L_z", "Right": "toe_3_1_R_x"}   # the env's foot reference points
STILL_DISTANCE = 10.0                     # follow-camera distance for stills (videos use 12 m)
STILL_ROWS = (0.06, 0.92)                 # vertical crop of each still: trims empty sky and floor


# ── video export ──────────────────────────────────────────────────────────────
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError("No ffmpeg found: run `uv sync` (installs imageio-ffmpeg) or install ffmpeg.")


def export_journal_video(src, dst, max_mb=9.5, height=720, fps=None):
    """Re-encode `src` as H.264 MP4 no larger than max_mb. Tries good constant quality first;
    if that is too big, encodes in two passes at the bitrate that fits (dropping to 480p, the
    PLOS-recommended size, if 720p would need too low a bitrate). Returns the size in MB."""
    ffmpeg = find_ffmpeg()
    cap = cv2.VideoCapture(src)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 1.0)
    cap.release()

    def encode(h, extra, passes=(None,)):
        common = ["-vf", f"scale=-2:{h}"] + (["-r", str(fps)] if fps else []) + \
                 ["-c:v", "libx264", "-preset", "slow", "-pix_fmt", "yuv420p", "-an"] + extra
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "pass")
            for p in passes:
                pass_args = [] if p is None else ["-pass", str(p), "-passlogfile", log]
                out = ([os.devnull, "-f", "mp4"] if p == 1 else ["-movflags", "+faststart", dst])
                subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src] + common + pass_args + out, check=True)
        return os.path.getsize(dst) / 1e6

    size = encode(height, ["-crf", "23"])
    if size <= max_mb:
        return size
    kbps = int(max_mb * 8000 * 0.96 / duration)           # 4% headroom for container overhead
    if kbps < 700 and height > 480:
        height = 480
    return encode(height, ["-b:v", f"{kbps}k", "-maxrate", f"{int(kbps * 1.5)}k", "-bufsize", f"{kbps * 2}k"],
                  passes=(1, 2))


# ── rollout capture ───────────────────────────────────────────────────────────
def record_rollout(model, xml_path, max_steps, width=1600, height=900, clean=False):
    """One deterministic episode from the standard start (same as the videos). Keeps the full
    state at every policy step so frames can be rendered afterwards at chosen moments."""
    viz = RenderConfig(features=frozenset(), width=width, height=height, clean=clean)
    wrapper = TRexGymWrapper(xml_path, render_mode="rgb_array", viz=viz)
    env = wrapper.env
    env.eval_mode = True
    obs, _ = wrapper.reset()
    hips = env.model.geom("HIPS").id
    rows, touchdowns, hits = [], [], []
    stance_prev = foot_stance(env)
    last = len(env.footprints) - 1
    for _ in range(max_steps):
        index_before, score_before = env.index, env.chain_score
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = wrapper.step(action)
        stance = foot_stance(env)
        for k, side in enumerate(("Left", "Right")):
            if stance[k] and not stance_prev[k]:
                touchdowns.append((side, env.data.geom_xpos[env.model.geom(FOOT_GEOM[side]).id][:2].copy()))
        stance_prev = stance
        # the target print was registered (the index stops at the last print, so there use its bonus)
        final_print = index_before == last and env.chain_score > score_before and not any(
            h["print_no"] == last + 1 for h in hits)
        if env.index > index_before or final_print:
            side = env.footprints[index_before][1]
            foot = env.data.geom_xpos[env.model.geom(FOOT_GEOM[side]).id][:2].copy()
            target = env.footprints[index_before][0][:2].copy()
            hits.append(dict(print_no=index_before + 1, side=side, foot=foot, target=target,
                             error=float(np.linalg.norm(foot - target)), time=float(env.data.time)))
        rows.append(dict(time=float(env.data.time), qpos=env.data.qpos.copy(), qvel=env.data.qvel.copy(),
                         hips_s=float(env.track.project(env.data.geom_xpos[hips])[0]),
                         hips_xy=env.data.geom_xpos[hips][:2].copy(), speed=env.path_speed(),
                         left=stance[0], right=stance[1]))
        if terminated or truncated:
            break
    return dict(wrapper=wrapper, rows=rows, touchdowns=touchdowns, hits=hits)


def _render_state(wrapper, row, camera):
    env = wrapper.env
    env.data.qpos[:] = row["qpos"]
    env.data.qvel[:] = row["qvel"]
    env.data.time = row["time"]
    mujoco.mj_forward(env.model, env.data)
    if camera not in FOLLOW_CAMERAS:
        return render_frame(wrapper.renderer, env, camera, wrapper.viz)
    if wrapper.viz.clean:
        clean_scene(wrapper.renderer, env.model)
    wrapper.renderer.update_scene(env.data, camera=follow_camera(env, FOLLOW_CAMERAS[camera], distance=STILL_DISTANCE))
    frame = wrapper.renderer.render()
    h = frame.shape[0]
    return frame[int(STILL_ROWS[0] * h):int(STILL_ROWS[1] * h)]


# ── figure helpers ────────────────────────────────────────────────────────────
def _style():
    have_arial = any(f.name == "Arial" for f in font_manager.fontManager.ttflist)
    if not have_arial:
        print("[stills] Arial not found; using the default sans-serif font. PLOS asks for "
              "Arial/Times/Symbol, so render the final figures on a machine with Arial.", flush=True)
    plt.rcParams.update({
        "font.family": "Arial" if have_arial else "sans-serif",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def save_plos_figure(fig, path_base):
    """Write path_base.tif (RGB, LZW, 300 dpi) and path_base.png (preview); check PLOS limits."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    plt.close(fig)
    img = Image.open(buf).convert("RGB")
    img.save(path_base + ".tif", compression="tiff_lzw", dpi=(DPI, DPI))
    img.save(path_base + ".png", dpi=(DPI, DPI))
    w, h = img.size
    mb = os.path.getsize(path_base + ".tif") / 1e6
    problems = [msg for bad, msg in ((w > MAX_W_PX, f"wider than {MAX_W_PX} px"), (h > MAX_H_PX, f"taller than {MAX_H_PX} px"),
                                     (w < 789, "narrower than 789 px"), (mb >= 10, "10 MB or more")) if bad]
    print(f"  {os.path.basename(path_base)}.tif  {w}x{h} px, {mb:.1f} MB" + (f"  PROBLEM: {', '.join(problems)}" if problems else ""),
          flush=True)


def _panel_label(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK,
            ha="right", va="bottom")


# ── figures ───────────────────────────────────────────────────────────────────
def filmstrip(run, path_base, n_frames=6, camera="follow_hips"):
    """Frames at evenly spaced distances along the path, from the travelling side camera."""
    rows = run["rows"]
    s = np.array([r["hips_s"] for r in rows])
    s0 = s[0]
    reach = np.maximum.accumulate(s - s0)
    picks = [int(np.argmax(reach >= d)) for d in np.linspace(0, reach[-1], n_frames)]
    frames = [_render_state(run["wrapper"], rows[i], camera) for i in picks]

    cols = 2
    nrows = int(np.ceil(n_frames / cols))
    tile_w = 7.5 / cols
    aspect = frames[0].shape[0] / frames[0].shape[1]
    fig, axes = plt.subplots(nrows, cols, figsize=(7.5, nrows * (tile_w * aspect + 0.3)))
    for k, ax in enumerate(np.ravel(axes)):
        ax.axis("off")
        if k >= n_frames:
            continue
        r = rows[picks[k]]
        ax.imshow(frames[k])
        ax.set_title(f"({chr(65 + k)})  t = {r['time']:.1f} s, {r['hips_s'] - s0:.1f} m along the trackway",
                     loc="left", fontsize=8, color=INK, pad=3)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.97, bottom=0.005, wspace=0.02, hspace=0.12)
    save_plos_figure(fig, path_base)


def gait_diagram(run, path_base, dt=0.05):
    """(A) when each foot is on the ground; (B) speed along the trackway."""
    rows = run["rows"]
    t = np.array([r["time"] for r in rows])
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.5, 3.6), sharex=True,
                               gridspec_kw=dict(height_ratios=[1, 1.4], hspace=0.35))
    for y, side, colour in ((1, "Left", LEFT), (0, "Right", RIGHT)):
        down = np.array([r[side.lower()] for r in rows], dtype=bool)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], down.astype(int), [0]])))
        for start, stop in zip(edges[::2], edges[1::2]):
            a.add_patch(plt.Rectangle((t[start] - dt, y - 0.32), (stop - start) * dt - 0.02, 0.64,
                                      facecolor=colour, edgecolor="none"))
    a.set_ylim(-0.6, 1.6)
    a.set_yticks([1, 0], ["Left foot", "Right foot"])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_title("Foot on the ground", loc="left", color=INK)
    _panel_label(a, "A", x=-0.1)

    b.plot(t, [r["speed"] for r in rows], color=INK_2, lw=1.2)
    b.axhline(0, color=NEUTRAL, lw=0.6)
    b.set_ylabel("Speed along\ntrackway (m/s)")
    b.set_xlabel("Time (s)")
    b.grid(axis="y", color="#e6e5e1", lw=0.5)
    _panel_label(b, "B", x=-0.1)
    a.set_xlim(0, max(t[-1], dt))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.92, bottom=0.13)
    save_plos_figure(fig, path_base)


def footfall_map(run, path_base):
    """(A) target prints, where each foot actually landed, and the path of the hips;
    (B) distance from each registered footfall to its target print."""
    env = run["wrapper"].env
    prints = np.array([env.footprints[i][0][:2] for i in range(len(env.footprints))])
    sides = [env.footprints[i][1] for i in range(len(env.footprints))]
    hit_nos = {h["print_no"] for h in run["hits"]}
    s = env.track.project(prints)[0]
    centre = np.array([track_point(env.track, v) for v in np.linspace(s[0] - 1.5, s[-1] + 1.5, 400)])
    hips = np.array([r["hips_xy"] for r in run["rows"]])

    span = np.ptp(np.vstack([prints, hips]), axis=0) + 2.0
    map_h = min(7.5 * span[1] / span[0], 4.2)
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.5, map_h + 2.2),
                               gridspec_kw=dict(height_ratios=[map_h, 1.6], hspace=0.45))
    a.plot(*centre.T, color=NEUTRAL, lw=0.8, zorder=1)
    a.plot(*hips.T, color=INK_2, lw=1.0, zorder=2)
    for i, (p, side) in enumerate(zip(prints, sides)):
        colour, marker = (LEFT, "o") if side == "Left" else (RIGHT, "s")
        hit = (i + 1) in hit_nos
        a.scatter(*p, s=46, marker=marker, facecolor=colour if hit else "white", edgecolor=colour,
                  linewidth=1.2, zorder=3)
        a.annotate(str(i + 1), p, xytext=(0, 6 if side == "Left" else -6), textcoords="offset points",
                   ha="center", va="bottom" if side == "Left" else "top", fontsize=7, color=INK_2)
    for side, xy in run["touchdowns"]:
        a.scatter(*xy, s=22, marker="x", color=LEFT if side == "Left" else RIGHT, linewidth=1.0, zorder=4)
    for h in run["hits"]:
        a.plot(*np.array([h["foot"], h["target"]]).T, color=INK, lw=0.6, zorder=3)
    a.set_aspect("equal")
    a.margins(x=0.03, y=0.12)
    a.set_xlabel("x (m)")
    a.set_ylabel("y (m)")
    handles = [plt.Line2D([], [], marker="o", ls="", mfc=LEFT, mec=LEFT, label="Left target (filled = reached)"),
               plt.Line2D([], [], marker="s", ls="", mfc=RIGHT, mec=RIGHT, label="Right target"),
               plt.Line2D([], [], marker="x", ls="", color=INK_2, label="Foot touchdown"),
               plt.Line2D([], [], color=INK_2, lw=1.0, label="Hips"),
               plt.Line2D([], [], color=NEUTRAL, lw=0.8, label="Trackway midline")]
    a.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=5, frameon=False,
             handletextpad=0.3, columnspacing=1.0, borderaxespad=0)
    _panel_label(a, "A", x=-0.06, y=1.1)

    n = len(prints)
    for h in run["hits"]:
        b.bar(h["print_no"], 100 * h["error"], width=0.7, color=LEFT if h["side"] == "Left" else RIGHT)
    b.set_xticks(range(1, n + 1), [f"{i}{'L' if sides[i - 1] == 'Left' else 'R'}" for i in range(1, n + 1)])
    b.set_xlim(0.4, n + 0.6)
    b.text(0.99, 0.95, f"{len(run['hits'])} of {n} targets reached", transform=b.transAxes, ha="right", va="top",
           fontsize=8, color=INK_2)
    b.set_xlabel("Target footprint (L = left foot, R = right foot)")
    b.set_ylabel("Foot-to-target\ndistance (cm)")
    b.grid(axis="y", color="#e6e5e1", lw=0.5)
    b.set_axisbelow(True)
    _panel_label(b, "B", x=-0.06)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.1)
    save_plos_figure(fig, path_base)


def make_stills(model, xml_path, out_dir, tag, max_steps=500, n_frames=6, camera="follow_hips", clean=False):
    _style()
    os.makedirs(out_dir, exist_ok=True)
    run = record_rollout(model, xml_path, max_steps, clean=clean)
    rows = run["rows"]
    print(f"[stills] episode: {rows[-1]['time']:.1f} s, {rows[-1]['hips_s'] - rows[0]['hips_s']:.1f} m along the "
          f"trackway, {len(run['hits'])} target prints reached", flush=True)
    filmstrip(run, os.path.join(out_dir, f"{tag}_filmstrip"), n_frames=n_frames, camera=camera)
    gait_diagram(run, os.path.join(out_dir, f"{tag}_gait"))
    footfall_map(run, os.path.join(out_dir, f"{tag}_footfalls"))
    run["wrapper"].close()
