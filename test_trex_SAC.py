import os
import numpy as np
import gymnasium as gym
import cv2
import mujoco
import torch as th
import glob, re
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, CheckpointCallback

import subprocess

from dataclasses import dataclass, replace

from viz_extras import (
    tune_force_scale, set_vis_flags, update_trackway_colors,
    decorate_scene, draw_readouts, clear_trails, update_scene_for, clean_scene, flesh_out, add_ribs, add_spines,
    add_gastralia,
)
from trex_env import TRexEnv, SUBSTEPS_PER_STEP, uses_position_control, gaze_settings, head_settings, HEAD_RAMP
from config import (
    XML_PATH,
    SAVED_MODELS_DIR,
    BEST_MODEL_DIR,
    TRAINING_VIDEOS_DIR,
    TEST_VIDEOS_DIR,
    TENSORBOARD_LOG_DIR,
    LOG_DIR,
)

CAMERA = "fixed_track"


# ──────────────────────────────────────────────────────────────────────────────
# Render feature config  (which overlays/decorations to draw)
# ──────────────────────────────────────────────────────────────────────────────
#   hud        numeric overlay + dwell ticker      (add_height_overlay)
#   grf        ground-reaction-force arrows        (contactforce vis flag)
#   trail      CoM ribbon + balance dot            (decorate_scene)
#   trackway   footprints light up on contact      (update_trackway_colors)
#   froude     speed / Froude / WALK-RUN readout   (draw_readouts)
#   chronogram footfall gait strip                 (draw_readouts)
#   minimap    top-down trackway: target vs actual (draw_readouts); opt-in, not part of 'all'
#  swingpath - the visualizer for the swing path of the foot in the x/z planes
ALL_FEATURES = ("hud", "grf", "trail", "trackway", "froude", "chronogram", "minimap", "hipcompass")
OPT_IN_FEATURES = ("minimap",)  # drawn only when named explicitly, e.g. --features all,minimap
DEFAULT_FEATURES = frozenset(f for f in ALL_FEATURES if f not in OPT_IN_FEATURES)


@dataclass
class RenderConfig:
    features: frozenset = DEFAULT_FEATURES
    cameras: tuple = ("diagonal", "target", "side", "front", "top", "fixed_track")
    max_steps: int = 500
    fps: int = 20
    width: int = 1920
    height: int = 1080
    frames_per_step: int = 1  # must divide SUBSTEPS_PER_STEP (1, 2, 5, 10)
    speed: float = None       # if set, frames are scheduled by sim time so playback = speed x real time
                              # at any fps (overrides frames_per_step). speed=1 -> real time.
    clean: bool = False       # no overlays or MuJoCo markers at all (see viz_extras.clean_scene)
    fleshed: bool = False     # trunk drawn as solid bodies instead of bare ribs (see viz_extras.flesh_out)
    ribs: str = ""            # fuller rib cage, three ribs a side per trunk segment: "smooth" or "blocky" (see
                              # viz_extras.add_ribs); "" = the model's own ribs
    spines: bool = False      # neural arches and spines, chevrons and cervical ribs as blocks (see viz_extras.add_spines)
    gastralia: bool = False   # pseudo-gastralia under the belly, blocky with ribs="blocky" (see viz_extras.add_gastralia)

def find_matching_buffer(resume_path, search_dirs=("saved_models", "best_models")):
    """Find the replay buffer saved with resume_path: first the one beside it
    (<name>_replay_buffer.pkl, as BestModelSaver writes them, or for a periodic
    checkpoint <prefix>_<N>_steps.zip its <prefix>_replay_buffer_<N>_steps.pkl),
    else one with a matching step count in the given directories. Step counts alone can match
    another run's buffer, which is why the exact pair is tried first.
    Returns the buffer path if found, else None."""
    pair = re.sub(r"\.zip$", "", resume_path) + "_replay_buffer.pkl"
    if os.path.exists(pair):
        return pair
    m = re.match(r"(.*)_(\d+)_steps$", re.sub(r"\.zip$", "", resume_path))
    if m:
        pair = f"{m.group(1)}_replay_buffer_{m.group(2)}_steps.pkl"
        if os.path.exists(pair):
            return pair
    m = re.search(r"(\d+)M", os.path.basename(resume_path))
    if not m:
        print(f"[resume] Could not parse step count from {resume_path}; skipping buffer match.", flush=True)
        return None
    step_count = int(m.group(1)) * 1_000_000

    candidates = []
    for d in search_dirs:
        candidates += glob.glob(os.path.join(d, "*replay_buffer*.pkl"))

    for c in candidates:
        base = os.path.basename(c)
        m2 = re.search(r"_(\d+)_steps", base)
        if m2:
            c_steps = int(m2.group(1))
        else:
            m3 = re.search(r"-(\d+)M", base)
            if not m3:
                continue
            c_steps = int(m3.group(1)) * 1_000_000
        if c_steps == step_count:
            return c
    return None


def get_run_tag():
    """Build a tag like '95529-7358fa7' from SLURM job id + short git commit, with '-straight' added
    for the straight-trackway model so its checkpoints and logs can't be confused with curved runs,
    '-sue' for the body with Sue's proportions (model_building/build_sue_body.py; '-sue-straight' on the straight trackway),
    '-wideneck' / '-neck20' / '-skull25' for the wider-neck bodies (render.sh picks each one's XML from the name), and e.g. '-face8h3b40' for head-aiming runs (target 8 steps ahead, each kept 3 steps, lock-on
    bonus 40) or '-head4a40s8' for steady-head runs (target 4 m ahead, aim 40, steadiness 8;
    '-headp4a80s8' when the head locks onto the print 4 ahead, '...s8r16-24' when the head terms phase in
    from 16M to 24M steps instead of 8M to 16M)."""
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
        ).decode().strip()
    except Exception:
        commit = "nogit"
    trackway = "-sue" if "sue" in os.path.basename(XML_PATH) else ""   # Sue's proportions (build_sue_body.py)
    trackway += "-straight" if "straight" in os.path.basename(XML_PATH) else ""
    trackway += "-wideneck" if "wideneck" in os.path.basename(XML_PATH) else ""
    trackway += "-neck20" if "neck20" in os.path.basename(XML_PATH) else ""
    trackway += "-skull25" if "skull25" in os.path.basename(XML_PATH) else ""
    gaze_on, steps, hold, bonus = gaze_settings()
    gaze = f"-face{steps}h{hold}b{bonus:g}" if gaze_on else ""
    head_on, ahead, aim, steady, prints = head_settings()
    target = f"p{prints}" if prints else f"{ahead:g}"
    ramp = f"r{HEAD_RAMP[0] / 1e6:g}-{HEAD_RAMP[1] / 1e6:g}" if HEAD_RAMP != (8e6, 16e6) else ""
    head = f"-head{target}a{aim:g}s{steady:g}{ramp}" if head_on else ""
    return f"{job_id}-{commit}{trackway}{gaze}{head}"


def use_gaze_settings_of(model_path):
    """Set the head-orientation environment variables a checkpoint was trained with, read from its
    '-face<steps>h<hold>b<bonus>' tag (or '-lock...' / '-look...' / '-aim...', earlier versions whose
    observations are the same), so videos and figures rebuild the same environment. Call this before
    any env is created. Checkpoints without the tag leave the environment as it is. Steady-head
    runs' '-head<ahead>a<aim>s<steady>' and '-headp<prints>a<aim>s<steady>' tags are read the same way."""
    m = re.search(r"-(?:face|lock|look|aim)(\d+)h(\d+)b([\d.]+)(?:-|$)", os.path.splitext(os.path.basename(model_path))[0])
    if m:
        os.environ.update(TREX_GAZE="1", TREX_GAZE_STEPS=m.group(1), TREX_GAZE_HOLD=m.group(2),
                          TREX_GAZE_BONUS=m.group(3))
    m = re.search(r"-head(p?)([\d.]+)a([\d.]+)s([\d.]+)(?:r[\d.]+-[\d.]+)?(?:-|$)", os.path.splitext(os.path.basename(model_path))[0])
    if m:
        os.environ.update(TREX_HEAD="1", TREX_HEAD_AIM=m.group(3), TREX_HEAD_STEADY=m.group(4))
        os.environ.update({"TREX_HEAD_PRINT": m.group(2)} if m.group(1) else
                          {"TREX_HEAD_AHEAD": m.group(2), "TREX_HEAD_PRINT": "0"})


def resolve_features(tokens):
    """Comma-string or list -> validated feature set.
    Special tokens: 'all' (everything except the opt-in minimap), 'none', 'gait' (= froude + chronogram)."""
    if isinstance(tokens, str):
        tokens = tokens.split(",")
    out = set()
    for t in tokens:
        t = t.strip().lower()
        if not t:
            continue
        if t == "all":
            out |= DEFAULT_FEATURES
        elif t == "none":
            out = set()
        elif t == "gait":
            out |= {"froude", "chronogram"}
        elif t in ALL_FEATURES:
            out.add(t)
        else:
            raise ValueError(
                f"unknown feature '{t}'; valid: {list(ALL_FEATURES)} + all/none/gait")
    return frozenset(out)


def render_frame(renderer, env, camera, viz):
    """Single render path shared by the wrapper and the multi-camera exporter.
    Every feature is gated by viz.features so the CLI can toggle each one."""
    feats = frozenset() if viz.clean else viz.features
    if viz.clean:
        clean_scene(renderer, env.model)
    else:
        set_vis_flags(renderer, grf=("grf" in feats))
    if "trackway" in feats:
        update_trackway_colors(env)            # sets geom_rgba -> before update_scene
    update_scene_for(renderer, env, camera)
    if viz.fleshed:
        flesh_out(renderer, env.model)
    if viz.ribs:
        add_ribs(renderer, env, blocky=(viz.ribs == "blocky"))   # adds capsules or boxes -> after update_scene
    if viz.spines:
        add_spines(renderer, env)              # adds blocks -> after update_scene
    if viz.gastralia:
        add_gastralia(renderer, env, blocky=(viz.ribs == "blocky"))   # adds capsules or boxes -> after update_scene
    if "trail" in feats:
        decorate_scene(renderer, env)          # adds ribbon/dot -> after update_scene
    frame = renderer.render()
    if "hud" in feats:
        frame = add_height_overlay(frame, env, camera=camera, playback_speed=compute_playback_speed(env, viz))
    if feats & {"froude", "chronogram", "minimap"}:
        frame = draw_readouts(frame, env,
                              show_froude=("froude" in feats),
                              show_chronogram=("chronogram" in feats),
                              show_minimap=("minimap" in feats))
        
    if "swingpath" in feats:
        from viz_extras import draw_swing_path_panel
        panel_w = int(0.22 * frame.shape[1])
        panel_h = 240
        panel_rect = (frame.shape[1] - panel_w - 20, frame.shape[0] - panel_h - 260, panel_w, panel_h)
        frame = draw_swing_path_panel(frame, env, rect=panel_rect)

    if "hipcompass" in feats:
        from viz_extras import draw_hip_compass
        frame = draw_hip_compass(frame, env)

    if "gaitstrobe" in feats:
        from viz_extras import draw_gait_stroboscope
        w = int(0.15 * frame.shape[1])
        h = 120
        strobe_rect = (frame.shape[1] - w - 20, 100, w, h)
        frame = draw_gait_stroboscope(frame, env, rect=strobe_rect, max_frames=4)

    return frame


DEFAULT_VIZ = RenderConfig()
TRAINING_VIDEO_VIZ = RenderConfig(fps=60, speed=1.0)  # auto training videos: 60 fps, true real time


# ──────────────────────────────────────────────────────────────────────────────
# Mirror augmentation (sagittal / left-right symmetry)
# ──────────────────────────────────────────────────────────────────────────────
# Explicit left/right leg joint partners; every other joint mirrors to itself.
LEG_PAIRS = [
    ("femurL_hip_joint1", "femurR_hip_joint1"),
    ("femurL_hip_joint2", "femurR_hip_joint2"),
    ("tibiaL_knee_joint", "tibiaR_knee_joint"),
    ("metatarsalL_joint", "metatarsalR_joint"),
    ("toe_3_1_L", "toe_3_1_R"),
    ("toe_2_1_L", "toe_2_1_R"),
    ("toe_4_1_L", "toe_4_1_R"),
]


def build_mirror_maps(model, gaze=False):
    """
    Returns (obs_perm, obs_sign, act_perm, act_sign) for sagittal mirroring.
    Sign-flip rule: a hinge flips iff its axis lies in the mirror (x-z) plane
    (axis x or z); y-axis hinges are preserved. Leg joints also swap L<->R.
    Must match TRexEnv._get_obs layout:
        [qpos[3:], qvel, foot_to_target(3), hip_to_next_target(3), phase, qpos[2]] (+ prev action, joint-angle models)
    """
    names, axes = [], []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j))
        axes.append(model.jnt_axis[j].copy())
    n = len(names)
    idx = {nm: i for i, nm in enumerate(names)}

    pair = {}
    for a, b in LEG_PAIRS:
        pair[a] = b
        pair[b] = a
    partner = [idx[pair.get(nm, nm)] for nm in names]
    sign = np.array([-1.0 if (abs(a[0]) > 0.5 or abs(a[2]) > 0.5) else 1.0 for a in axes])

    perm, sgn = [], []
    perm += [0, 1, 2, 3];            sgn += [1, -1, 1, -1]          # root quat (w,-x,y,-z)
    b = 4
    perm += [b + partner[i] for i in range(n)]; sgn += list(sign);  b += n   # hinge angles
    perm += [b, b + 1, b + 2];       sgn += [1, -1, 1];   b += 3    # root lin vel: -vy
    perm += [b, b + 1, b + 2];       sgn += [-1, 1, -1];  b += 3    # root ang vel: -wx,-wz
    perm += [b + partner[i] for i in range(n)]; sgn += list(sign);  b += n   # hinge vels
    perm += [b, b + 1, b + 2];       sgn += [1, -1, 1];   b += 3    # foot_to_target: -y
    perm += [b, b + 1, b + 2];       sgn += [1, -1, 1];   b += 3    # hip_to_next_target: -y
    perm += [b, b + 1];              sgn += [1, 1];       b += 2    # phase, height

    act_perm = np.array([0] + [1 + partner[i] for i in range(n)])  # actuator 0 = root
    act_sign = np.array([1.0] + list(sign), dtype=np.float32)
    if uses_position_control(model):                                # previous action
        perm += list(b + act_perm); sgn += list(act_sign);   b += len(act_perm)
    if gaze:                                                        # skull -> target print/point: -y
        perm += [b, b + 1];              sgn += [1, -1];      b += 2
    obs_perm = np.array(perm)
    obs_sign = np.array(sgn, dtype=np.float32)
    return obs_perm, obs_sign, act_perm, act_sign


class MirrorReplayBuffer(ReplayBuffer):
    """Stores each transition plus its sagittal mirror, enforcing L/R symmetry."""

    def __init__(self, *args, mirror_maps=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.op, self.os, self.ap, self.as_ = mirror_maps

    def add(self, obs, next_obs, action, reward, done, infos):
        super().add(obs, next_obs, action, reward, done, infos)
        super().add(
            obs[:, self.op] * self.os,
            next_obs[:, self.op] * self.os,
            action[:, self.ap] * self.as_,
            reward, done, infos,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Overlay helpers
# ──────────────────────────────────────────────────────────────────────────────
def deg_to_compass(deg):
    dirs = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    return dirs[int((deg + 22.5) // 45) % 8]


def compute_playback_speed(env, viz):
    """Video playback speed as a multiple of simulated real time."""
    if viz.speed:
        return viz.speed
    sim_seconds_per_step = SUBSTEPS_PER_STEP * env.dt
    frames_per_sim_second = viz.frames_per_step / sim_seconds_per_step
    return viz.fps / frames_per_sim_second


def add_height_overlay(frame, env, camera=None, playback_speed=None):

    hip_pos = env.data.geom_xpos[env.model.geom("HIPS").id]
    skull_pos = env.data.geom_xpos[env.model.geom("skull").id]
    foot_L = env.data.xpos[env.model.body("toe_3_1_L").id]
    foot_R = env.data.xpos[env.model.body("toe_3_1_R").id]


    hip_xmat = env.data.xmat[env.model.body("HIPS").id].reshape(3, 3)
    hip_forward = hip_xmat[:, 0]
    hip_yaw = np.arctan2(hip_forward[1], hip_forward[0])

    # head direction relative to the trackway's direction at the skull (+ = turned left)
    skull_forward = env.data.xmat[env.model.body("skull").id].reshape(3, 3)[:, 0]
    _, skull_path_heading, _ = env.track.project(skull_pos)
    yaw_rad = np.arctan2(skull_forward[1], skull_forward[0]) - skull_path_heading
    yaw_deg = np.degrees(np.arctan2(np.sin(yaw_rad), np.cos(yaw_rad)))

    com_pos = env.data.subtree_com[0]
    _, path_heading, hip_off = env.track.project(hip_pos)
    path_dir = np.array([np.cos(path_heading), np.sin(path_heading)])
    com_offset_x = (com_pos[:2] - ((foot_L + foot_R) / 2)[:2]) @ path_dir  # along the trackway

    font = cv2.FONT_HERSHEY_DUPLEX
    f_scale, f_thick, margin_x, line_h = 0.55, 1, 40, 24

    clock_rows = 2 if playback_speed is not None else 1

    def draw_row(label, value, row_idx, color=(255, 255, 255)):
        y = 50 + (row_idx + clock_rows) * line_h
        cv2.putText(frame, f"{label}: {value}", (margin_x, y), font, f_scale, color, f_thick)

    def draw_clock_row(label, value, row_idx):
        cv2.putText(frame, f"{label}: {value}", (margin_x, 50 + row_idx * line_h), font, f_scale, (255, 255, 255), f_thick)

    draw_clock_row("SIM TIME", f"{env.data.time:.2f} s", 0)
    if playback_speed is not None:
        draw_clock_row("PLAYBACK", f"{playback_speed:.2f}x real time", 1)

    draw_row("EPISODE STEP", env.current_step, 0)
    draw_row("CAMERA", camera or CAMERA, 1)
    head_dir = f"{yaw_deg:+.1f}deg"
    if getattr(env, "gaze", False) and env.gaze_point is not None:
        # where the target print is, on the same scale, how far down the nose should tip to it,
        # the nose's own pitch (negative = down), and whether the aim bonus is being paid
        gaze = env.gaze_point - skull_pos[:2]
        look_rad = np.arctan2(gaze[1], gaze[0]) - skull_path_heading
        look_deg = np.degrees(np.arctan2(np.sin(look_rad), np.cos(look_rad)))
        target = f"print {env.gaze_print + 1}" if env.gaze_print >= 0 else "path"
        nose_pitch = np.degrees(np.arcsin(np.clip(skull_forward[2], -1, 1)))
        head_dir += (f" (target {look_deg:+.1f}deg at {target})  PITCH {nose_pitch:+.0f}deg (target level)"
                     f"{'  ON TARGET' if env.gaze_on_target else ''}")
    if getattr(env, "head", False):
        # where the look-ahead point is, on the same scale, and how fast the head is turning
        look = env.head_look_point(skull_pos) - skull_pos[:2]
        look_rad = np.arctan2(look[1], look[0]) - skull_path_heading
        look_deg = np.degrees(np.arctan2(np.sin(look_rad), np.cos(look_rad)))
        where = (f"at print {env.gaze_print + 1}" if env.gaze_print >= 0 else "path") if env.head_prints \
            else f"{env.head_ahead:g} m ahead"
        head_dir += (f" (target {look_deg:+.1f}deg, {where})"
                     f"  WOBBLE {np.degrees(env.head_wobble):.0f}deg/s")
    draw_row("HEAD DIR", head_dir, 2)
    draw_row("TARGET", env.steppe, 3)
    draw_row("CURR FOOT", f"{env.foot} ({env.dist_to_footprint:.2f}m)", 4)
    draw_row("HIP Y-OFF", f"{-abs(hip_off):.2f}m", 5)
    draw_row("CoM HEIGHT", f"{com_pos[2]:.2f}m", 6)
    draw_row("HIP HEIGHT", f"{hip_pos[2]:.2f}m", 7)
    draw_row("LOW VEL TIMESTEPS", f"{env.low_velocity_steps:.2f}", 8)
    draw_row("HIP VEL", f"{env.path_speed():.2f}", 9)
    balance_color = (0, 255, 0) if com_offset_x > 0.3 else (0, 0, 255)
    draw_row("STABILITY", f"{com_offset_x:.2f}m ahead of feet", 10, balance_color)
    draw_row("FORWARD DELTA", f"{env.skull_score:.2f}", 11)
    draw_row("CHAIN SCORE (feet)", f"{env.chain_score:.2f}", 12)
    draw_row("TOTAL SCORE", f"{env.bonus:.2f}", 13)
    draw_row("SKULL XYZ", f"[{skull_pos[0]:.2f}, {skull_pos[1]:.2f}, {skull_pos[2]:.2f}]", 14, (200, 200, 200))
    draw_row("FOOT L/R X", f"L:{foot_L[0]:.2f} R:{foot_R[0]:.2f}", 15, (200, 200, 200))
    draw_row("HIP X", f"{hip_pos[0]:.2f}", 16, (200, 200, 200))

    if hasattr(env, "metatarsal_peak"):
        draw_row("METATARSAL PEAK L", f"{env.metatarsal_peak['Left']:.4f}", 17, (200, 200, 200))
        draw_row("METATARSAL PEAK R", f"{env.metatarsal_peak['Right']:.4f}", 18, (200, 200, 200))

    if hasattr(env, "last_fold_asym"):
        draw_row("METATARSAL ASYM/PENALTY", f"{env.last_fold_asym:.4f} / -{env.last_fold_penalty:.2f}", 19, (200, 200, 200))

    tick_scale, tick_h = 0.4, 18

    y_start = 50 + (20 + clock_rows) * line_h

    active = [(int(k.replace("footprint", "")), v)
              for k, v in env.footprint_dwell_history.items() if v > 0]

    if not active:
        cv2.putText(frame, "DWELL: -", (margin_x,     y_start),     font, tick_scale, (200, 200, 200), 1)

    for i, (n, secs) in enumerate(sorted(active)):
        y = y_start + i * tick_h
        txt = f"footprint{n}: {secs:.2f}s"
        cv2.putText(frame, txt, (margin_x,     y),     font, tick_scale, (200, 200, 200), 1) 

    return frame


# ──────────────────────────────────────────────────────────────────────────────
# Gym wrapper
# ──────────────────────────────────────────────────────────────────────────────
class TRexGymWrapper(gym.Env):
    def __init__(self, xml_path, render_mode=None, curriculum_level=1, viz=None):
        super().__init__()
        self.curriculum_level = curriculum_level
        self.viz = viz or DEFAULT_VIZ
        self.env = TRexEnv(xml_path, render_mode)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.env.action_size,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(self.env.observation_size,), dtype=np.float32)
        self.render_mode = render_mode
        if render_mode == "rgb_array":
            self.renderer = mujoco.Renderer(self.env.model, height=self.viz.height, width=self.viz.width)
            tune_force_scale(self.env.model)

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        clear_trails(self.env)
        return self.env.reset().astype(np.float32), {}

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        if self.env.gaze:  # for GazeLoggingCallback
            info = {**info, "gaze_on_target": bool(self.env.gaze_on_target), "gaze_miss_deg": float(np.degrees(self.env.gaze_miss)),
                    "nose_pitch_deg": float(np.degrees(self.env.gaze_pitch))}
        if self.env.head:  # for HeadLoggingCallback
            info = {**info, "head_miss_deg": float(np.degrees(self.env.head_miss)),
                    "head_wobble_dps": float(np.degrees(self.env.head_wobble)),
                    "nose_pitch_deg": float(np.degrees(self.env.head_pitch)), "head_ramp": self.env.head_ramp()}
        return obs.astype(np.float32), float(reward), bool(done), bool(done), info

    def set_training_step(self, n, n_envs=1):
        """Callable via VecEnv.env_method: the run's total step count, which phases in the
        TREX_HEAD terms (trex_env.HEAD_RAMP). Also brings this env's own step count up to its
        share of the run (n / n_envs): a resumed run's envs would otherwise restart it from 0 and
        switch the reward terms gated on it (early_training_cutoff) back off. A fresh run's count
        already equals that share, so nothing changes there."""
        self.env.training_step = n
        self.env.total_env_steps = max(self.env.total_env_steps, n // n_envs)

    def render(self):
        if self.render_mode == "rgb_array":
            return render_frame(self.renderer, self.env, CAMERA, self.viz)
        return self.env.render()

    def get_hip_yaw_deg(self):
        """Callable via VecEnv.env_method so it works under SubprocVecEnv,
        where the underlying TRexEnv lives in a worker process and can't be
        reached through `.envs[0]` (DummyVecEnv-only attribute).
        Measured from the trackway's direction at the hips (0 = facing along the path)."""
        hip_xmat = self.env.data.xmat[self.env.model.body("HIPS").id].reshape(3, 3)
        hip_forward = hip_xmat[:, 0]
        _, path_heading, _ = self.env.track.project(self.env.data.geom_xpos[self.env.model.geom("HIPS").id])
        rel = np.arctan2(hip_forward[1], hip_forward[0]) - path_heading
        return float(np.degrees(np.arctan2(np.sin(rel), np.cos(rel))))

    def close(self):
        self.env.close()
        if hasattr(self, "renderer"):
            self.renderer.close()


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint cleanup
# ──────────────────────────────────────────────────────────────────────────────
class CheckpointKeepN(CheckpointCallback):
    """CheckpointCallback that prunes old replay-buffer pkls, keeping the N newest."""
    def __init__(self, *args, keep_buffers=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.keep_buffers = keep_buffers

    def _on_step(self):
        result = super()._on_step()
        if self.n_calls % self.save_freq == 0:          # just saved -> prune
            pat = os.path.join(self.save_path, f"{self.name_prefix}_replay_buffer_*_steps.pkl")
            files = sorted(glob.glob(pat),
                           key=lambda p: int(re.search(r"_(\d+)_steps", p).group(1)))
            for old in files[:-self.keep_buffers]:      # all but the newest N
                try:
                    os.remove(old)
                    if self.verbose:
                        print(f"[prune] {os.path.basename(old)}", flush=True)
                except OSError as e:
                    print(f"[prune] failed {old}: {e}", flush=True)
        return result

class BestModelSaver(EvalCallback):
    """EvalCallback that saves a matched (.zip, _replay_buffer.pkl) pair into
    best_model_save_path whenever the policy lasts longer in evaluation: the
    mean episode length, i.e. policy steps before a fall, a stall or the step
    limit. Ties (e.g. several policies all reaching the step limit) go to the
    higher mean reward. select_by="reward" ranks by reward first instead (the
    old rule). SB3's own best_model.zip in the same folder still tracks the
    best reward. Files are named like:
        sac-<job_id>-<git_commit>-<step>M.zip
        sac-<job_id>-<git_commit>-<step>M_replay_buffer.pkl
    Prunes older best models, keeping the `keep_best` most recent, and keeps the
    replay buffer (5 GB each; ORCA allows 100 GB per user) only beside the newest
    `keep_best_buffers` of them, which are the ones a run would resume from.
    """
    def __init__(self, *args, run_tag=None, keep_best=3, keep_best_buffers=1, select_by="length", **kwargs):
        super().__init__(*args, **kwargs)
        assert select_by in ("length", "reward"), select_by
        assert self.log_path is not None, "BestModelSaver needs log_path (episode lengths come from the eval log)"
        self.run_tag = run_tag or get_run_tag()
        self.keep_best = keep_best
        self.keep_best_buffers = keep_best_buffers
        self.select_by = select_by
        self._best_score = (-np.inf, -np.inf)

    def _on_step(self) -> bool:
        evaluating = self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
        result = super()._on_step()  # runs the actual eval and logs its episode lengths
        if evaluating:
            length = float(np.mean(self.evaluations_length[-1]))
            reward = self.last_mean_reward
            score = (length, reward) if self.select_by == "length" else (reward, length)
            if score > self._best_score:
                self._best_score = score
                self._save_pair(length, reward)
        return result

    def _save_pair(self, length, reward):
        step_m = self.num_timesteps / 1_000_000
        tag = f"sac-{self.run_tag}-{step_m:.0f}M"
        zip_path = os.path.join(self.best_model_save_path, f"{tag}.zip")
        buf_path = os.path.join(self.best_model_save_path, f"{tag}_replay_buffer.pkl")

        self.model.save(zip_path)
        self.model.save_replay_buffer(buf_path)
        if self.verbose:
            print(f"[best] new best by {self.select_by}: {length:.0f} steps/episode, "
                  f"reward {reward:.2f} -> saved {tag}", flush=True)

        self._prune_old_best()

    def _prune_old_best(self):
        pat = os.path.join(self.best_model_save_path, f"sac-{self.run_tag}-*M.zip")
        files = sorted(
            glob.glob(pat),
            key=lambda p: int(re.search(r"-(\d+)M\.zip$", p).group(1)),
        )
        for i, old_zip in enumerate(files):
            old_buf = old_zip[:-4] + "_replay_buffer.pkl"  # strip ".zip"
            doomed = []
            if i < len(files) - self.keep_best_buffers:
                doomed.append(old_buf)
            if i < len(files) - self.keep_best:
                doomed.append(old_zip)
            for f in doomed:
                if os.path.exists(f):
                    try:
                        os.remove(f)
                        if self.verbose:
                            print(f"[prune-best] {os.path.basename(f)}", flush=True)
                    except OSError as e:
                        print(f"[prune-best] failed {f}: {e}", flush=True)

# ──────────────────────────────────────────────────────────────────────────────
# Periodic training-video recorder
# ──────────────────────────────────────────────────────────────────────────────
def record_policy_video(model, video_path, camera_name, viz, single_episode=False):
    """Roll `model` out deterministically from a fresh start and write one video.

    Shared by the CLI (make_videos.py) and the automatic training-time videos so
    both look identical. With viz.speed set, frames are scheduled by simulated
    time (e.g. fps=60, speed=1 -> smooth 60 fps at true real time); otherwise one
    frame per policy step (or viz.frames_per_step). single_episode=True stops at
    the first termination instead of resetting and continuing. Returns False if
    the video file could not be opened."""
    env = TRexGymWrapper(XML_PATH, render_mode="rgb_array", viz=viz)
    env.env.eval_mode = True  # fresh start, no RSI injection/capture during recording
    out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                          float(viz.fps), (viz.width, viz.height))
    if not out.isOpened():
        env.close()
        return False
    failed = []
    written = [0]

    def write_frame():
        try:
            frame = render_frame(env.renderer, env.env, camera_name, viz)
            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            written[0] += 1
        except Exception as e:
            print(f"Camera '{camera_name}' render failed: {e}", flush=True)
            failed.append(e)

    if viz.speed:
        # Time-scheduled frames: one frame per 1/sim_fps of *simulated* time,
        # snapped to the nearest 0.005 s physics substep (worst-case timing
        # error dt/2 = 2.5 ms). Independent of policy-step boundaries.
        sim_fps = viz.fps / viz.speed
        dt = env.env.dt
        period = 1.0 / sim_fps
        sched = {"next": period, "last_t": 0.0}

        def substep_hook(k):
            t = env.env.data.time
            if t < sched["last_t"]:            # env was reset
                sched["next"] = t + period
            sched["last_t"] = t
            if t >= sched["next"] - dt / 2 and not failed:
                write_frame()
                sched["next"] += period

        env.env.substep_hook = substep_hook
        write_after_step = False
    else:
        if SUBSTEPS_PER_STEP % viz.frames_per_step != 0:
            env.close(); out.release()
            raise ValueError(f"frames_per_step must divide {SUBSTEPS_PER_STEP}, got {viz.frames_per_step}")
        interval = SUBSTEPS_PER_STEP // viz.frames_per_step

        def substep_hook(k):
            # Intermediate frames only; the last substep is written after
            # env.step returns, exactly as with frames_per_step=1.
            if k < SUBSTEPS_PER_STEP and k % interval == 0 and not failed:
                write_frame()

        if viz.frames_per_step > 1:
            env.env.substep_hook = substep_hook
        write_after_step = True
    try:
        obs, _ = env.reset()
        for _ in range(viz.max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            if write_after_step and not failed:
                write_frame()
            if failed:
                break
            if terminated or truncated:
                if single_episode:
                    break
                obs, _ = env.reset()
        if written[0] == 0 and not failed:
            write_frame()  # episode ended before the first scheduled frame
    finally:
        out.release()
        env.close()
    return True


class VideoRecordingCallback(BaseCallback):
    """Every `record_freq` steps, records ONE episode (stopping at termination,
    capped at `max_steps` policy steps = 0.05 s each, so 300 = 15 s) at 60 fps
    real time, matching `make_videos.py --fps 60 --speed 1`."""

    def __init__(self, video_folder=None, record_freq=50000, verbose=0, max_steps=300):
        super().__init__(verbose)
        self.video_folder = video_folder or TRAINING_VIDEOS_DIR
        self.record_freq = record_freq
        self.viz = replace(TRAINING_VIDEO_VIZ, max_steps=max_steps)
        os.makedirs(self.video_folder, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.record_freq == 0:
            print(f"Recording video at step {self.num_timesteps}", flush=True)
            try:
                self.record_video(self.num_timesteps)
            except Exception as e:
                print(f"Video recording failed: {e}", flush=True)
        return True

    def record_video(self, step_tag):
        video_path = os.path.join(self.video_folder, f"trex_manual_step_{step_tag}.mp4")
        if not record_policy_video(self.model, video_path, CAMERA, self.viz, single_episode=True):
            raise RuntimeError(f"cv2.VideoWriter failed to open {video_path}")
        print(f"Manual video saved: {video_path}", flush=True)


class ClampSdeLogStd(BaseCallback):
    """Keeps gSDE's exploration log-std inside the bounds SAC uses for ordinary exploration
    ([-20, 2]). Stable-Baselines3 clamps log-std for ordinary SAC but not for gSDE, so an entry
    that drifts below about -104 rounds to a noise scale of exactly 0 and the next noise sample
    crashes with "Expected parameter scale ... GreaterThan(lower_bound=0.0)"."""
    LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0

    def _on_step(self) -> bool:
        log_std = getattr(self.model.actor, "log_std", None)
        if self.model.use_sde and log_std is not None:
            with th.no_grad():
                log_std.clamp_(self.LOG_STD_MIN, self.LOG_STD_MAX)
        return True


class GazeLoggingCallback(BaseCallback):
    """For head-aiming runs (TREX_GAZE=1): logs, over all training envs and every log_freq steps,
    the share of steps the nose was on target, i.e. aimed left-right at its print and level
    (custom/gaze_on_target), the mean left-right angle between the nose and the print
    (custom/gaze_miss_deg), and the mean nose pitch, + = up (custom/nose_pitch_deg). Logs nothing
    for other runs."""
    def __init__(self, log_freq=5000, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.hits, self.miss, self.pitch, self.n = 0, 0.0, 0.0, 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "gaze_on_target" in info:
                self.hits += info["gaze_on_target"]; self.miss += info["gaze_miss_deg"]
                self.pitch += info["nose_pitch_deg"]; self.n += 1
        if self.n and self.n_calls % self.log_freq == 0:
            self.logger.record("custom/gaze_on_target", self.hits / self.n)
            self.logger.record("custom/gaze_miss_deg", self.miss / self.n)
            self.logger.record("custom/nose_pitch_deg", self.pitch / self.n)
            self.hits, self.miss, self.pitch, self.n = 0, 0.0, 0.0, 0
        return True


class HeadLoggingCallback(BaseCallback):
    """Tells every training env the run's step count, which phases the TREX_HEAD terms in
    (trex_env.HEAD_RAMP) and keeps step-gated reward terms right after a resume (see
    TRexGymWrapper.set_training_step). For steady-head runs (TREX_HEAD=1) it also logs, over all
    training envs and every log_freq steps, the mean left-right angle between the nose and the
    look-ahead point (custom/head_miss_deg), the RMS head turning rate (custom/head_wobble_dps),
    the mean nose pitch, + = up (custom/nose_pitch_deg), and the phase-in weight (custom/head_ramp).
    Logs nothing for other runs."""
    def __init__(self, log_freq=5000, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.miss, self.wobble2, self.pitch, self.ramp, self.n = 0.0, 0.0, 0.0, 0.0, 0

    def _on_training_start(self) -> None:
        self.training_env.env_method("set_training_step", self.num_timesteps, self.training_env.num_envs)

    def _on_step(self) -> bool:
        if self.n_calls % 250 == 0:
            self.training_env.env_method("set_training_step", self.num_timesteps, self.training_env.num_envs)
        for info in self.locals.get("infos", []):
            if "head_miss_deg" in info:
                self.miss += info["head_miss_deg"]; self.wobble2 += info["head_wobble_dps"] ** 2
                self.pitch += info["nose_pitch_deg"]; self.ramp += info["head_ramp"]; self.n += 1
        if self.n and self.n_calls % self.log_freq == 0:
            self.logger.record("custom/head_miss_deg", self.miss / self.n)
            self.logger.record("custom/head_wobble_dps", (self.wobble2 / self.n) ** 0.5)
            self.logger.record("custom/nose_pitch_deg", self.pitch / self.n)
            self.logger.record("custom/head_ramp", self.ramp / self.n)
            self.miss, self.wobble2, self.pitch, self.ramp, self.n = 0.0, 0.0, 0.0, 0.0, 0
        return True


class HipYawLoggingCallback(BaseCallback):
    """Logs hip yaw (degrees, relative to the trackway direction) to TensorBoard every log_freq
    steps, so pelvic rotation drift shows up as an ordinary scalar trend
    over the whole run."""
    def __init__(self, log_freq=5000, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.num_timesteps % self.log_freq == 0:
            hip_yaw_deg = self.training_env.env_method("get_hip_yaw_deg", indices=0)[0]
            self.logger.record("custom/hip_yaw_deg", float(hip_yaw_deg))
        return True


# ──────────────────────────────────────────────────────────────────────────────
# Multi-angle video generation from a saved .zip (for final results)
# ──────────────────────────────────────────────────────────────────────────────
def generate_multi_camera_videos(model_path, viz=None, output_dir=None):
    """Render one video per camera for a saved .zip, honoring viz.features.
    Output files are tagged with the model name so runs don't overwrite.
    Returns the paths of the videos written."""
    viz = viz or RenderConfig()
    output_dir = output_dir or TEST_VIDEOS_DIR
    os.makedirs(output_dir, exist_ok=True)
    if viz.speed:
        physics_hz = 1.0 / mujoco.MjModel.from_xml_path(XML_PATH).opt.timestep
        if viz.fps / viz.speed > physics_hz + 1e-9:
            raise ValueError(f"fps/speed = {viz.fps / viz.speed:.0f} frames per sim-second exceeds the "
                             f"physics rate {physics_hz:.0f}/s; use a lower --fps or a higher --speed "
                             f"(slowest allowed at --fps {viz.fps} is {viz.fps / physics_hz:.2f}x)")
    model = SAC.load(model_path)
    tag = os.path.splitext(os.path.basename(model_path))[0]
    look = "clean (no overlays or markers)" if viz.clean else f"features={sorted(viz.features)}"
    print(f"[{tag}] {look} cameras={list(viz.cameras)}", flush=True)

    saved = []
    for camera_name in viz.cameras:
        ribs = {"smooth": "_ribs", "blocky": "_blockyribs"}.get(viz.ribs, "")
        video_path = os.path.join(output_dir, f"{tag}_{camera_name}{ribs}{'_spines' if viz.spines else ''}{'_gastralia' if viz.gastralia else ''}{'_fleshed' if viz.fleshed else ''}"
                                              f"{'_clean' if viz.clean else ''}.mp4")
        if record_policy_video(model, video_path, camera_name, viz):
            print(f"Saved {video_path}", flush=True)
            saved.append(video_path)
        else:
            print(f"VideoWriter failed for {camera_name}, skipping.", flush=True)
    return saved


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────
def lr_schedule(progress_remaining):
    return 3e-4 + (1e-3 - 3e-4) * progress_remaining


def warm_start(model, path):
    """Copy a trained policy (actor, both critics and their targets, entropy coefficient) into
    `model`, whose observation may have extra inputs at the end (e.g. the gaze target). Weights
    from the new inputs start at zero, so the copied policy acts exactly as before until training
    teaches it to use them. The critics take [observation, action], so their zero columns go
    between the old observation and the action. The replay buffer is not copied: its
    observations are the old size."""
    src = SAC.load(path, device=model.device)
    n_old, n_new = src.observation_space.shape[0], model.observation_space.shape[0]
    old, new = src.policy.state_dict(), model.policy.state_dict()
    for k, w in new.items():
        v = old[k]
        if v.shape != w.shape:
            assert v.dim() == 2 and v.shape[0] == w.shape[0] and w.shape[1] - v.shape[1] == n_new - n_old > 0, \
                f"warm start: can't map {k} {tuple(v.shape)} -> {tuple(w.shape)}"
            v = th.cat([v[:, :n_old], v.new_zeros(v.shape[0], n_new - n_old), v[:, n_old:]], dim=1)
        new[k] = v.clone()
    model.policy.load_state_dict(new)
    with th.no_grad():
        model.log_ent_coef.copy_(src.log_ent_coef)
    print(f"Warm start from {path}: {n_old} -> {n_new} observations; new inputs start at zero weight", flush=True)


def train_trex(resume_path=None):
    # One tag per job/resume, used as TensorBoard's log name. Previously
    # tb_log_name was a static "seed_0" for every run, so SB3 piled up
    # seed_0_1, seed_0_2, ... subfolders per resume; if a resume ever
    # pointed at an older checkpoint than the furthest one already trained,
    # or old scratch-dir event files got copied alongside newer ones,
    # TensorBoard would concatenate files with non-monotonic steps and the
    # graph would appear to rewind. A unique tag per job keeps each run's
    # series unambiguous.
    run_tag = get_run_tag()

    # TREX_WARMSTART: a new run that starts from a trained policy's weights, e.g. to add the gaze
    # inputs to a policy that already walks (see warm_start). TREX_RESUME continues a run exactly.
    warm_path = os.environ.get("TREX_WARMSTART") or None
    assert not (warm_path and resume_path), "set TREX_RESUME or TREX_WARMSTART, not both"

    def make_env():
        return TRexGymWrapper(XML_PATH, curriculum_level=1)

    # SubprocVecEnv steps envs in separate OS processes (true parallelism
    # across cores) instead of DummyVecEnv's one-process-serial loop.
    env = make_vec_env(make_env, n_envs=8, vec_env_cls=SubprocVecEnv)

    # Separate env for evaluation: always starts from the real start pose (no RSI
    # restarts), so episode lengths are comparable between checkpoints, and
    # evaluating doesn't reset the training envs mid-episode.
    def make_eval_env():
        w = TRexGymWrapper(XML_PATH, curriculum_level=1)
        w.env.eval_mode = True
        return w

    eval_env = make_vec_env(make_eval_env, n_envs=1)

    if resume_path:
        # print(SAVED_MODELS_DIR)
        # print(BEST_MODEL_DIR)
        print(f"Resuming from checkpoint: {resume_path}", flush=True)
        model = SAC.load(resume_path, env=env, learning_rate=lr_schedule, tensorboard_log=TENSORBOARD_LOG_DIR, print_system_info=True)




        buf = find_matching_buffer(resume_path)
        if buf:
            model.load_replay_buffer(buf)
            print(f"Loaded matching replay buffer: {buf} ({model.replay_buffer.size()} transitions)", flush=True)
        else:
            print(f"No matching replay buffer found for {resume_path} -- starting with empty buffer.", flush=True)
    else:
        # ---- build & verify the mirror maps from the raw model ----
        raw_env = TRexEnv(XML_PATH)
        maps = build_mirror_maps(raw_env.model, gaze=raw_env.gaze or raw_env.head)
        obs_perm, obs_sign, _, _ = maps
        sample = raw_env.reset()
        assert np.allclose(sample[obs_perm][obs_perm] * obs_sign * obs_sign, sample), \
            "Mirror map is not involutive -- check LEG_PAIRS / obs layout before training!"
        print("Mirror maps verified (double-mirror == identity).", flush=True)

        print("Starting " + ("warm-started" if warm_path else "fresh") + " SAC model", flush=True)
        model = SAC(
            "MlpPolicy",
            env,
            # a warm start carries on at the rate its source run ended on, and fills the empty
            # buffer with the copied policy's own (gSDE) actions before updating, not random ones
            learning_rate=3e-4 if warm_path else lr_schedule,
            learning_starts=20_000 if warm_path else 2000,
            use_sde_at_warmup=bool(warm_path),
            buffer_size=4_000_000,
            batch_size=256,
            tau=0.005,
            train_freq=(4, "step"),
            gradient_steps=5,
            verbose=1,
            tensorboard_log=TENSORBOARD_LOG_DIR,
            ent_coef="auto",
            target_entropy=-float(env.action_space.shape[0]) * 0.5,
            use_sde=uses_position_control(raw_env.model),   # smooth exploration (gSDE) for joint-angle models
            seed=int(os.environ.get("SEED", 0))
            # replay_buffer_class=MirrorReplayBuffer,
            # replay_buffer_kwargs=dict(mirror_maps=maps),
        )
        if warm_path:
            warm_start(model, warm_path)

    callbacks = [
        VideoRecordingCallback(video_folder=TRAINING_VIDEOS_DIR, record_freq=50000, verbose=1),

        HipYawLoggingCallback(log_freq=5000, verbose=1),

        GazeLoggingCallback(log_freq=5000),

        HeadLoggingCallback(log_freq=5000),

        ClampSdeLogStd(),
        
        BestModelSaver(eval_env, best_model_save_path=BEST_MODEL_DIR, log_path=LOG_DIR, eval_freq=25000, deterministic=True, render=False, verbose=1),

        # policy only every 2M steps: replay buffers are 5 GB each and ORCA allows 100 GB per user
        # (run 203303 crashed writing one); CheckpointKeepN below still saves a resumable
        # policy + buffer pair every 10M, keeping the newest buffer
        CheckpointCallback(save_freq=max(1_000_000 // 4, 1), save_path="./saved_models/", name_prefix=f"trex_sac_{run_tag}", save_replay_buffer=False),

        
        CheckpointKeepN(save_freq=max(5_000_000 // 4, 1), save_path="./saved_models/",
                name_prefix=f"trex_sac_{run_tag}", save_replay_buffer=True,
                keep_buffers=1, verbose=1)
    ]

    # periodic and final checkpoints carry the run tag too, so runs training at the same time
    # (both counting from step 0) don't overwrite each other's files or prune each other's buffers
    final_model_path = os.path.join(SAVED_MODELS_DIR, f"trex_sac_{run_tag}_final")
    interrupted_model_path = os.path.join(SAVED_MODELS_DIR, f"trex_sac_{run_tag}_interrupted")
    try:
        model.learn(
            total_timesteps=55_000_000,
            callback=callbacks,
            reset_num_timesteps=not bool(resume_path),
            progress_bar=True,
            tb_log_name=run_tag,
        )
        model.save(final_model_path)
        print(f"Training completed! Model saved to {final_model_path}", flush=True)
    except KeyboardInterrupt:
        model.save(interrupted_model_path)
        print(f"Interrupted; model saved to {interrupted_model_path}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    # FRESH run from step 0 with mirror augmentation (symmetry) + RSI (depth, in trex_env.py),
    # unless TREX_RESUME names a checkpoint to continue from (its replay buffer is loaded too):
    #   sbatch --export=ALL,TREX_RESUME=best_models/sac-192811-cb1f7b6-51M train.sh
    # Head orientation on a policy that already walks: a new run warm-started from its weights,
    #   sbatch --export=ALL,TREX_GAZE=1,TREX_WARMSTART=best_models/sac-193040-c15dd99-57M train.sh
    # (TREX_GAZE_STEPS / TREX_GAZE_HOLD change which print it aims at and for how long; see trex_env.py)
    # Steady head pointed at the trackway ahead, phased in once it walks (see head_settings in trex_env.py):
    #   sbatch --job-name=head-scratch --export=ALL,TREX_HEAD=1 train.sh
    train_trex(resume_path=os.environ.get("TREX_RESUME") or None)

    # After training, generate result videos with the CLI (feature toggles + zip selection):
    #   python make_videos.py --model saved_models/trex_sac_final.zip \
    #       --cameras side,front,fixed_track --features hud,grf,trail,gait
