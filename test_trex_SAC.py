import os
import numpy as np
import gymnasium as gym
import cv2
import mujoco
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, CheckpointCallback

from trex_env import TRexEnv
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


def build_mirror_maps(model):
    """
    Returns (obs_perm, obs_sign, act_perm, act_sign) for sagittal mirroring.
    Sign-flip rule: a hinge flips iff its axis lies in the mirror (x-z) plane
    (axis x or z); y-axis hinges are preserved. Leg joints also swap L<->R.
    Must match TRexEnv._get_obs layout:
        [qpos[3:], qvel, foot_to_target(3), hip_to_next_target(3), phase, qpos[2]]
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
    perm += [b, b + 1];              sgn += [1, 1]                  # phase, height
    obs_perm = np.array(perm)
    obs_sign = np.array(sgn, dtype=np.float32)

    act_perm = np.array([0] + [1 + partner[i] for i in range(n)])  # actuator 0 = root
    act_sign = np.array([1.0] + list(sign), dtype=np.float32)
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


def add_height_overlay(frame, env):
    hip_pos = env.data.geom_xpos[env.model.geom("HIPS").id]
    skull_pos = env.data.geom_xpos[env.model.geom("skull").id]
    foot_L = env.data.xpos[env.model.body("toe_3_1_L").id]
    foot_R = env.data.xpos[env.model.body("toe_3_1_R").id]

    yaw_rad = np.arctan2(env.head_forward_vector[1], env.head_forward_vector[0])
    yaw_deg = np.degrees(yaw_rad) % 360

    com_pos = env.data.subtree_com[0]
    com_offset_x = com_pos[0] - ((foot_L + foot_R) / 2)[0]

    font = cv2.FONT_HERSHEY_DUPLEX
    f_scale, f_thick, margin_x, line_h = 0.55, 1, 40, 24

    def draw_row(label, value, row_idx, color=(255, 255, 255)):
        y = 50 + row_idx * line_h
        cv2.putText(frame, f"{label}: {value}", (margin_x + 1, y + 1), font, f_scale, (0, 0, 0), f_thick + 1)
        cv2.putText(frame, f"{label}: {value}", (margin_x, y), font, f_scale, color, f_thick)

    draw_row("EPISODE STEP", env.current_step, 0)
    draw_row("CAMERA", CAMERA, 1)
    draw_row("HEAD DIR", f"{yaw_deg:.1f} ({deg_to_compass(yaw_deg)})deg", 2)
    draw_row("TARGET", env.steppe, 3)
    draw_row("CURR FOOT", f"{env.foot} ({env.dist_to_footprint:.2f}m)", 4)
    draw_row("HIP Y-OFF", f"{-abs(hip_pos[1]):.2f}m", 5)
    draw_row("CoM HEIGHT", f"{com_pos[2]:.2f}m", 6)
    draw_row("HIP HEIGHT", f"{hip_pos[2]:.2f}m", 7)
    draw_row("LOW VEL TIMESTEPS", f"{env.low_velocity_steps:.2f}", 8)
    draw_row("HIP VEL", f"{env.data.qvel[0]:.2f}", 9)
    balance_color = (0, 255, 0) if com_offset_x > 0.3 else (0, 0, 255)
    draw_row("STABILITY", f"{com_offset_x:.2f}m ahead of feet", 10, balance_color)
    draw_row("FORWARD DELTA", f"{env.skull_score:.2f}", 11)
    draw_row("CHAIN SCORE (feet)", f"{env.chain_score:.2f}", 12)
    draw_row("TOTAL SCORE", f"{env.bonus:.2f}", 13)
    draw_row("SKULL XYZ", f"[{skull_pos[0]:.2f}, {skull_pos[1]:.2f}, {skull_pos[2]:.2f}]", 14, (200, 200, 200))
    draw_row("FOOT L/R X", f"L:{foot_L[0]:.2f} R:{foot_R[0]:.2f}", 15, (200, 200, 200))
    draw_row("HIP X", f"{hip_pos[0]:.2f}", 16, (200, 200, 200))
    draw_row("FOOTSTEP TICKER", f"{env.foot_contact_ticker:.2f}", 17, (200, 200, 200))

    tick_scale, tick_h = 0.4, 18

    y_start = 50 + 17 * line_h              

    active = [(int(k.replace("footprint", "")), v)
              for k, v in env.foot_contact_ticker.items() if v > 0]

    if not active:
        cv2.putText(frame, "DWELL: -", (margin_x + 1, y_start + 1), font, tick_scale, (0, 0, 0), 2)
        cv2.putText(frame, "DWELL: -", (margin_x,     y_start),     font, tick_scale, (200, 200, 200), 1)

    for i, (n, secs) in enumerate(sorted(active)):
        y = y_start + i * tick_h
        txt = f"footprint{n}: {secs:.2f}s"
        cv2.putText(frame, txt, (margin_x + 1, y + 1), font, tick_scale, (0, 0, 0), 2)       
        cv2.putText(frame, txt, (margin_x,     y),     font, tick_scale, (200, 200, 200), 1) 

    return frame


# ──────────────────────────────────────────────────────────────────────────────
# Gym wrapper
# ──────────────────────────────────────────────────────────────────────────────
class TRexGymWrapper(gym.Env):
    def __init__(self, xml_path, render_mode=None, curriculum_level=1):
        super().__init__()
        self.curriculum_level = curriculum_level
        self.env = TRexEnv(xml_path, render_mode)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.env.action_size,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(self.env.observation_size,), dtype=np.float32)
        self.render_mode = render_mode
        if render_mode == "rgb_array":
            self.renderer = mujoco.Renderer(self.env.model, height=1080, width=1920)

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        return self.env.reset().astype(np.float32), {}

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return obs.astype(np.float32), float(reward), bool(done), bool(done), info

    def render(self):
        if self.render_mode == "rgb_array":
            self.renderer._scene_option.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
            self.renderer._scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            self.renderer._scene_option.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = True
            self.renderer.update_scene(self.env.data, camera=CAMERA)
            return add_height_overlay(self.renderer.render(), self.env)
        return self.env.render()

    def close(self):
        self.env.close()
        if hasattr(self, "renderer"):
            self.renderer.close()


# ──────────────────────────────────────────────────────────────────────────────
# Periodic training-video recorder
# ──────────────────────────────────────────────────────────────────────────────
class VideoRecordingCallback(BaseCallback):
    def __init__(self, video_folder=None, record_freq=50000, verbose=0):
        super().__init__(verbose)
        self.video_folder = video_folder or TRAINING_VIDEOS_DIR
        self.record_freq = record_freq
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
        env = TRexGymWrapper(XML_PATH, render_mode="rgb_array")
        env.env.eval_mode = True  # fresh start, no RSI injection/capture during recording
        video_path = os.path.join(self.video_folder, f"trex_manual_step_{step_tag}.mp4")
        out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1920, 1080))
        if not out.isOpened():
            env.close()
            raise RuntimeError(f"cv2.VideoWriter failed to open {video_path}")
        try:
            obs, _ = env.reset()
            for _ in range(500):
                frame = env.render()
                if frame is not None:
                    out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    obs, _ = env.reset()
            print(f"Manual video saved: {video_path}", flush=True)
        finally:
            out.release()
            env.close()


# ──────────────────────────────────────────────────────────────────────────────
# Multi-angle video generation from a saved .zip (for final results)
# ──────────────────────────────────────────────────────────────────────────────
def generate_multi_camera_videos(model_path, cameras=None, max_steps=500, output_dir=None):
    if cameras is None:
        cameras = ["diagonal", "target", "side", "front", "top", "fixed_track"]
    output_dir = output_dir or TEST_VIDEOS_DIR
    os.makedirs(output_dir, exist_ok=True)
    model = SAC.load(model_path)
    for camera_name in cameras:
        env = TRexGymWrapper(XML_PATH, render_mode="rgb_array")
        env.env.eval_mode = True
        video_path = os.path.join(output_dir, f"trex_{camera_name}_view.mp4")
        out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1920, 1080))
        if not out.isOpened():
            print(f"VideoWriter failed for {camera_name}, skipping.", flush=True)
            env.close()
            continue
        try:
            obs, _ = env.reset()
            for _ in range(max_steps):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                try:
                    env.renderer.update_scene(env.env.data, camera=camera_name)
                    frame = add_height_overlay(env.renderer.render(), env.env)
                    out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                except Exception as e:
                    print(f"Camera '{camera_name}' render failed: {e}", flush=True)
                    break
                if terminated or truncated:
                    obs, _ = env.reset()
            print(f"Saved {video_path}", flush=True)
        finally:
            out.release()
            env.close()


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────
def lr_schedule(progress_remaining):
    return 3e-4 + (1e-3 - 3e-4) * progress_remaining


def train_trex(resume_path=None):
    def make_env():
        return TRexGymWrapper(XML_PATH, curriculum_level=1)

    env = make_vec_env(make_env, n_envs=4)

    if resume_path:
        print(f"Resuming from checkpoint: {resume_path}", flush=True)
        model = SAC.load(resume_path, env=env, tensorboard_log=TENSORBOARD_LOG_DIR, print_system_info=True)
    else:
        # ---- build & verify the mirror maps from the raw model ----
        raw_env = TRexEnv(XML_PATH)
        maps = build_mirror_maps(raw_env.model)
        obs_perm, obs_sign, _, _ = maps
        sample = raw_env.reset()
        assert np.allclose(sample[obs_perm][obs_perm] * obs_sign * obs_sign, sample), \
            "Mirror map is not involutive -- check LEG_PAIRS / obs layout before training!"
        print("Mirror maps verified (double-mirror == identity).", flush=True)

        print("Starting fresh SAC model with mirror augmentation", flush=True)
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=1e-3,
            learning_starts=25000,
            buffer_size=3_000_000,
            batch_size=256,
            tau=0.005,
            train_freq=(4, "step"),
            gradient_steps=5,
            verbose=1,
            tensorboard_log=TENSORBOARD_LOG_DIR,
            ent_coef="auto",
            seed=int(os.environ.get("SEED", 0))
            # replay_buffer_class=MirrorReplayBuffer,
            # replay_buffer_kwargs=dict(mirror_maps=maps),
        )

    callbacks = [
        VideoRecordingCallback(video_folder=TRAINING_VIDEOS_DIR, record_freq=50000, verbose=1),
        EvalCallback(env, best_model_save_path=BEST_MODEL_DIR, log_path=LOG_DIR,
                     eval_freq=25000, deterministic=True, render=False),
        CheckpointCallback(save_freq=max(1_000_000 // 4, 1), save_path="./saved_models/",
                           name_prefix="trex_sac", save_replay_buffer=True),
    ]

    final_model_path = os.path.join(SAVED_MODELS_DIR, "trex_sac_final")
    interrupted_model_path = os.path.join(SAVED_MODELS_DIR, "trex_sac_interrupted")
    try:
        model.learn(
            total_timesteps=35_000_000,
            callback=callbacks,
            reset_num_timesteps=not bool(resume_path),
            progress_bar=True,
            tb_log_name=f"seed_{os.environ.get('SEED', 0)}",
        )
        model.save(final_model_path)
        print(f"Training completed! Model saved to {final_model_path}", flush=True)
    except KeyboardInterrupt:
        model.save(interrupted_model_path)
        print(f"Interrupted; model saved to {interrupted_model_path}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    # FRESH run from step 0 with mirror augmentation (symmetry) + RSI (depth, in trex_env.py).
    # train_trex(resume_path=None)
    train_trex(resume_path=None)

    # After training, multi-angle result videos from a saved .zip:
    # generate_multi_camera_videos(model_path=os.path.join(SAVED_MODELS_DIR, "trex_sac_final"))
