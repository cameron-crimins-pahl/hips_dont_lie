import os
import numpy as np
import gymnasium as gym
import cv2
import mujoco
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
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
# Overlay helpers
# ──────────────────────────────────────────────────────────────────────────────
def deg_to_compass(deg):
    dirs = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    idx = int((deg + 22.5) // 45) % 8
    return dirs[idx]


def add_height_overlay(frame, env):
    hip_pos = env.data.geom_xpos[env.model.geom("HIPS").id]
    skull_pos = env.data.geom_xpos[env.model.geom("skull").id]
    hip_height = hip_pos[2]
    hip_y_pos = -abs(hip_pos[1])

    foot_L = env.data.xpos[env.model.body("toe_3_1_L").id]
    foot_R = env.data.xpos[env.model.body("toe_3_1_R").id]

    yaw_rad = np.arctan2(env.head_forward_vector[1], env.head_forward_vector[0])
    yaw_deg = np.degrees(yaw_rad) % 360
    compass_heading = str(deg_to_compass(yaw_deg))

    com_pos = env.data.subtree_com[0]
    feet_midpoint = (foot_L + foot_R) / 2
    com_offset_x = com_pos[0] - feet_midpoint[0]

    font = cv2.FONT_HERSHEY_DUPLEX
    f_scale = 0.55
    f_thick = 1
    margin_x = 40
    line_h = 24

    def draw_row(label, value, row_idx, color=(255, 255, 255)):
        y = 50 + (row_idx * line_h)
        cv2.putText(frame, f"{label}: {value}", (margin_x + 1, y + 1), font, f_scale, (0, 0, 0), f_thick + 1)
        cv2.putText(frame, f"{label}: {value}", (margin_x, y), font, f_scale, color, f_thick)

    draw_row("EPISODE STEP", env.current_step, 0)
    draw_row("TOTAL STEPS", env.get_latest_timestep(), 1)
    draw_row("CAMERA", CAMERA, 2)
    draw_row("HEAD DIR", f"{yaw_deg:.1f} ({compass_heading})", 3)
    draw_row("TARGET", env.steppe, 4)
    draw_row("CURR FOOT", f"{env.foot} ({env.dist_to_footprint:.2f}m)", 5)
    draw_row("CoM HEIGHT", f"{com_pos[2]:.2f}m", 7)
    draw_row("HIP HEIGHT", f"{hip_height:.2f}m", 8)
    draw_row("HIP Y-OFF", f"{hip_y_pos:.2f}m", 9)
    draw_row("HIP VEL", f"{env.data.qvel[0]:.2f}", 10)
    draw_row("LOW VEL TIMESTEPS", f"{env.low_velocity_steps:.2f}", 11)
    balance_color = (0, 255, 0) if com_offset_x > 0.3 else (0, 0, 255)
    draw_row("STABILITY", f"{com_offset_x:.2f}m ahead of feet", 12, balance_color)
    draw_row("FORWARD DELTA", f"{env.skull_score:.2f}", 14)
    draw_row("CHAIN SCORE (feet)", f"{env.chain_score:.2f}", 15)
    draw_row("TOTAL SCORE", f"{env.bonus:.2f}", 16)
    draw_row("SKULL XYZ", f"[{skull_pos[0]:.2f}, {skull_pos[1]:.2f}, {skull_pos[2]:.2f}]", 18, (200, 200, 200))
    draw_row("FOOT L/R X", f"L:{foot_L[0]:.2f} R:{foot_R[0]:.2f}", 19, (200, 200, 200))
    draw_row("HIP X", f"{hip_pos[0]:.2f}", 20, (200, 200, 200))
    return frame


# ──────────────────────────────────────────────────────────────────────────────
# Gym wrapper
# ──────────────────────────────────────────────────────────────────────────────
class TRexGymWrapper(gym.Env):
    """Minimal wrapper to make TRexEnv compatible with gymnasium / stable-baselines3."""

    def __init__(self, xml_path, render_mode=None, curriculum_level=1):
        super().__init__()
        self.curriculum_level = curriculum_level
        self.env = TRexEnv(xml_path, render_mode)

        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.env.action_size,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.env.observation_size,), dtype=np.float32
        )
        self.render_mode = render_mode

        if render_mode == "rgb_array":
            self.renderer = mujoco.Renderer(self.env.model, height=1080, width=1920)

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        obs = self.env.reset()
        return obs.astype(np.float32), {}

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return obs.astype(np.float32), float(reward), bool(done), bool(done), info

    def render(self):
        if self.render_mode == "rgb_array":
            self.renderer._scene_option.flags[mujoco.mjtVisFlag.mjVIS_COM] = True
            self.renderer._scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            self.renderer._scene_option.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = True
            self.renderer.update_scene(self.env.data, camera=CAMERA)
            frame = self.renderer.render()
            return add_height_overlay(frame, self.env)
        return self.env.render()

    def close(self):
        self.env.close()
        if hasattr(self, "renderer"):
            self.renderer.close()


# ──────────────────────────────────────────────────────────────────────────────
# Periodic training-video recorder (headless / opencv)
# ──────────────────────────────────────────────────────────────────────────────
class VideoRecordingCallback(BaseCallback):
    """Records a progress video every `record_freq` steps during training."""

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
            raise RuntimeError(f"cv2.VideoWriter failed to open {video_path} (codec/backend issue)")

        print(f"Recording manual video to: {video_path}", flush=True)
        try:
            obs, _ = env.reset()
            total_reward = 0.0
            for _ in range(500):
                frame = env.render()
                if frame is not None:
                    out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if terminated or truncated:
                    obs, _ = env.reset()
            print(f"Manual video saved: {video_path} (reward {total_reward:.1f})", flush=True)
        finally:
            out.release()   # ALWAYS finalize the mp4, even if the loop above throws
            env.close()


# ──────────────────────────────────────────────────────────────────────────────
# Multi-angle video generation from a saved .zip (for final results)
# ──────────────────────────────────────────────────────────────────────────────
def generate_multi_camera_videos(model_path, cameras=None, max_steps=500, output_dir=None):
    """Render a trained policy from several camera angles into separate mp4s."""
    if cameras is None:
        cameras = ["diagonal", "target", "side", "front", "top", "fixed_track"]
    output_dir = output_dir or TEST_VIDEOS_DIR
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading model from: {model_path}", flush=True)
    model = SAC.load(model_path)

    for camera_name in cameras:
        print(f"Recording from camera: {camera_name}", flush=True)
        env = TRexGymWrapper(XML_PATH, render_mode="rgb_array")
        env.env.eval_mode = True  # fresh start, no RSI injection/capture

        video_path = os.path.join(output_dir, f"trex_{camera_name}_view.mp4")
        out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1920, 1080))
        if not out.isOpened():
            print(f"  VideoWriter failed to open for {camera_name}, skipping.", flush=True)
            env.close()
            continue

        try:
            obs, _ = env.reset()
            total_reward = 0.0
            for step_count in range(max_steps):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                try:
                    env.renderer.update_scene(env.env.data, camera=camera_name)
                    frame = env.renderer.render()
                    frame = add_height_overlay(frame, env.env)
                    out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                except Exception as e:
                    print(f"  Camera '{camera_name}' render failed: {e}", flush=True)
                    break
                if terminated or truncated:
                    obs, _ = env.reset()
            print(f"  Saved {video_path} (reward {total_reward:.1f})", flush=True)
        finally:
            out.release()
            env.close()

    print(f"All videos saved to: {output_dir}/", flush=True)


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────
def lr_schedule(progress_remaining):
    # progress_remaining: 1.0 at start -> 0.0 at end of training
    return 3e-4 + (1e-3 - 3e-4) * progress_remaining


def train_trex(resume_path=None):
    def make_env():
        return TRexGymWrapper(XML_PATH, curriculum_level=1)

    env = make_vec_env(make_env, n_envs=4)

    if resume_path:
        print(f"Resuming from checkpoint: {resume_path}", flush=True)
        model = SAC.load(
            resume_path,
            env=env,
            tensorboard_log=TENSORBOARD_LOG_DIR,
            print_system_info=True,
        )
    else:
        print("Starting fresh SAC model", flush=True)
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=lr_schedule,
            learning_starts=5000,
            buffer_size=8_000_000,
            batch_size=256,
            tau=0.005,
            train_freq=(1, "step"),
            gradient_steps=2,
            verbose=1,
            tensorboard_log=TENSORBOARD_LOG_DIR,
            ent_coef="auto",
            seed=int(os.environ.get("SEED", 0)),
        )

    callbacks = [
        VideoRecordingCallback(video_folder=TRAINING_VIDEOS_DIR, record_freq=50000, verbose=1),
        EvalCallback(env, best_model_save_path=BEST_MODEL_DIR, log_path=LOG_DIR,
                     eval_freq=25000, deterministic=True, render=False),
        CheckpointCallback(save_freq=max(1_000_000 // 4, 1), save_path="./saved_models/",
                           name_prefix="trex_sac", save_replay_buffer=False),
    ]

    final_model_path = os.path.join(SAVED_MODELS_DIR, "trex_sac_final")
    interrupted_model_path = os.path.join(SAVED_MODELS_DIR, "trex_sac_interrupted")

    try:
        model.learn(
            total_timesteps=5_000_000,
            callback=callbacks,
            reset_num_timesteps=False,
            progress_bar=True,
            tb_log_name=f"seed_{os.environ.get('SEED', 0)}",
        )
        model.save(final_model_path)
        print(f"Training completed! Model saved to {final_model_path}", flush=True)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user", flush=True)
        model.save(interrupted_model_path)
        print(f"Model saved to {interrupted_model_path}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    # --- TRAIN (resume from the saved 10M checkpoint; pass resume_path=None for a fresh run) ---
    train_trex(resume_path="/home/cpahl_pdx/trex-project/best_models/sac-93238-eeaebc0-10M")

    # --- MAKE MULTI-ANGLE RESULT VIDEOS FROM A SAVED .ZIP (run after training) ---
    # generate_multi_camera_videos(
    #     model_path="/home/cpahl_pdx/trex-project/best_models/sac-93238-eeaebc0-10M",
    #     output_dir=TEST_VIDEOS_DIR,
    # ) 