import gymnasium as gym
import numpy as np
from stable_baselines3 import TD3, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecVideoRecorder
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement, CheckpointCallback
from stable_baselines3.common.noise import NormalActionNoise
import os
from typing import Any, Dict
from trex_env import TRexEnv
import cv2
import sys
import mujoco
import time

# ── Import all paths from config ──────────────────────────────────────────────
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

rows_list = []


def overlay_image(background, overlay, x, y):
    """Overlay RGBA PNG on BGR background at (x,y)."""
    h, w = overlay.shape[:2]
    alpha = overlay[:, :, 3] / 255.0
    for c in range(3):
        background[y:y+h, x:x+w, c] = (
            alpha * overlay[:, :, c] + (1 - alpha) * background[y:y+h, x:x+w, c]
        )
    return background


def quick_test_cameras(model_path):
    """Quick test to see what cameras are available in your model."""
    model = TD3.load(model_path)
    env = TRexGymWrapper(XML_PATH, render_mode='rgb_array')

    print("Testing available cameras:")
    test_cameras = ["diagonal", "target", "side", "front", "top", "diag_front", "track", "follow_close"]
    available_cameras = []

    for camera_name in test_cameras:
        try:
            env.renderer.update_scene(env.env.data, camera=camera_name)
            frame = env.renderer.render()
            if frame is not None:
                available_cameras.append(camera_name)
                print(f"{camera_name} - Available")
            else:
                print(f"{camera_name} - Not working")
        except Exception:
            print(f"{camera_name} - Not found")

    env.close()
    print(f"\nAvailable cameras: {available_cameras}")
    return available_cameras


def generate_multi_camera_videos(model_path, cameras=None, duration_steps=250, output_dir=None):
    """Generate videos from multiple camera angles using a trained SAC model."""
    if cameras is None:
        cameras = ["diagonal", "target", "side", "front", "top", "fixed_track"]
    if output_dir is None:
        output_dir = TEST_VIDEOS_DIR

    print(f"Loading model from: {model_path}")
    model = SAC.load(model_path)

    os.makedirs(output_dir, exist_ok=True)

    for camera_name in cameras:
        print(f"Recording from camera: {camera_name}")
        try:
            env = TRexGymWrapper(XML_PATH, render_mode='rgb_array')
            video_path = os.path.join(output_dir, f"trex_{camera_name}_view.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_path, fourcc, 30.0, (1920, 1080))

            obs, _ = env.reset()
            done = False
            step_count = 0
            total_reward = 0

            while not done and step_count < 500:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated
                step_count += 1

                try:
                    env.renderer.update_scene(env.env.data, camera=camera_name)
                    frame = env.renderer.render()
                    frame_with_overlay = add_height_overlay(frame, env.env)
                    frame_bgr = cv2.cvtColor(frame_with_overlay, cv2.COLOR_RGB2BGR)
                    out.write(frame_bgr)
                except Exception as e:
                    print(f"Warning: Camera '{camera_name}' not found, skipping frame. Error: {e}")
                    break

                if terminated or truncated:
                    obs, _ = env.reset()

                if step_count % 100 == 0:
                    print(f"Progress: {step_count}/{duration_steps} steps, reward so far: {total_reward:.1f}")

            out.release()
            env.close()
            print(f"Video saved: {video_path}")
            print(f"Final reward: {total_reward:.2f}")

        except Exception as e:
            print(f"Failed to record from camera '{camera_name}': {e}")
            if 'out' in locals():
                out.release()
            if 'env' in locals():
                env.close()
            continue

    print(f"All videos saved to: {output_dir}/")


def draw_foot_contacts(frame, feet, toe_assets, offset=(20, 20), scale=0.1):
    feet_set = set(feet)
    for toe, data in toe_assets.items():
        pos = (int(data["pos"][0]*scale+offset[0]), int(data["pos"][1]*scale+offset[1]))
        img = data["contact"] if toe in feet_set else data["idle"]
        img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frame = overlay_image(frame, img, pos[0], pos[1])
    return frame


def deg_to_compass(deg):
    dirs = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    idx = int((deg + 22.5) // 45) % 8
    return dirs[idx]


def add_height_overlay(frame, env):
    hip_geom_id = env.model.geom("HIPS").id
    skull_geom_id = env.model.geom("skull").id
    hip_pos = env.data.geom_xpos[hip_geom_id]
    hip_height = hip_pos[2]
    hip_y_pos = -abs(hip_pos[1])
    skull_pos = env.data.geom_xpos[skull_geom_id]

    foot_L = env.data.xpos[env.model.body("toe_3_1_L").id]
    foot_R = env.data.xpos[env.model.body('toe_3_1_R').id]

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
        cv2.putText(frame, f"{label}: {value}", (margin_x+1, y+1), font, f_scale, (0, 0, 0), f_thick+1)
        cv2.putText(frame, f"{label}: {value}", (margin_x, y), font, f_scale, color, f_thick)

    draw_row("EPISODE STEP", env.current_step, 0)
    draw_row("TOTAL STEPS", env.get_latest_timestep(), 1)
    draw_row("CAMERA", CAMERA, 2)
    draw_row("HEAD DIR", f"{yaw_deg:.1f}° ({compass_heading})", 3)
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


class TRexGymWrapper(gym.Env):
    """Minimal wrapper to make TRexEnv compatible with gymnasium/stable-baselines3."""

    def __init__(self, xml_path, render_mode=None, curriculum_level=1):
        super().__init__()
        self.curriculum_level = curriculum_level
        self.env = TRexEnv(xml_path, render_mode)

        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.env.action_size,),
            dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.env.observation_size,),
            dtype=np.float32
        )
        self.render_mode = render_mode

        if render_mode == 'rgb_array':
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
        if self.render_mode == 'rgb_array':
            self.renderer._scene_option.flags[mujoco.mjtVisFlag.mjVIS_COM] = True 
            self.renderer._scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            self.renderer._scene_option.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = True
            self.renderer.update_scene(self.env.data, camera=CAMERA)
            frame = self.renderer.render()
            frame_bgr = add_height_overlay(frame, self.env)
            return frame_bgr
        else:
            return self.env.render()

    def close(self):
        self.env.close()
        if hasattr(self, 'renderer'):
            self.renderer.close()

class VideoRecordingCallback(BaseCallback):
    """Callback to record videos periodically during training."""

    def __init__(self, video_folder=None, record_freq=50000, verbose=0):
        super().__init__(verbose)
        self.video_folder = video_folder or TRAINING_VIDEOS_DIR
        self.record_freq = record_freq
        os.makedirs(self.video_folder, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.record_freq == 0:
            print(f"Recording video at step {self.num_timesteps}")
            try:
                self.record_video_manual()
            except Exception as e:
                print(f"Video recording failed: {e}")
        return True

    def record_video_gymnasium(self):
        """Record using gymnasium's RecordVideo wrapper."""
        try:
            print("Creating video recording environment...")
            env = TRexGymWrapper(XML_PATH, render_mode='rgb_array')
            test_frame = env.render()
            print(f"Render test: frame shape = {test_frame.shape if test_frame is not None else 'None'}")

            env = gym.wrappers.RecordVideo(
                env,
                video_folder=self.video_folder,
                name_prefix=f"trex_step_{self.num_timesteps}",
                episode_trigger=lambda x: True,
                disable_logger=False
            )

            print("Starting video recording episode...")
            obs, _ = env.reset()
            done = False
            step_count = 0
            total_reward = 0

            while not done and step_count < 500:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated
                step_count += 1
                if step_count % 100 == 0:
                    print(f"Video recording: step {step_count}, reward so far: {total_reward:.1f}")

            env.close()
            print(f"Video recording completed: {step_count} steps, total reward: {total_reward:.1f}")

            import glob
            video_files = glob.glob(os.path.join(self.video_folder, "*.mp4"))
            print(f"Video files in folder: {len(video_files)} total")

        except Exception as e:
            print(e)
            raise e

    def record_video_manual(self):
        """Manual video recording using opencv — works headlessly on ORCA."""
        try:
            env = TRexGymWrapper(XML_PATH, render_mode='rgb_array')
            video_path = os.path.join(self.video_folder, f"trex_manual_step_{self.num_timesteps}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_path, fourcc, 30.0, (1920, 1080))

            print(f"Recording manual video to: {video_path}")

            obs, _ = env.reset()
            done = False
            step_count = 0
            total_reward = 0

            for _ in range(500):
                frame = env.render()
                if frame is not None:
                    # FIX: cv2.cvtColor does not accept a 'camera' kwarg — removed
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    out.write(frame_bgr)

                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                step_count += 1

                if terminated or truncated:
                    obs, _ = env.reset()

            out.release()
            env.close()
            print(f"Manual video saved: {video_path}")
            print(f"Episode stats: {step_count} steps, reward: {total_reward:.1f}")

        except Exception as e:
            print(f"Manual video recording failed: {e}")
            import traceback
            traceback.print_exc()


def train_trex():
    
    def make_env():
        return TRexGymWrapper(XML_PATH, curriculum_level=1)
    
    def lr_schedule(progress_remaining):   # goes 1.0 -> 0.0 over training
        return 3e-4 + (1e-3 - 3e-4) * progress_remaining

    env = make_vec_env(make_env, n_envs=4)

    n_actions = env.action_space.shape[0]
    target_entropy=-0.5 * n_actions

    def lr_schedule(progress_remaining):
        # progress_remaining: 1.0 at start → 0.0 at end of training
        return 3e-4 + (1e-3 - 3e-4) * progress_remaining

    # model = SAC(
    #     "MlpPolicy",
    #     env,
    #     learning_rate=lr_schedule,
    #     learning_starts=5000,
    #     buffer_size=8000000,
    #     batch_size=256,
    #     tau=0.005,
    #     train_freq=(1, "step"),
    #     gradient_steps=2,
    #     action_noise=None,
    #     verbose=1,
    #     tensorboard_log=TENSORBOARD_LOG_DIR,
    #     ent_coef="auto",
    #     seed=int(os.environ.get("SEED", 0))
    # )


    # TSTART FROM CHECKPOINT
    model = SAC.load(
        os.path.join("/home/cpahl_pdx/trex-project/saved_models/trex_sac_10000000_steps.zip"),
        env=env,
        tensorboard_log=TENSORBOARD_LOG_DIR,
        print_system_info=True
    )

    eval_callback = EvalCallback(
        env,
        best_model_save_path=BEST_MODEL_DIR,
        log_path=LOG_DIR,
        eval_freq=25000,
        deterministic=True,
        render=False
    )

    video_callback = VideoRecordingCallback(
        video_folder=TRAINING_VIDEOS_DIR,
        record_freq=50000,
        verbose=1
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(1_000_000 // 4, 1),
        save_path="./saved_models/",
        name_prefix="trex_sac",
        save_replay_buffer=False,      
    )

    print("Starting T-Rex SAC training...")
    print(f"XML: {XML_PATH}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print(f"Videos will be saved to: {TRAINING_VIDEOS_DIR}")
    print(f"Tensorboard logs: {TENSORBOARD_LOG_DIR}")

    final_model_path = os.path.join(SAVED_MODELS_DIR, "trex_sac_final")
    interrupted_model_path = os.path.join(SAVED_MODELS_DIR, "trex_sac_interrupted")

    try:
        model.learn(
            total_timesteps=5000000,
            callback=[video_callback, eval_callback, checkpoint_callback],
            reset_num_timesteps=False,
            progress_bar=True,
            tb_log_name=f"seed_{os.environ.get('SEED', 0)}"
        )
        model.save(final_model_path)
        print(f"Training completed! Model saved to {final_model_path}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        model.save(interrupted_model_path)
        print(f"Model saved to {interrupted_model_path}")

    finally:
        env.close()


def test_trained_model(model_path=None):
    """Test a trained SAC model and record a video."""
    if model_path is None:
        model_path = os.path.join(SAVED_MODELS_DIR, "trex_sac_final")

    model = SAC.load(model_path)
    env = TRexGymWrapper(XML_PATH, render_mode='rgb_array')
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=TEST_VIDEOS_DIR,
        name_prefix="trex_final_test"
    )

    obs, _ = env.reset()
    total_reward = 0
    print("Testing trained SAC model...")

    for step in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    env.close()
    print(f"Test completed! Total reward: {total_reward:.2f}")
    print(f"Test video saved to {TEST_VIDEOS_DIR}")


if __name__ == "__main__":
    train_trex()

    # test_trained_model()

    # generate_multi_camera_videos(
    #     model_path=os.path.join(SAVED_MODELS_DIR, "trex_sac_final"),
    #     duration_steps=300,
    #     output_dir=TEST_VIDEOS_DIR
    # )
