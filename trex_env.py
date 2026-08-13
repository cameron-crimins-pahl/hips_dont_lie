# trex_env.py
import mujoco
import numpy as np
import os
import sys
import random
import glob, re

np.random.seed(42)


def resample_path(path, n=20):
    path = np.array(path)
    if len(path) < 2:
        return np.tile(path[-1] if len(path) else np.zeros(3), (n, 1))
    idx = np.linspace(0, len(path) - 1, n)
    return np.stack([np.interp(idx, np.arange(len(path)), path[:, d]) for d in range(3)], axis=1)

class TRexEnv:
    def __init__(self, xml_path, render_mode=None):

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.xml_path = xml_path
        
        self.step_limit = 1000
        self.current_step = 0
        # self.
        self.render_mode = render_mode
        self.viewer = None
        self.dist_to_footprint = 0
        self.footprint_score = 0
        self.stance_contact_timer = {"Left": 0.0, "Right": 0.0}
        self.last_dwell = {"Left": 0.0, "Right": 0.0}
        self.low_velocity_steps = 0
        self.prev_swing_xy = None
        self.last_interval_left = None
        self.last_interval_right = None
        

        self.eval_mode = False       
        self.rsi_prob = 0.5          
        self.rsi_min_index = 3        
        self.snapshot_pool = []
        self.snapshot_pool_max = 3000
        self._prev_index = 0
        self.last_plant_step = 0
        self.stride_intervals = []
        self.swing_dist = {"Left": 0.0, "Right": 0.0}
        self.v_filt = 0.0
        self.gap  =0

        self.swing_path = {"Left": [], "Right": []}
        self.last_swing_path = {"Left": None, "Right": None}


        self._get_obs()
        self.observation_size = self.observation.shape[0]
        self.action_size = self.model.nu
        self.last_hip_x = 0.0
        self.last_skull_y = 0.0
        self.last_torso1_y =0.0
        self.torso1_forward_reward =0

        self.head_forward_vector = [0, 0, 3]
        self.max_torque = 0
        self.bonus = 0
        self.foot = "Left"
        self.steppe = "footprint1"
        self.feet_contact = "none"
        self.skull_score = 0
        self.data.ctrl[:] = 0.0
        
        
        self.index = 0
        self.chain_score = 0.0
        self.toe_progress = {"toe_3_1_L_w": 0, "toe_3_1_R_x": 0}
        self.dt = self.model.opt.timestep
        
        self.left_toe_names = [self.model.geom(id).name for id in range(self.model.ngeom) if "toe_3_1_L_z" in self.model.geom(id).name]
        self.right_toe_names = [self.model.geom(id).name for id in range(self.model.ngeom) if "toe_3_1_R_x" in self.model.geom(id).name]
        self.toe_ids = [self.model.geom(id).name for id in range(self.model.ngeom) if "toe" in self.model.geom(id).name]
        self.foot_contact_ticker = {}

        self.com_velocity = 0

        mujoco.mj_step(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)

    def _get_obs(self):
        qpos = np.copy(self.data.qpos[3:])
        qvel = np.copy(self.data.qvel)
        
        step_duration = 0.8
        phase = (self.data.time % step_duration) / step_duration
        
        if not hasattr(self, "skull_score"):
            self.skull_score = 0
        if not hasattr(self, "last_hip_x"):
            self.last_hip_x = 0
        if not hasattr(self, "index"):
            self.index = 0

        if not hasattr(self, "last_skull_y"):
            self.last_skull_y = 0.0
            
        if not hasattr(self, "last_skull_z"):
            self.last_skull_z = 0.0

        if not hasattr(self, "footprints"):
            self.footprints = [
                (self.data.geom_xpos[self.model.geom("footprint1").id], "Left"),
                (self.data.geom_xpos[self.model.geom("footprint2").id], "Right"),
                (self.data.geom_xpos[self.model.geom("footprint3").id], "Left"),
                (self.data.geom_xpos[self.model.geom("footprint4").id], "Right"),
                (self.data.geom_xpos[self.model.geom("footprint5").id], "Left"),
                (self.data.geom_xpos[self.model.geom("footprint6").id], "Right"),
                (self.data.geom_xpos[self.model.geom("footprint7").id], "Left"),
                (self.data.geom_xpos[self.model.geom("footprint8").id], "Right"),
                (self.data.geom_xpos[self.model.geom("footprint9").id], "Left"),
                (self.data.geom_xpos[self.model.geom("footprint10").id], "Right"),
                (self.data.geom_xpos[self.model.geom("footprint11").id], "Left"),
                (self.data.geom_xpos[self.model.geom("footprint12").id], "Right"),
                (self.data.geom_xpos[self.model.geom("footprint13").id], "Left"),
                (self.data.geom_xpos[self.model.geom("footprint14").id], "Right"),
                (self.data.geom_xpos[self.model.geom("footprint15").id], "Left"),
                (self.data.geom_xpos[self.model.geom("footprint16").id], "Right"),
                (self.data.geom_xpos[self.model.geom("footprint17").id], "Left"),
                (self.data.geom_xpos[self.model.geom("footprint18").id], "Right"),
            ]

        target_pos, target_side = self.footprints[self.index]
        
        heelL = self.data.geom_xpos[self.data.geom("toe_3_1_L_z").id]
        heelR = self.data.geom_xpos[self.data.geom("toe_3_1_R_x").id]
        
        active_foot_pos = heelL if target_side == "Left" else heelR
        foot_to_target = target_pos - active_foot_pos
        
        next_idx = min(self.index + 1, len(self.footprints) - 1)
        next_target_pos, _ = self.footprints[next_idx]
        hip_to_next_target = next_target_pos - self.data.geom_xpos[self.model.geom("HIPS").id]

        self.observation = np.concatenate([
            qpos,
            qvel,
            foot_to_target,
            hip_to_next_target,
            [phase],
            [self.data.qpos[2]],
        ])
        
        return np.nan_to_num(self.observation, 0.0)

    def reset(self):
        self.stance_contact_timer = {"Left": 0.0, "Right": 0.0}
        self.last_dwell = {"Left": 0.0, "Right": 0.0}
        mujoco.mj_resetData(self.model, self.data)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[:] = 0.0
        self.current_step = 0
        self.last_step_side = None
        self.last_foot_positions = {"Left": None, "Right": None}
        self.index = 0
        self.chain_score = 0.0
        self.dist_to_footprint = 0
        self.last_hip_x = 0.0
        self.last_skull_y = 0.0
        self.last_skull_z = 0.0
        self.foot = "Left"
        self.steppe = "footprint1"
        self.low_velocity_steps = 0
        self.foot_contact_ticker = {}
        self.last_torso1_y =0

        self.swing_path = {"Left": [], "Right": []}
        self.last_swing_path = {"Left": None, "Right": None}

        self.swing_dist = {"Left": 0.0, "Right": 0.0}

        self.prev_swing_xy = None
        self.gap=0


        self.last_plant_step = 0
        self.stride_intervals =[]
        self.v_filt = 0.0

        if (not self.eval_mode) and self.snapshot_pool and random.random() < self.rsi_prob:
            snap = random.choice(self.snapshot_pool)
            self.data.qpos[:] = snap["qpos"]
            self.data.qvel[:] = snap["qvel"]
            mujoco.mj_forward(self.model, self.data)
            self.index = snap["index"]
            self.foot = snap["foot"]
            self.steppe = f"footprint{snap['index']+1}"
            print(f"INJECT at index {self.index}", flush=True)
            hip = self.data.geom_xpos[self.model.geom("HIPS").id]
            skull = self.data.geom_xpos[self.model.geom("skull").id]
            self.last_hip_x = hip[0]
            self.last_skull_y = skull[1]
            self.last_skull_z = skull[2]
            if hasattr(self, "last_action"):
                del self.last_action

        self._prev_index = self.index

        return self._get_obs()
    
    def _foot_on_print(self, side, print_name):
        foot = self.left_toe_names if side == "Left" else self.right_toe_names
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = self.model.geom(c.geom1).name if c.geom1 >= 0 else ""
            g2 = self.model.geom(c.geom2).name if c.geom2 >= 0 else ""
            if (g1 in foot and g2 == print_name) or (g2 in foot and g1 == print_name):
                return True
        return False

    def _capture_snapshot(self):
        self.snapshot_pool.append({
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "index": int(self.index),
            "foot": self.foot
        })
        print("snapshot pool")
        print(len(self.snapshot_pool))
        if len(self.snapshot_pool) > self.snapshot_pool_max:
            self.snapshot_pool.pop(random.randrange(len(self.snapshot_pool)))

    def _is_unstable(self):
        if np.any(np.isnan(self.data.qpos)) or np.any(np.isnan(self.data.qvel)):
            return True
        if np.any(np.abs(self.data.qpos) > 100.0):
            return True
        if np.any(np.abs(self.data.qvel) > 1000.0):
            return True
        return False

    def get_center_of_mass(self):
        total_mass = 0
        weighted_com = np.zeros(3)
        for body_id in range(self.model.nbody):
            body_mass = self.model.body_mass[body_id]
            body_pos = self.data.geom_xpos[body_id]
            total_mass += body_mass
            weighted_com += body_mass * body_pos
        if total_mass > 0:
            return weighted_com / total_mass
        return np.zeros(3)

    def step(self, action):
        self.data.ctrl[:] = action
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
            if self._is_unstable():
                return self._get_obs(), -10.0, True, {}
            
        obs = self._get_obs()
            
        for i, (_, side) in enumerate(self.footprints):
            print_name = f"footprint{i+1}"
            if self._foot_on_print(side, print_name):
                self.foot_contact_ticker[print_name] = \
                    self.foot_contact_ticker.get(print_name, 0.0) + self.dt * 10

        reward = self._compute_reward(action)
        self.current_step += 1

        if (not self.eval_mode) and self.index > self._prev_index and self.index >= self.rsi_min_index:
            self._capture_snapshot()

        self._prev_index = self.index

        return obs, reward, self._is_done(), {}
    
    def render(self):
        """
        On ORCA  use render_mode='rgb_array' via TRexGymWrapper 
        """
        if self.render_mode == 'human':
            if self.viewer is None and hasattr(mujoco, 'viewer'):
                try:
                    self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
                except Exception as e:
                    print(f"Warning: Could not launch viewer ({e}). Are you running headlessly?")
                    return
            if self.viewer:
                self.viewer.sync()

    def close(self):
        if self.viewer:
            self.viewer.close()
            self.viewer = None

    def _compute_balance_reward(self):
        com_xy = self.data.subtree_com[0][:2]
        total_force = 0.0
        cop_xy = np.zeros(2)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            force_vec = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, force_vec)
            normal_force = force_vec[0]
            if normal_force > 1e-3:
                total_force += normal_force
                cop_xy += contact.pos[:2] * normal_force
        if total_force > 0:
            cop_xy /= total_force
            dist_com_cop = np.linalg.norm(com_xy - cop_xy)
            balance_reward = np.exp(-5.0 * dist_com_cop)
        else:
            balance_reward = -10.0
        return balance_reward

    def _compute_contact_reward_with_more_toes(self):
        reward = 0.0
        footprints = [
            (self.data.geom_xpos[self.model.geom("footprint1").id], "Left"),
            (self.data.geom_xpos[self.model.geom("footprint2").id], "Right"),
            (self.data.geom_xpos[self.model.geom("footprint3").id], "Left"),
            (self.data.geom_xpos[self.model.geom("footprint4").id], "Right"),
            (self.data.geom_xpos[self.model.geom("footprint5").id], "Left"),
            (self.data.geom_xpos[self.model.geom("footprint6").id], "Right"),
            (self.data.geom_xpos[self.model.geom("footprint7").id], "Left"),
            (self.data.geom_xpos[self.model.geom("footprint8").id], "Right"),
            (self.data.geom_xpos[self.model.geom("footprint9").id], "Left"),
            (self.data.geom_xpos[self.model.geom("footprint10").id], "Right"),
            (self.data.geom_xpos[self.model.geom("footprint11").id], "Left"),
            (self.data.geom_xpos[self.model.geom("footprint12").id], "Right"),
            (self.data.geom_xpos[self.model.geom("footprint13").id], "Left"),
            (self.data.geom_xpos[self.model.geom("footprint14").id], "Right"),
            (self.data.geom_xpos[self.model.geom("footprint15").id], "Left"),
            (self.data.geom_xpos[self.model.geom("footprint16").id], "Right"),
            (self.data.geom_xpos[self.model.geom("footprint17").id], "Left"),
            (self.data.geom_xpos[self.model.geom("footprint18").id], "Right"),
        ]
        footprint_names = ["footprint1","footprint2","footprint3","footprint4","footprint5",
                           "footprint6","footprint7","footprint8","footprint9","footprint10",
                           "footprint11","footprint12","footprint13","footprint14","footprint15"
                           ,"footprint16","footprint17","footprint18"]

        hip_pos = self.data.geom_xpos[self.data.geom("HIPS").id]
        heelL = self.data.geom_xpos[self.data.geom("toe_3_1_L_z").id]
        heelR = self.data.geom_xpos[self.data.geom("toe_3_1_R_x").id]
        target_pos, target_side = footprints[self.index]
        self.steppe = footprint_names[self.index]
        swing_pos = heelL if target_side == "Left" else heelR
        stance_pos = heelR if target_side == "Left" else heelL
        stance_side = "Right" if target_side == "Left" else "Left"
        self.stance_contact_timer[stance_side] += self.dt * 10
        
        dist = np.linalg.norm(swing_pos - target_pos)
        self.dist_to_footprint = round(float(dist), 3)

        last_stance = self.last_foot_positions.get("Right" if target_side == "Left" else "Left")

        if last_stance is not None:
            pin_dist = np.linalg.norm(stance_pos - last_stance)
            reward += 5 * np.exp(-10.0 * pin_dist)

        if hasattr(self, "last_fp_dist") and self.last_index == self.index:
            improvement = self.last_fp_dist - dist
            reward += 10.0 * max(0.0, improvement)
        
        self.last_fp_dist = dist
        self.last_index = self.index

        current_fp_id = self.model.geom(self.steppe).id

        vec_to_target = target_pos - swing_pos
        vec_to_target /= (np.linalg.norm(vec_to_target) + 1e-6)
        dt = self.model.opt.timestep
        swing_vel = (swing_pos - getattr(self, "prev_swing_pos", swing_pos)) / dt
        self.prev_swing_pos = np.copy(swing_pos)
        v_target = np.dot(swing_vel, vec_to_target)
        reward += 1.0 * max(0, v_target)

        stance_pos = heelR if target_side == "Left" else heelL
        dt = self.model.opt.timestep
        stance_vel = (stance_pos - getattr(self, "prev_stance_pos", stance_pos)) / dt
        self.prev_stance_pos = np.copy(stance_pos)
        stance_speed = np.linalg.norm(stance_vel)
        reward -= 0.5 * stance_speed

        # contact_detected = False
        contact_count = 0
        for i in range(self.data.ncon):

            c = self.data.contact[i]
            if "Left" in target_side:
                is_toe = (self.data.geom(c.geom1).name in self.left_toe_names and c.geom2 == current_fp_id)
                is_fp  = (c.geom1 == current_fp_id and self.data.geom(c.geom2).name in self.left_toe_names)
                if (is_toe or is_fp):
                    contact_count += 1
            else:
                is_toe = (self.data.geom(c.geom1).name in self.right_toe_names and c.geom2 == current_fp_id)
                is_fp  = (c.geom1 == current_fp_id and self.data.geom(c.geom2).name in self.right_toe_names)
                if (is_toe or is_fp):
                    contact_count += 1
        
        hip_pos_now = self.data.geom_xpos[self.model.geom("HIPS").id]
        self.swing_path[target_side].append(swing_pos - hip_pos_now)
        
        contact_detected = contact_count > 0

        if contact_detected:
            current_path = resample_path(self.swing_path[target_side])
            other_last = self.last_swing_path["Right" if target_side == "Left" else "Left"]

            if other_last is not None:
                mirrored_other = other_last.copy()
                mirrored_other[:, 1] *= -1  # flip y for sagittal mirror, same sign rule as build_mirror_maps
                path_asym = np.mean(np.linalg.norm(current_path - mirrored_other, axis=1))
                reward -= 35.0 * path_asym  # start light, this is a new, stronger signal
                self.last_path_asym = float(path_asym)
            
            self.last_swing_path[target_side] = current_path
            self.swing_path[target_side] = []

            self.feet_contact = target_pos
            self.footprint_score = target_side

            completion_bonus = 200 * (self.index + 1)
            multi_toe_bonus = 15 * (contact_count - 1)
            reward += completion_bonus + multi_toe_bonus

            self.chain_score += completion_bonus + multi_toe_bonus
            self.last_foot_positions[target_side] = np.copy(swing_pos)

            self.last_step_side = target_side
            self.index = min(self.index + 1, len(footprints) - 1)

            interval = self.current_step - self.last_plant_step
            self.last_plant_step = self.current_step

            swing_xy = swing_pos[:2]

            if self.prev_swing_xy is not None:

                self.swing_dist[target_side] += np.linalg.norm(swing_xy - self.prev_swing_xy)

            self.prev_swing_xy = np.copy(swing_xy)


            INTERVAL_PENALTY_PER_STEP = 132.0   # hard penalty, per step of mismatch
            INTERVAL_CLOSE_BONUS = 25        
            INTERVAL_TOLERANCE = 5    


            if target_side == "Left":
                other_interval = self.last_interval_right
                self.last_interval_left = interval
                other = "Right"

            else:

                other_interval = self.last_interval_left
                self.last_interval_right = interval
                other ="Left"

            if self.swing_dist[other] > 0:
                reward -= 3.0 * abs(self.swing_dist[target_side] - self.swing_dist[other])
                self.swing_dist[target_side] = 0.0 

            if self.index > 1:
                if self.stride_intervals:
                    reward -= 4 * abs(interval - 20)

            if other_interval is not None:
                gap = abs(interval - other_interval)
                self.gap = gap

                # hard penalty: -3 points per step of mismatch, no cap
                reward -= INTERVAL_PENALTY_PER_STEP * gap

                # shaping bonus: rewards getting closer to zero, on top of the penalty
                if gap < INTERVAL_TOLERANCE:
                    reward += INTERVAL_CLOSE_BONUS * (INTERVAL_TOLERANCE - gap)

                
            self.stride_intervals.append(interval)
            # self.stride_intervals = self.stride_intervals[-6:]   
    
            completed_dwell = self.stance_contact_timer[stance_side]
            self.stance_contact_timer[stance_side] = 0.0

            TARGET_DWELL = 0.6
            TOLERANCE = 0.05

            dwell_reward = np.exp(-((completed_dwell - TARGET_DWELL) ** 2) / (2 * TOLERANCE ** 2))
            reward += 55.0 * dwell_reward

            if hasattr(self, "last_completed_dwell"):

                dwell_jump = abs(completed_dwell - self.last_completed_dwell)

                reward -= 5 * dwell_jump

            self.last_completed_dwell = completed_dwell


            if target_side=="Left":
                self.foot ="Right"
            else:
                self.foot="Left"

            contact_detected = True
        
        return float(reward)
    
    def _compute_dynamic_locomotion_reward(self):
        com_pos = self.data.subtree_com[0].copy()
        com_vel = self.data.cvel[self.model.body("HIPS").id][:3]
        skull_fall_vel = self.data.cvel[self.model.body("skull").id][:3]

        footprints = [
            self.data.geom_xpos[self.model.geom(f"footprint{i}").id]
            for i in range(1, 19)
        ]

        target_fp = footprints[self.index]

        dist_to_target = np.linalg.norm(com_pos[:2] - target_fp[:2])

        lead_reward = np.exp(-2.0 * dist_to_target)

        vec_to_target = target_fp[:2] - com_pos[:2]

        vec_to_target /= (np.linalg.norm(vec_to_target) + 1e-6)

        v_alignment = np.dot(com_vel[:2], vec_to_target)

        velocity_reward = 3.0 * max(0, v_alignment)

        fall_penalty = 0.0

        return float(lead_reward + velocity_reward)

    def _compute_stride_regularization(self, current_action):

        reg_reward = 0.0
        
        if hasattr(self, "last_action"):
            action_diff = np.linalg.norm(current_action - self.last_action)
            reg_reward -= 0.1 * action_diff

        self.last_action = np.copy(current_action)

        footprints = [
            (self.data.geom_xpos[self.model.geom(f"footprint{i}").id],
             "Left" if i % 2 == 1 else "Right")
            for i in range(1, 19)
        ]

        target_pos, target_side = footprints[self.index]
        heelL = self.data.geom_xpos[self.data.geom("toe_3_1_L_z").id]
        heelR = self.data.geom_xpos[self.data.geom("toe_3_1_R_x").id]

       
        swing_pos = heelL if target_side == "Left" else heelR

        dt = self.model.opt.timestep
        swing_vel = (swing_pos - getattr(self, "prev_swing_pos_reg", swing_pos)) / dt
        self.prev_swing_pos_reg = np.copy(swing_pos)

        vec_to_target = target_pos[:2] - swing_pos[:2]
        vec_to_target /= (np.linalg.norm(vec_to_target) + 1e-6)
        v_forward = np.dot(swing_vel[:2], vec_to_target)
        if v_forward < 0:
            reg_reward -= 2.0 * abs(v_forward)

        return float(reg_reward)

    def _compute_reward(self, action):

        v = self.data.qvel[0]
        tail6 = self.data.geom_xpos[self.model.geom("tail6").id]
        skull_pos = self.data.geom_xpos[self.model.geom("skull").id]

        head_forward_vec = self.data.xaxis[self.model.geom("skull").id]
        self.head_forward_vector = head_forward_vec
        global_forward = np.array([1.0, 0.0, 0.0])
        head_align = np.dot(head_forward_vec, global_forward)

        head_forward_reward = 3 * max(head_align, 0.0)

        hip_pos = self.data.geom_xpos[self.model.geom("HIPS").id]
        torso_pos = self.data.geom_xpos[self.model.geom("torso1").id]
        neck2_pos = self.data.geom_xpos[self.model.geom("neck2").id]

        xmat = self.data.xmat[self.model.body("skull").id].reshape(3, 3)
        head_forward_vec = xmat[:, 0]
        global_forward = np.array([1.0, 0.0, 0.0])
        head_align = np.dot(head_forward_vec, global_forward)
        head_tilt_up = max(0.0, head_forward_vec[2])
        head_forward_reward = 60 * max(head_align, 0.0) - 5 * head_tilt_up

        smoothness_weight  = 2

        skull_y = skull_pos[1]
        last_skull_y = getattr(self, "last_skull_y", skull_y)
        horizontal_delta = skull_y - last_skull_y 
        self.last_skull_y = skull_y
        head_forward_reward += -abs(horizontal_delta)*5

        # if total_env_steps >3000000:
        skull_z = skull_pos[2]
        last_skull_z = getattr(self, "last_skull_z", skull_z)
        vertical_delta = skull_z - last_skull_z 
        self.last_skull_z = skull_z
        head_forward_reward += -abs(vertical_delta)

        torso1_y = torso_pos[1]
        last_torso1_y = getattr(self, "last_torso1_y", torso1_y)
        t1_horizontal_delta = torso1_y - last_torso1_y 
        self.last_torso1_y = torso1_y
        self.torso1_forward_reward += -abs(t1_horizontal_delta)*5

        # if total_env_steps > 3000000:
            
        contact_reward = self._compute_contact_reward_with_more_toes() * 8

        # else:
            
            # contact_reward = self._compute_contact_reward() * 8

        balance_reward = self._compute_dynamic_locomotion_reward() * 4

        balance_reward += (self._compute_stride_regularization(action) * smoothness_weight)

        # self.skull_score = balance_reward

        total_reward = contact_reward + balance_reward + head_forward_reward

        # if hip_pos[2]<2:
        #     total_reward += -10.0 * (0.3 - hip_pos[2])**2

        if skull_pos[2]<neck2_pos[2]:
            total_reward += -40

        """next + points for 3 toes to contact each print
        add torso1 actuator and 1 more tail act
        then
        adjust flex of skull joint
        then penalize skull for left/right /up/down
        amplify smoothness reward"""

        hip_x = hip_pos[0]
        last_hip_x = getattr(self, 'last_hip_x', hip_x)
        forward_delta = hip_x - last_hip_x
        self.last_hip_x = hip_x

        if forward_delta > 0:

            total_reward += 175.0 * forward_delta   # ~3 pts/step while moving forward

        else:

            total_reward += 25.0 * forward_delta

        self.skull_score = forward_delta

        if 1 > v > 0:

            total_reward += 75

        elif 1 < v < 3:

            total_reward += 150

        else:

            total_reward += -10

        # if the skull is BEHIND the first torso then minus 100
        #  i want to try with this commented just to see what happens
        if skull_pos[0] < torso_pos[0]:
            total_reward += -40

        if torso_pos[2] < hip_pos[2]:
            total_reward += -20

        if abs(torso_pos[1])>.05:
            total_reward += -60

        # if self.current_step > 70:
        #     total_reward += self.current_step
        
        # BAD TOUCHING
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = self.model.geom(c.geom1).name if c.geom1 >= 0 else "none"
            g2 = self.model.geom(c.geom2).name if c.geom2 >= 0 else "none"

            if ("tail6" in (g1, g2)) and any(x in g1+g2 for x in ["floor"]):
                total_reward -= 500

            if ("_k" in (g1, g2)) and any(x in g1+g2 for x in ["floor"]):
                total_reward -= 25

            # if ("HIPS" in (g1, g2)) and any(x in g1+g2 for x in ["tibia","femur","floor"]):
            #     total_reward -= 50

        self.bonus += total_reward
        return total_reward

    def _is_done(self):

        hip_height = self.data.geom_xpos[self.model.geom("HIPS").id][2]

        bad_toes = ["skull", "ARMS", "HIPS"]

        good_toes = ["metatarsalL_w","toe_3_1_L_w","toe_3_1_L_z","toe_2_1_L_z","toe_2_1_L_w",
                     "toe_4_1_L_z","toe_4_1_L_w","metatarsalR_w","toe_3_1_R_w","toe_3_1_R_x",
                     "toe_2_1_R_z","toe_2_1_R_w","toe_4_1_R_z","toe_4_1_R_w"]

        if self.current_step > 70:
            
            for i in range(self.data.ncon):
                contact = self.data.contact[i]
                geom1_name = self.model.geom(contact.geom1).name if contact.geom1 >= 0 else "none"
                geom2_name = self.model.geom(contact.geom2).name if contact.geom2 >= 0 else "none"
                
                if geom1_name in ["tail6"] and geom2_name == "floor":
                    return True
                
                if geom2_name in ["tail6"] and geom1_name == "floor":
                    return True
                
            v = self.data.qvel[0]

            if v < 0.05:

                self.low_velocity_steps = self.low_velocity_steps + 1
                
                if self.low_velocity_steps > 8:

                    return True

            else:

                self.low_velocity_steps = 0

        for i in range(self.data.ncon):

            contact = self.data.contact[i]
            geom1_name = self.model.geom(contact.geom1).name if contact.geom1 >= 0 else "none"
            geom2_name = self.model.geom(contact.geom2).name if contact.geom2 >= 0 else "none"

            if geom1_name in bad_toes and geom2_name == "floor":
                return True
            if geom2_name in bad_toes and geom1_name == "floor":
                return True
            if geom1_name in bad_toes and "footprint" in geom2_name:
                return True
            if geom2_name in bad_toes and "footprint" in geom1_name:
                return True

        if hip_height < 1:
            return True
        
        if self.current_step >= self.step_limit:
            return True
        
        return False
    