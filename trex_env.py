import mujoco
import numpy as np
import os
import sys
import random
import glob, re

np.random.seed(42)

class TRexEnv:
    def __init__(self, xml_path, render_mode=None):

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.xml_path = xml_path

        self.step_limit = 1000
        self.current_step = 0
        self.render_mode = render_mode
        self.viewer = None
        self.dist_to_footprint = 0
        self.footprint_score = 0
        self.stance_contact_timer = {"Left": 0.0, "Right": 0.0}
        self.low_velocity_steps = 0


        self.step_duration     = 0.8    
        self.swing_height       = 0.35   
        self.target_speed       = 2.0  
        self.target_hip_height   = 2.3    
        self.head_align          = 0.0    

        self._get_obs()
        self.observation_size = self.observation.shape[0]
        self.action_size = self.model.nu
        self.last_hip_x = 0.0
        self.last_skull_y = 0.0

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
        self.last_fp_dist = 0 
        self.last_index = 0
        self.toe_progress = {"toe_3_1_L_w": 0, "toe_3_1_R_x": 0}
        self.dt = self.model.opt.timestep

        self.left_toe_names = [self.model.geom(id).name for id in range(self.model.ngeom) if "L_z" in self.model.geom(id).name]
        self.right_toe_names = [self.model.geom(id).name for id in range(self.model.ngeom) if "R_x" in self.model.geom(id).name]
        self.toe_ids = [self.model.geom(id).name for id in range(self.model.ngeom) if "toe" in self.model.geom(id).name]


        assert len(self.left_toe_names) == len(self.right_toe_names), \
            f"Asymmetric toe detection — L={self.left_toe_names} R={self.right_toe_names}"

        self.com_velocity = 0

        mujoco.mj_step(self.model, self.data)
        mujoco.mj_resetData(self.model, self.data)

    def _get_obs(self):
        qpos = np.copy(self.data.qpos[3:])
        qvel = np.copy(self.data.qvel)

        step_duration = getattr(self, "step_duration", 0.8)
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

    def get_latest_timestep(self):

        run_dirs = glob.glob(os.path.expanduser("~/scratch/trex-sac-*/training_videos/"))

        if not run_dirs:
            return 0

        latest_dir = max(run_dirs, key=os.path.getmtime)
        files = glob.glob(os.path.join(latest_dir, "*.mp4"))

        if not files:
            return 0

        latest_file = max(files, key=os.path.getmtime)
        match = re.search(r'(\d+)', os.path.basename(latest_file))

        return int(match.group(1)) if match else 0

    def reset(self):
        self.stance_contact_timer = {"Left": 0.0, "Right": 0.0}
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
        self.last_fp_dist = None
        self.last_index = 0

        self._foot_print_steps = {}

        return self._get_obs()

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
        reward = self._compute_reward_legacy(action)   #
        self.current_step += 1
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

    def _foot_planted(self, target_side):
        current_fp_id = self.model.geom(f"footprint{self.index + 1}").id
        toe_names = self.left_toe_names if target_side == "Left" else self.right_toe_names
        count = 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            n1 = self.data.geom(c.geom1).name if c.geom1 >= 0 else "none"
            n2 = self.data.geom(c.geom2).name if c.geom2 >= 0 else "none"
            if (n1 in toe_names and c.geom2 == current_fp_id) or \
               (c.geom1 == current_fp_id and n2 in toe_names):
                count += 1
        return count > 0, count


    def _compute_reward(self, action):

        if not hasattr(self, "footprints"):
            self._get_obs()

        phase = (self.data.time % self.step_duration) / self.step_duration

        target_pos, target_side = self.footprints[self.index]
        self.steppe = f"footprint{self.index + 1}" 
        self.foot   = target_side                     

        heelL = self.data.geom_xpos[self.data.geom("toe_3_1_L_z").id]
        heelR = self.data.geom_xpos[self.data.geom("toe_3_1_R_x").id]
        swing = heelL if target_side == "Left" else heelR

        skull = self.data.geom_xpos[self.model.geom("skull").id]
        neck2 = self.data.geom_xpos[self.model.geom("neck2").id]
        hip   = self.data.geom_xpos[self.model.geom("HIPS").id]
        torso = self.data.geom_xpos[self.model.geom("torso1").id]

   
        xmat = self.data.xmat[self.model.body("skull").id].reshape(3, 3)
        head_forward_vec = xmat[:, 0]
        self.head_forward_vector = head_forward_vec
        head_align = float(np.dot(head_forward_vec, np.array([1.0, 0.0, 0.0])))
        self.head_align = head_align


        prev_pos, _ = self.footprints[max(self.index - 2, 0)]
        ref_xy = (1.0 - phase) * prev_pos[:2] + phase * target_pos[:2]
        ref_z  = target_pos[2] + self.swing_height * np.sin(np.pi * phase)
        ref    = np.array([ref_xy[0], ref_xy[1], ref_z])
        track_err = float(np.linalg.norm(swing - ref))

    
        self.dist_to_footprint = round(float(np.linalg.norm(swing[:2] - target_pos[:2])), 3)

  
        r_track  = np.exp(-3.0 * track_err)                                    
        r_head   = max(head_align, 0.0)                                        
        r_speed  = np.exp(-((self.data.qvel[0] - self.target_speed) ** 2) / (2 * 0.6 ** 2))
        r_height = np.exp(-2.0 * abs(hip[2] - self.target_hip_height))        

        skill = (0.45 * r_track +
                 0.20 * r_head  +
                 0.20 * r_speed +
                 0.15 * r_height)
        

  
        gate = 1.0

        if skull[2] < neck2[2]:
            gate = 0.0

        if skull[0] < torso[0]:
            gate *= 0.5   

        reward = gate * skill

        planted, contact_count = self._foot_planted(target_side)
        
        if planted and phase > 0.6:
            xy_err = float(np.linalg.norm(swing[:2] - target_pos[:2]))
            plant_bonus = 20.0 * np.exp(-5.0 * xy_err)        
            multi_toe   = 2 * max(contact_count - 1, 0)    
            reward += plant_bonus + multi_toe
            self.chain_score += plant_bonus + multi_toe   
            self.last_foot_positions[target_side] = np.copy(swing)
            self.last_step_side = target_side
            self.feet_contact = target_pos
            self.footprint_score = target_side
            self.index = min(self.index + 1, len(self.footprints) - 1)


        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = self.model.geom(c.geom1).name if c.geom1 >= 0 else "none"
            g2 = self.model.geom(c.geom2).name if c.geom2 >= 0 else "none"
            if ("tail6" in (g1, g2)) and "floor" in g1 + g2:
                reward -= 0.5
            if ("HIPS" in (g1, g2)) and any(x in g1 + g2 for x in ["tibia", "femur"]):
                reward -= 0.5
            if ("_k" in (g1, g2)) and "floor" in g1 + g2:
                reward -= 10

        
        hip_x = hip[0]

        last_hip_x = getattr(self, 'last_hip_x', hip_x)

        forward_delta = hip_x - last_hip_x

        self.last_hip_x = hip_x

        if forward_delta > 0:

            reward += forward_delta # ~3 pts/step while moving forward

        else:

            reward += forward_delta

        self.skull_score = reward     
        self.bonus += reward            
        return float(reward)

  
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

    def _compute_contact_reward(self):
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
        ]
        footprint_names = ["footprint1","footprint2","footprint3","footprint4","footprint5",
                           "footprint6","footprint7","footprint8","footprint9","footprint10",
                           "footprint11","footprint12","footprint13"]

        hip_pos = self.data.geom_xpos[self.data.geom("HIPS").id]
        heelL = self.data.geom_xpos[self.data.geom("toe_3_1_L_z").id]
        heelR = self.data.geom_xpos[self.data.geom("toe_3_1_R_x").id]
        target_pos, target_side = footprints[self.index]
        self.steppe = footprint_names[self.index]
        swing_pos = heelL if target_side == "Left" else heelR
        stance_pos = heelR if target_side == "Left" else heelL

        dist = np.linalg.norm(swing_pos - target_pos)
        self.dist_to_footprint = round(float(dist), 3)

        last_stance = self.last_foot_positions.get("Right" if target_side == "Left" else "Left")
        if last_stance is not None:
            pin_dist = np.linalg.norm(stance_pos - last_stance)
            reward += 2.0 * np.exp(-10.0 * pin_dist)

        if hasattr(self, "last_fp_dist") and self.last_fp_dist is not None and self.last_index == self.index:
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

        contact_detected = False
        for i in range(self.data.ncon):
            self.feet_contact = target_pos
            self.footprint_score = target_side
            c = self.data.contact[i]
            if "Left" in target_side:
                is_toe = (self.data.geom(c.geom1).name in self.left_toe_names and c.geom2 == current_fp_id)
                is_fp  = (c.geom1 == current_fp_id and self.data.geom(c.geom2).name in self.left_toe_names)
            else:
                is_toe = (self.data.geom(c.geom1).name in self.right_toe_names and c.geom2 == current_fp_id)
                is_fp  = (c.geom1 == current_fp_id and self.data.geom(c.geom2).name in self.right_toe_names)

            if (is_toe or is_fp):
                completion_bonus = 200 * (self.index + 1)
                reward += completion_bonus
                self.chain_score += completion_bonus
                self.last_foot_positions[target_side] = np.copy(swing_pos)
                self.last_step_side = target_side
                self.index = min(self.index + 1, len(footprints) - 1)

                if target_side == "Left":
                    self.foot = "Right"
                else:
                    self.foot = "Left"

                contact_detected = True
                break

        return float(reward)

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
        ]
        footprint_names = ["footprint1","footprint2","footprint3","footprint4","footprint5",
                           "footprint6","footprint7","footprint8","footprint9","footprint10",
                           "footprint11","footprint12","footprint13"]

        hip_pos = self.data.geom_xpos[self.data.geom("HIPS").id]
        heelL = self.data.geom_xpos[self.data.geom("toe_3_1_L_z").id]
        heelR = self.data.geom_xpos[self.data.geom("toe_3_1_R_x").id]
        target_pos, target_side = footprints[self.index]
        self.steppe = footprint_names[self.index]
        swing_pos = heelL if target_side == "Left" else heelR
        stance_pos = heelR if target_side == "Left" else heelL

        dist = np.linalg.norm(swing_pos - target_pos)
        self.dist_to_footprint = round(float(dist), 3)

        last_stance = self.last_foot_positions.get("Right" if target_side == "Left" else "Left")

        if last_stance is not None:
            pin_dist = np.linalg.norm(stance_pos - last_stance)
            reward += 2.0 * np.exp(-10.0 * pin_dist)

        if hasattr(self, "last_fp_dist") and self.last_fp_dist is not None and self.last_index == self.index:
            improvement = self.last_fp_dist - dist
            reward += 10.0 * (improvement)
        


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

        contact_detected = contact_count > 0

        if contact_detected:
            self.feet_contact = target_pos
            self.footprint_score = target_side

            xy_err = float(np.linalg.norm(swing_pos[:2] - target_pos[:2]))
            completion_bonus = 250.0 * np.exp(-5.0 * xy_err)
            multi_toe_bonus = 15 * (contact_count - 1)
            reward += completion_bonus + multi_toe_bonus
            self.chain_score += completion_bonus + multi_toe_bonus
            self.last_foot_positions[target_side] = np.copy(swing_pos)
            self.last_step_side = target_side

            self.index = min(self.index + 1, len(footprints) - 1)
            if self.foot == "Left":
                self.foot = "Right"
            else:
                self.foot = "Left"

            contact_detected = True
            
        if dist < 0.15 and not contact_detected:
            
            reward += 5.0 * (0.15 - dist) / 0.15

        return float(reward)

    def _compute_dynamic_locomotion_reward(self):
        com_pos = self.data.subtree_com[0].copy()
        com_vel = self.data.cvel[self.model.body("HIPS").id][:3]
        skull_fall_vel = self.data.cvel[self.model.body("skull").id][:3]

        footprints = [
            self.data.geom_xpos[self.model.geom(f"footprint{i}").id]
            for i in range(1, 14)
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
            for i in range(1, 14)
        ]
        target_pos, target_side = footprints[self.index]
        
        heelL = self.data.geom_xpos[self.data.geom("toe_3_1_L_z").id]
        heelR = self.data.geom_xpos[self.data.geom("toe_3_1_R_x").id]

        if target_side == "Left":

            swing_pos = heelL

        else:

            swing_pos = heelR

        # swing_pos = heelL if target_side == "Left" else heelR

        dt = self.model.opt.timestep
        swing_vel = (swing_pos - getattr(self, "prev_swing_pos_reg", swing_pos)) / dt
        self.prev_swing_pos_reg = np.copy(swing_pos)

        vec_to_target = target_pos[:2] - swing_pos[:2]
        vec_to_target /= (np.linalg.norm(vec_to_target) + 1e-6)
        v_forward = np.dot(swing_vel[:2], vec_to_target)
        if v_forward < 0:
            reg_reward -= 2.0 * abs(v_forward)

        return float(reg_reward)

    # OLD OLD OLD— the additive stack that reached 13 steps. Preserved

    # call site. 

    def _compute_reward_legacy(self, action):

        v = self.data.qvel[0]
        tail6 = self.data.geom_xpos[self.model.geom("tail6").id]
        skull_pos = self.data.geom_xpos[self.model.geom("skull").id]

        head_forward_vec = self.data.xaxis[self.model.geom("skull").id]
        self.head_forward_vector = head_forward_vec
        global_forward = np.array([1.0, 0.0, 0.0])
        head_align = np.dot(head_forward_vec, global_forward)

        head_forward_reward = 3 * max(head_align, 0.0)

        fall_penalty = -10.0 if skull_pos[2] < 1.75 else 0.0
        hip_pos = self.data.geom_xpos[self.model.geom("HIPS").id]
        torso_pos = self.data.geom_xpos[self.model.geom("torso1").id]
        neck2_pos = self.data.geom_xpos[self.model.geom("neck2").id]

        total_env_steps = self.get_latest_timestep()

        smoothness_weight = 2.5

        xmat = self.data.xmat[self.model.body("skull").id].reshape(3, 3)

        head_forward_vec = xmat[:, 0]

        global_forward = np.array([1.0, 0.0, 0.0])
        head_align = np.dot(head_forward_vec, global_forward)
        head_tilt_up = max(0.0, head_forward_vec[2])
        head_forward_reward = 100 * max(head_align, 0.0) - 5 * head_tilt_up

        skull_y = skull_pos[1]
        last_skull_y = getattr(self, "last_skull_y", skull_y)
        horizontal_delta = skull_y - last_skull_y
        self.last_skull_y = skull_y
        head_forward_reward += -abs(horizontal_delta) * 5

        skull_z = skull_pos[2]
        last_skull_z = getattr(self, "last_skull_z", skull_z)
        vertical_delta = skull_z - last_skull_z
        self.last_skull_z = skull_z
        head_forward_reward += -abs(vertical_delta)

        if total_env_steps > 10000000:
            smoothness_weight = 3

        contact_reward = self._compute_contact_reward_with_more_toes() * 7

        balance_reward = self._compute_dynamic_locomotion_reward() * 4

        balance_reward += (self._compute_stride_regularization(action) * smoothness_weight)

        self.skull_score = balance_reward

        total_reward = contact_reward + balance_reward + head_forward_reward

        if hip_pos[2] > 2.25:
            total_reward += 5

        if hip_pos[2] < 2:
            total_reward += -15

        hip_x = hip_pos[0]
        last_hip_x = getattr(self, 'last_hip_x', hip_x)
        forward_delta = hip_x - last_hip_x
        self.last_hip_x = hip_x

        if forward_delta > 0:
            total_reward += 175.0 * forward_delta
        else:
            total_reward += 25.0 * forward_delta

        if 1.5 > v > .15:
            total_reward += 75
        elif 1.5 < v < 3:
            total_reward += 150
        else:
            total_reward += -100

        if skull_pos[0] < torso_pos[0]:
            total_reward += -15

        # OPTION B: head-above-neck captured here, enforced as a HARD gate at the
        # end so no locomotion/contact reward can buy the violation back.
        head_below_neck = skull_pos[2] < neck2_pos[2]

        if torso_pos[1] > .1:
            total_reward += -15

        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = self.model.geom(c.geom1).name if c.geom1 >= 0 else "none"
            g2 = self.model.geom(c.geom2).name if c.geom2 >= 0 else "none"
            if ("tail6" in (g1, g2)) and any(x in g1 + g2 for x in ["floor"]):
                total_reward -= 5.0
            if ("HIPS" in (g1, g2)) and any(x in g1 + g2 for x in ["tibia", "femur"]):
                total_reward -= 10
            if ("_k" in (g1, g2)) and any(x in g1 + g2 for x in ["floor"]):
                total_reward -= 100

        # HARD anatomical gate: skull below neck line forfeits the whole step.
        if head_below_neck:
            total_reward = -50.0

        self.bonus += total_reward
        return total_reward

    def _is_done(self):

        hip_height = self.data.geom_xpos[self.model.geom("HIPS").id][2]

        bad_toes = ["skull", "ARMS", "HIPS", "tail6"]

        good_toes = ["metatarsalL_w","toe_3_1_L_w","toe_3_1_L_z","toe_2_1_L_z","toe_2_1_L_w",
                     "toe_4_1_L_z","toe_4_1_L_w","metatarsalR_w","toe_3_1_R_w","toe_3_1_R_x",
                     "toe_2_1_R_z","toe_2_1_R_w","toe_4_1_R_z","toe_4_1_R_w"]

        if self.current_step > 25:
            v = self.data.qvel[0]

            # Relaxed: a single low-velocity step no longer kills the episode.
            # A plant requires a brief slow-down for weight transfer; require a
            # run of consecutive low-velocity steps before terminating.
            if v < 0.05:
                self.low_velocity_steps += 1
                if self.low_velocity_steps > 5:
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

        if hip_height < 1.5:
            return True

        if self.current_step >= self.step_limit:
            return True

        return False
