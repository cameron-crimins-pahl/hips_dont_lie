# trex_env.py
import mujoco
import numpy as np
import os
import sys
import random
import glob, re

np.random.seed(42)

SUBSTEPS_PER_STEP = 10

# Smoothness/effort penalties, applied only with joint-angle (PD) actuators.
ACTION_RATE_WEIGHT = 5.0   # x sum of squared change in each joint command between steps
EFFORT_WEIGHT = 5.0        # x sum of squared joint torque as a fraction of that joint's max

# Head aiming ("gaze"), off unless TREX_GAZE=1: see gaze_settings() and TRexEnv._update_gaze().
GAZE_AIM_TOLERANCE = np.radians(10.0)   # "on target": nose within this angle left-right of the print, and of level
GAZE_NOSE_UP_WEIGHT = 50.0              # x sin(nose pitch above level), per step (the path-following reward uses 5)
GAZE_MIN_LEAD = 1.0   # m along the path: a target this close to the skull moves on early
GAZE_PAST_END = 6.0   # m ahead of the skull to look once no print is left ahead of the head

# TREX_LEGACY_FRAME=1 rebuilds the environment that policies trained before commit d872b99 (2026-09-26,
# e.g. sac-185288-fe2ec82) saw: they start from the model file's standing pose rather than one moved onto the
# trackway midline, and their inputs are in world axes rather than relative to the trackway's direction.
# Only for running or rendering those checkpoints; training uses the default.
LEGACY_FRAME = os.environ.get("TREX_LEGACY_FRAME", "0") == "1"

# Steady head pointed where the animal is going, off unless TREX_HEAD=1: see head_settings().
HEAD_AIM_WIDTH = np.radians(10.0)   # aim bonus falls to 1/e this far left-right of the look-ahead point
HEAD_WOBBLE_CAP = 8.0               # rad^2/s^2: cap on the squared head turning rate (a fall whips the head)
# training steps (all workers) over which the head terms phase in; TREX_HEAD_RAMP=16-24 (millions) moves it
HEAD_RAMP = tuple(float(x) * 1e6 for x in re.split(r"[-,:]", os.environ.get("TREX_HEAD_RAMP") or "8-16"))
HEAD_REACH_SHARE = 0.85             # print lock: aim no further from the trunk than this share of the neck's yaw range


def gaze_settings():
    """Head-aiming settings, read from the environment so a job turns them on at submit time.
    TREX_GAZE=1 aims the head term at a target footprint ahead instead of along the path: the
    reward for the nose facing the path direction (85 x cosine of the angle between the nose and a
    level line) uses the level line toward the print instead, so the nose is rewarded for turning
    left-right onto the print while staying level; tipping the nose up costs GAZE_NOSE_UP_WEIGHT x
    the sine of the angle (10x the usual penalty); a flat lock-on bonus (TREX_GAZE_BONUS, default
    40) is added while the nose is within GAZE_AIM_TOLERANCE of the print left-right and of level;
    the -40 for the skull more than 5 cm off the midline is dropped so the head can turn; the -100
    for the head below the neck is measured at the joint the head nods at, not the skull's centre
    (which a level nose puts below the neck); and the policy is told where the print is (2 extra
    observations). The rest of the reward is unchanged.
    TREX_GAZE_STEPS is how many footsteps ahead the target is (1 = the print the next foot lands
    on; default 8) and TREX_GAZE_HOLD how many footfalls each target is kept before moving on
    (default 3), which on an 18-print trackway gives prints 8, 11, 14, 17, then the last.
    Returns (on, steps, hold, bonus)."""

    on = os.environ.get("TREX_GAZE", "0") == "1"

    return (on, int(os.environ.get("TREX_GAZE_STEPS", 8)), int(os.environ.get("TREX_GAZE_HOLD", 3)),
            
            float(os.environ.get("TREX_GAZE_BONUS", 40)))


def head_settings():
    """Steady-head settings, read from the environment like gaze_settings (use one or the other).
    TREX_HEAD=1 asks for a head that is held steady and points where the animal is going, as
    walking animals do (they stabilise the head in space and turn it into a bend before the body).
    The target is the trackway midline TREX_HEAD_AHEAD m (default 4) further along the path than
    the skull; aiming the nose left-right within about HEAD_AIM_WIDTH of it earns up to
    TREX_HEAD_AIM (default 40) per step, and the head's turning rate (left-right relative to that
    target, nose up-down, and roll) costs TREX_HEAD_STEADY (default 8) x its square in rad^2/s^2.
    The 85 x cosine nose-along-the-path term turns from the path direction at the skull to the
    target too, and the policy is told where the target is (2 extra observations). The rest of the
    reward is unchanged, including the -40 for the skull more than 5 cm off the midline.
    These head terms phase in linearly over HEAD_RAMP training steps (default 8M -> 16M; TREX_HEAD_RAMP
    moves it), so the policy learns to walk on exactly the usual reward first; evaluation and videos
    always use them in full.
    TREX_HEAD_PRINT=N (default 0 = off) locks the head onto a footprint instead: the print N
    ahead of the one the foot last landed on (4: foot on print 1 -> print 5), held until the next
    footfall and then moved on one print (see _update_gaze). The policy is told where that print is.
    The aim is limited to what the neck can reach: no more than HEAD_REACH_SHARE of its yaw range
    either side of the trunk (torso1), so in tight bends the head is rewarded for turning as far
    toward the print as it can. The turning-rate cost uses the head's left-right angle to the path
    rather than to the print, so the jump to the next print at each footfall costs nothing.
    Returns (on, ahead, aim, steady, prints)."""
    on = os.environ.get("TREX_HEAD", "0") == "1"
    return (on, float(os.environ.get("TREX_HEAD_AHEAD", 4)), float(os.environ.get("TREX_HEAD_AIM", 40)),
            float(os.environ.get("TREX_HEAD_STEADY", 8)), int(os.environ.get("TREX_HEAD_PRINT", 0)))


def uses_position_control(model):
    return bool(np.any(model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE))


class TrackPath:
    """Centreline of the target trackway, used to measure progress, direction and sideways drift
    along the path instead of along the world x axis.

    The line passes through the midline point beside every print: the four fossil prints are
    projected onto their own straight fit line, and each later print is moved sideways toward the
    other foot by the half-gauge that makes the midline smoothest (footprint1 is a left foot;
    sides alternate). A smooth curve (centripetal Catmull-Rom) runs through those points and
    continues straight for `extend` metres past both ends. Arc length s is zero level with the
    world origin, so on the straight start s is about x.
    """

    N_FOSSIL = 4

    def __init__(self, prints_xy, extend=10.0, spacing=0.15):
        P = np.asarray(prints_xy, dtype=float)[:, :2]
        F = P[:self.N_FOSSIL]
        d0 = (F[2] - F[0]) + (F[3] - F[1])  # left and right strides, so the gauge doesn't tilt it
        d0 /= np.linalg.norm(d0)
        base = F.mean(0)
        fossil = base + np.outer((F - base) @ d0, d0)

        Q = P[self.N_FOSSIL:]
        idx = np.arange(self.N_FOSSIL, len(P))
        d = P[np.minimum(idx + 1, len(P) - 1)] - P[idx - 1]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        side = np.where(idx % 2 == 0, 1.0, -1.0)  # +1 = left foot
        w = side[:, None] * np.stack([-d[:, 1], d[:, 0]], axis=1)  # toward that foot's side
        d2 = lambda X: X[:-2] - 2 * X[1:-1] + X[2:]
        half_gauge = float(np.sum(d2(Q) * d2(w)) / np.sum(d2(w) ** 2))
        centres = np.vstack([fossil, Q - half_gauge * w])
        d1 = centres[-1] - centres[-2]
        d1 /= np.linalg.norm(d1)
        knots = np.vstack([centres[0] - extend * d0, centres, centres[-1] + extend * d1])

        self.points = self._catmull_rom(knots, spacing)
        self.half_gauge = half_gauge
        self.seg = np.diff(self.points, axis=0)
        self.seg_len = np.linalg.norm(self.seg, axis=1)
        # direction at each vertex (average of the segments either side), so heading varies
        # continuously along the line rather than jumping between segments
        u = self.seg / self.seg_len[:, None]
        v = np.vstack([u[:1], u[:-1] + u[1:], u[-1:]])
        self.vertex_heading = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.s -= self.project(np.zeros(2))[0]

    @staticmethod
    def _catmull_rom(knots, spacing):
        """Centripetal Catmull-Rom spline through knots, sampled about every `spacing` metres."""
        K = np.vstack([2 * knots[0] - knots[1], knots, 2 * knots[-1] - knots[-2]])
        out = []
        for i in range(1, len(K) - 2):
            p = K[i - 1:i + 3]
            t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** 0.5)])
            for u in np.linspace(t[1], t[2], max(2, int(np.ceil(np.linalg.norm(p[2] - p[1]) / spacing))),
                                 endpoint=False):
                A = [((t[j + 1] - u) * p[j] + (u - t[j]) * p[j + 1]) / (t[j + 1] - t[j]) for j in range(3)]
                B = [((t[j + 2] - u) * A[j] + (u - t[j]) * A[j + 1]) / (t[j + 2] - t[j]) for j in range(2)]
                out.append(((t[2] - u) * B[0] + (u - t[1]) * B[1]) / (t[2] - t[1]))
        out.append(knots[-1])
        return np.array(out)

    def project(self, xy):
        """Arc length, heading (radians, CCW from +x) and signed sideways offset (+ = left of the
        direction of travel) of the nearest centreline point. xy: one point or an (N, 2+) array."""
        p = np.asarray(xy, dtype=float)
        single = p.ndim == 1
        p = np.atleast_2d(p)[:, :2]
        rel = p[:, None, :] - self.points[None, :-1, :]
        t = np.clip(np.einsum("nmk,mk->nm", rel, self.seg) / self.seg_len ** 2, 0.0, 1.0)
        off = rel - t[..., None] * self.seg
        k = np.argmin(np.einsum("nmk,nmk->nm", off, off), axis=1)
        n = np.arange(len(p))
        tk = t[n, k]
        s = self.s[k] + tk * self.seg_len[k]
        h = self.vertex_heading[k] + tk * (self.vertex_heading[k + 1] - self.vertex_heading[k])
        normal = np.stack([-self.seg[k, 1], self.seg[k, 0]], axis=1) / self.seg_len[k, None]
        lateral = np.einsum("nk,nk->n", off[n, k], normal)
        return (s[0], h[0], lateral[0]) if single else (s, h, lateral)

    def point_at(self, s):
        """Centreline point (x, y) at arc length s."""
        return np.array([np.interp(s, self.s, self.points[:, 0]), np.interp(s, self.s, self.points[:, 1])])


class TRexEnv:
    def __init__(self, xml_path, render_mode=None):
        self.substep_hook = None  # video-only: called as hook(k) after substep k of each step

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.xml_path = xml_path

        self.position_control = uses_position_control(self.model)
        if self.position_control:
            m = self.model
            self.pd_ids = np.flatnonzero(m.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
            self.pd_lo = m.actuator_ctrlrange[self.pd_ids, 0].copy()
            self.pd_hi = m.actuator_ctrlrange[self.pd_ids, 1].copy()
            q0 = m.qpos0[m.jnt_qposadr[m.actuator_trnid[self.pd_ids, 0]]]
            self.pd_ref = np.clip(q0, self.pd_lo, self.pd_hi)
            self.pd_max_force = m.actuator_forcerange[self.pd_ids, 1].copy()

        scratch = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, scratch)
        prints = scratch.geom_xpos[[self.model.geom(f"footprint{i}").id for i in range(1, 19)]]
        self.track = TrackPath(prints)

        self.gaze, self.gaze_steps, self.gaze_hold, self.gaze_bonus = gaze_settings()
        self.prints_xy = prints[:, :2].copy()
        self.print_s = self.track.project(prints)[0]  # arc length of each footprint along the trackway
        self.gaze_point, self.gaze_s, self.gaze_print, self._gaze_set_at = None, 0.0, -1, None
        self.gaze_on_target, self.gaze_miss, self.gaze_pitch = False, np.pi, 0.0
        self.head, self.head_ahead, self.head_aim, self.head_steady, self.head_prints = head_settings()
        assert not (self.gaze and self.head), "set TREX_GAZE or TREX_HEAD, not both"
        if self.head and self.head_prints:  # print lock: the gaze target machinery, one footfall per target
            self.gaze_steps, self.gaze_hold = self.head_prints, 1
        neck_yaw = [self.model.joint(j).id for j in ("neck3_joint1", "neck2_joint1", "neck1_joint1", "skull_joint1")]
        self.head_reach = HEAD_REACH_SHARE * float(np.abs(self.model.jnt_range[neck_yaw]).min(axis=1).sum())
        self.training_step = None  # set by the training callback (HEAD_RAMP); None = not training
        self._head_prev = None     # last step's head angles, for its turning rate
        self.head_miss, self.head_wobble, self.head_pitch = 0.0, 0.0, 0.0
        # the head nods at this joint; with gaze on, the head-below-neck check uses its height (see reward)
        self._head_joint = self.model.joint("skull_joint2").id

        # Start centred on the trackway and facing along it. The fossil prints' midline doesn't pass
        # through the model's origin, and the sideways-offset penalties are measured from that midline.
        assert self.model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
        hip_id = self.model.geom("HIPS").id
        _, heading, _ = self.track.project(scratch.geom_xpos[hip_id])
        root_quat = np.empty(4)
        mujoco.mju_mulQuat(root_quat, np.array([np.cos(heading / 2), 0.0, 0.0, np.sin(heading / 2)]), scratch.qpos[3:7])
        scratch.qpos[3:7] = root_quat
        mujoco.mj_kinematics(self.model, scratch)
        _, heading, offset = self.track.project(scratch.geom_xpos[hip_id])
        scratch.qpos[0:2] -= offset * np.array([-np.sin(heading), np.cos(heading)])
        self.spawn_qpos = scratch.qpos.copy()
        if LEGACY_FRAME:
            self.spawn_qpos = self.model.qpos0.copy()

        self.prev_action = np.zeros(self.model.nu)
        self.action_before = np.zeros(self.model.nu)

        self.step_limit = 1000
        self.current_step = 0
        self.render_mode = render_mode
        self.viewer = None
        self.dist_to_footprint = 0
        self.footprint_score = 0
        self.low_velocity_steps = 0
        self.prev_swing_xy = None
        self.footprint_contact_start = {}
        self.footprint_dwell_history = {}
        self.metatarsal_peak = {"Left": 0.0, "Right": 0.0}
        self.last_this_peak = 0
        self.last_other_peak = 0
        self.last_completed_peak = {"Left": None, "Right": None} 

        self.last_fold_target_side = ""
        self.last_fold_stance_side = ""

        self.eval_mode = False
        self.rsi_prob = 0.5
        self.rsi_min_index = 3
        self.snapshot_pool = []
        self.snapshot_pool_max = 3000
        self._prev_index = 0
        self.last_plant_step = 0
        self.stride_intervals = []
        self.step_error = {"Left": None, "Right": None}
        self.last_plant_index = -1
        self.v_filt = 0.0
        self.last_fold_asym =0
        self.last_fold_penalty=0

        self.total_env_steps = 0
        self.early_training_cutoff = 3_000_000

        self._get_obs()
        self.observation_size = self.observation.shape[0]
        self.action_size = self.model.nu
        self.last_hip_s = 0.0
        self.last_skull_off = 0.0
        self.last_torso1_off = 0.0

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
        if not hasattr(self, "last_hip_s"):
            self.last_hip_s = 0
        if not hasattr(self, "index"):
            self.index = 0
        if not hasattr(self, "last_skull_off"):
            self.last_skull_off = 0.0
        if not hasattr(self, "last_skull_z"):
            self.last_skull_z = 0.0

        if not hasattr(self, "footprints"):
            self.footprints = [
                (self.data.geom_xpos[self.model.geom(f"footprint{i}").id],
                 "Left" if i % 2 == 1 else "Right")
                for i in range(1, 19)
            ]

        target_pos, target_side = self.footprints[self.index]

        heelL = self.data.geom_xpos[self.data.geom("toe_3_1_L_z").id]
        heelR = self.data.geom_xpos[self.data.geom("toe_3_1_R_x").id]

        active_foot_pos = heelL if target_side == "Left" else heelR
        foot_to_target = target_pos - active_foot_pos

        next_idx = min(self.index + 1, len(self.footprints) - 1)
        next_target_pos, _ = self.footprints[next_idx]
        hip_pos = self.data.geom_xpos[self.model.geom("HIPS").id]
        hip_to_next_target = next_target_pos - hip_pos

        # Express everything that depends on which way the world faces relative to the trackway's
        # direction at the hips, so every stretch of a curving path looks like the straight start.
        # qpos[:4] is the root orientation and qvel[:2] its horizontal velocity; the root's angular
        # velocity (qvel[3:6]) is already in the body frame.
        _, heading, _ = self.track.project(hip_pos)
        if LEGACY_FRAME:
            heading = 0.0  # world axes (see LEGACY_FRAME)
        c, s = np.cos(heading), np.sin(heading)
        to_path = np.array([[c, s], [-s, c]])
        root_quat = np.empty(4)
        mujoco.mju_mulQuat(root_quat, np.array([np.cos(heading / 2), 0.0, 0.0, -np.sin(heading / 2)]), qpos[:4])
        qpos[:4] = root_quat
        qvel[:2] = to_path @ qvel[:2]
        foot_to_target[:2] = to_path @ foot_to_target[:2]
        hip_to_next_target[:2] = to_path @ hip_to_next_target[:2]

        parts = [
            qpos,
            qvel,
            foot_to_target,
            hip_to_next_target,
            [phase],
            [self.data.qpos[2]],
        ]
        if self.position_control:
            parts.append(self.prev_action)
        if self.gaze:
            # where the target print is, seen from the skull (see _update_gaze)
            self._update_gaze()
            skull = self.data.geom_xpos[self.model.geom("skull").id]
            parts.append(to_path @ (self.gaze_point - skull[:2]))
        if self.head:
            # where the look-ahead point (or locked-on print) is, seen from the skull (see head_settings)
            if self.head_prints:
                self._update_gaze()
            skull = self.data.geom_xpos[self.model.geom("skull").id]
            parts.append(to_path @ (self.head_look_point(skull) - skull[:2]))
        self.observation = np.concatenate(parts)

        return np.nan_to_num(self.observation, 0.0)

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.spawn_qpos
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[:] = 0.0
        self.prev_action = np.zeros(self.model.nu)
        self.action_before = np.zeros(self.model.nu)
        self.current_step = 0
        self.last_step_side = None
        self.last_foot_positions = {"Left": None, "Right": None}
        self.index = 0
        self.chain_score = 0.0
        self.dist_to_footprint = 0
        self.last_skull_z = 0.0
        self.foot = "Left"
        self.steppe = "footprint1"
        self.low_velocity_steps = 0
        self.foot_contact_ticker = {}
        self.footprint_dwell_history = {}

        self.last_this_peak = 0
        self.last_other_peak = 0
        self.last_completed_peak = {"Left": None, "Right": None} 

        self.last_fold_target_side = ""
        self.last_fold_stance_side = ""

        self.step_error = {"Left": None, "Right": None}
        self.last_plant_index = -1
        self.prev_swing_xy = None
        self.metatarsal_peak = {"Left": 0.0, "Right": 0.0}
        self.last_fold_penalty =0
        self.last_fold_asym=0

        self.last_plant_step = 0
        self.stride_intervals = []
        self.v_filt = 0.0

        if hasattr(self, "last_completed_dwell"):
            del self.last_completed_dwell

        if hasattr(self, "last_footprint_dwell"):
            del self.last_footprint_dwell

        if (not self.eval_mode) and self.snapshot_pool and random.random() < self.rsi_prob:
            snap = random.choice(self.snapshot_pool)
            self.data.qpos[:] = snap["qpos"]
            self.data.qvel[:] = snap["qvel"]
            mujoco.mj_forward(self.model, self.data)
            self.index = snap["index"]
            self.foot = snap["foot"]
            self.steppe = f"footprint{snap['index']+1}"
            print(f"INJECT at index {self.index}", flush=True)
            skull = self.data.geom_xpos[self.model.geom("skull").id]
            self.last_skull_z = skull[2]
            if hasattr(self, "last_action"):
                del self.last_action

        # start the step-to-step trackers from where the body actually is along the trackway
        s, _, lateral = self.track.project(np.array([
            self.data.geom_xpos[self.model.geom(g).id] for g in ("HIPS", "skull", "torso1")]))
        self.last_hip_s = s[0]
        self.last_skull_off = lateral[1]
        self.last_torso1_off = lateral[2]

        self._prev_index = self.index
        self._gaze_set_at = None  # choose a fresh target for this start
        self._head_prev = None    # no turning rate on the first step

        return self._get_obs()

    def _update_gaze(self):
        """Choose the print the nose should point at (see gaze_settings): the footprint gaze_steps
        footsteps ahead, i.e. gaze_steps - 1 prints beyond the current target. It is kept while the
        animal takes gaze_hold steps and then moves on, like people fixating footholds ahead on
        rough ground (Matthis et al. 2018). A target within GAZE_MIN_LEAD of the skull moves on
        early; once no print is left ahead of the head, the target is GAZE_PAST_END along the path."""
        skull_s = self.track.project(self.data.geom_xpos[self.model.geom("skull").id])[0]
        if (self._gaze_set_at is not None and self.index - self._gaze_set_at < self.gaze_hold
                and self.gaze_s >= skull_s + GAZE_MIN_LEAD):
            return
        first = min(self.index + self.gaze_steps - 1, len(self.print_s) - 1)
        ahead = [i for i in range(first, len(self.print_s)) if self.print_s[i] >= skull_s + GAZE_MIN_LEAD]
        if ahead:
            self.gaze_print = ahead[0]
            self.gaze_point, self.gaze_s = self.prints_xy[ahead[0]], float(self.print_s[ahead[0]])
        else:
            self.gaze_print = -1
            self.gaze_s = skull_s + GAZE_PAST_END
            self.gaze_point = self.track.point_at(self.gaze_s)
        self._gaze_set_at = self.index

    def gaze_aim(self, skull_pos):
        """Level unit vector from the skull toward the target print: where the nose should point,
        turned left-right onto the print and held level (see gaze_settings)."""
        to_print = self.gaze_point - skull_pos[:2]
        return np.array([*to_print / (np.linalg.norm(to_print) + 1e-6), 0.0])

    def head_look_point(self, skull_pos):
        """Where the nose should point (TREX_HEAD=1): the trackway midline point head_ahead m further
        along the path than the skull, or with TREX_HEAD_PRINT the locked-on print."""
        if self.head_prints:
            return self.gaze_point
        return self.track.point_at(self.track.project(skull_pos)[0] + self.head_ahead)

    def head_ramp(self):
        """Weight of the TREX_HEAD terms: 0 -> 1 over HEAD_RAMP training steps, 1 outside training."""
        if self.eval_mode or self.training_step is None:
            return 1.0
        a, b = HEAD_RAMP
        return float(np.clip((self.training_step - a) / (b - a), 0.0, 1.0))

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

    def path_speed(self):
        """Horizontal speed of the root along the trackway's direction at the hips (m/s)."""
        _, heading, _ = self.track.project(self.data.geom_xpos[self.model.geom("HIPS").id])
        return float(self.data.qvel[0] * np.cos(heading) + self.data.qvel[1] * np.sin(heading))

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

    def _action_to_ctrl(self, action):
        if not self.position_control:
            return action
        # Action 0 = reference standing pose; +1 / -1 = the joint's upper / lower limit.
        ctrl = np.array(action, dtype=float, copy=True)
        a = ctrl[self.pd_ids]
        ctrl[self.pd_ids] = np.where(a >= 0, self.pd_ref + a * (self.pd_hi - self.pd_ref),
                                     self.pd_ref + a * (self.pd_ref - self.pd_lo))
        return ctrl

    def step(self, action):
        self.action_before = self.prev_action
        self.prev_action = np.array(action, dtype=float, copy=True)
        self.data.ctrl[:] = self._action_to_ctrl(action)
        for k in range(SUBSTEPS_PER_STEP):
            mujoco.mj_step(self.model, self.data)
            if self.substep_hook is not None:
                self.substep_hook(k + 1)
            if self._is_unstable():
                return self._get_obs(), -10.0, True, {}

        obs = self._get_obs()

        for i, (_, side) in enumerate(self.footprints):
            print_name = f"footprint{i+1}"
            on_print_now = self._foot_on_print(side, print_name)
            was_on_print = self.foot_contact_ticker.get(print_name, 0.0) > 0

            if on_print_now:
                self.foot_contact_ticker[print_name] = \
                    self.foot_contact_ticker.get(print_name, 0.0) + self.dt * 10
            elif was_on_print:
                self.last_footprint_dwell = self.foot_contact_ticker[print_name]
                self.last_footprint_dwell_name = print_name
                self.footprint_dwell_history[print_name] = self.foot_contact_ticker[print_name]
                self.foot_contact_ticker[print_name] = 0.0

        reward = self._compute_reward(action)
        self.current_step += 1
        self.total_env_steps += 1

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
            (self.data.geom_xpos[self.model.geom(f"footprint{i}").id],
             "Left" if i % 2 == 1 else "Right")
            for i in range(1, 19)
        ]
        footprint_names = [f"footprint{i}" for i in range(1, 19)]

        heelL = self.data.geom_xpos[self.data.geom("toe_3_1_L_z").id]
        heelR = self.data.geom_xpos[self.data.geom("toe_3_1_R_x").id]
        target_pos, target_side = footprints[self.index]
        self.steppe = footprint_names[self.index]

        swing_pos = heelL if target_side == "Left" else heelR
        stance_pos = heelR if target_side == "Left" else heelL
        stance_side = "Right" if target_side == "Left" else "Left"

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

        stance_vel = (stance_pos - getattr(self, "prev_stance_pos", stance_pos)) / dt
        self.prev_stance_pos = np.copy(stance_pos)
        stance_speed = np.linalg.norm(stance_vel)
        reward -= 0.5 * stance_speed

        contact_count = 0
        toe_names = self.left_toe_names if target_side == "Left" else self.right_toe_names
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1_name = self.data.geom(c.geom1).name
            g2_name = self.data.geom(c.geom2).name
            is_toe = (g1_name in toe_names and c.geom2 == current_fp_id)
            is_fp = (c.geom1 == current_fp_id and g2_name in toe_names)
            if is_toe or is_fp:
                contact_count += 1


        stance_foot_names = self.left_toe_names if stance_side == "Left" else self.right_toe_names
        stance_in_contact = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1_name = self.data.geom(c.geom1).name
            g2_name = self.data.geom(c.geom2).name
            if (g1_name in stance_foot_names and (g2_name == "floor" or "footprint" in g2_name)) or \
            (g2_name in stance_foot_names and (g1_name == "floor" or "footprint" in g1_name)):
                stance_in_contact = True
                break

        if not stance_in_contact:
            reward -= 5.0


        contact_detected = contact_count > 0

        if contact_detected:
            hit = self.index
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
            self.stride_intervals.append(interval)

            this_peak = self.metatarsal_peak[target_side]
            other_peak = self.last_completed_peak[stance_side]

            self.last_this_peak = this_peak
            self.last_other_peak = other_peak

            self.last_fold_target_side = target_side
            self.last_fold_stance_side = stance_side

            self.last_completed_peak[target_side] = this_peak
            self.metatarsal_peak[target_side] = 0.0


            swing_xy = swing_pos[:2]

            # Step-length symmetry: compare this step with the other foot's step just before it.
            # Each step is measured against the spacing of its target prints, which varies along a
            # curving trackway, so landing exactly on every print is never penalised.
            # (A foot resting on the final print re-triggers contact each step; count it once.)
            if self.prev_swing_xy is not None and hit > 0 and hit != self.last_plant_index:
                target_step = np.linalg.norm(target_pos[:2] - footprints[hit - 1][0][:2])
                self.step_error[target_side] = np.linalg.norm(swing_xy - self.prev_swing_xy) - target_step

                other = "Right" if target_side == "Left" else "Left"
                if self.step_error[other] is not None and self.total_env_steps > self.early_training_cutoff:
                    reward -= 3.0 * abs(self.step_error[target_side] - self.step_error[other])

            self.prev_swing_xy = np.copy(swing_xy)
            self.last_plant_index = hit

            if self.index > 1 and self.stride_intervals and self.total_env_steps > self.early_training_cutoff:
                reward -= 4 * abs(interval - 20)

            if hasattr(self, "last_footprint_dwell") and self.last_footprint_dwell_name == self.steppe:
                completed_dwell = self.last_footprint_dwell

                if self.total_env_steps > self.early_training_cutoff:
                    TARGET_DWELL = 0.6
                    TOLERANCE = 0.25
                    dwell_reward = np.exp(-((completed_dwell - TARGET_DWELL) ** 2) / (2 * TOLERANCE ** 2))
                    reward += 10.0 * dwell_reward

                    if hasattr(self, "last_completed_dwell"):
                        dwell_jump = abs(completed_dwell - self.last_completed_dwell)
                        reward -= 5.0 * dwell_jump
                else:
                    # small, unconditional dwell reward — encourages any planting at all
                    reward += 3.0

                self.last_completed_dwell = completed_dwell
                del self.last_footprint_dwell

            self.foot = "Right" if target_side == "Left" else "Left"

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

        return float(velocity_reward + lead_reward)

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

        tail6 = self.data.geom_xpos[self.model.geom("tail6").id]
        skull_pos = self.data.geom_xpos[self.model.geom("skull").id]

        hip_pos = self.data.geom_xpos[self.model.geom("HIPS").id]
        torso_pos = self.data.geom_xpos[self.model.geom("torso1").id]
        neck2_pos = self.data.geom_xpos[self.model.geom("neck2").id]

        torso3_pos = self.data.geom_xpos[self.model.geom("torso3").id]
        tail1_pos = self.data.geom_xpos[self.model.geom("tail1").id]
        torso2_pos = self.data.xpos[self.model.body("torso2").id]

        # Progress, facing and sideways drift are measured along the trackway's centreline, not the
        # world axes, so the same terms apply on the straight start and around the bend:
        # s = distance along the path, off = sideways offset from it, dir = path direction there.
        s, heading, off = self.track.project(np.array([hip_pos, skull_pos, torso_pos, torso3_pos, torso2_pos]))
        hip_s, skull_s, torso1_s = s[:3]
        skull_off, torso1_off, torso3_off = off[1:4]
        hip_dir, skull_dir, torso2_dir = (np.array([np.cos(h), np.sin(h), 0.0]) for h in heading[[0, 1, 4]])
        v = float(self.data.qvel[:3] @ hip_dir)  # speed along the path

        # fore_offset = abs(torso3_pos[1] - hip_pos[1])
        # aft_offset = abs(torso3_pos[1] - hip_pos[1])

        xmat = self.data.xmat[self.model.body("skull").id].reshape(3, 3)
        head_forward_vec = xmat[:, 0]
        head_align = np.dot(head_forward_vec, skull_dir)
        head_tilt_up = max(0.0, head_forward_vec[2])
        head_forward_reward = 85 * max(head_align, 0.0) - 5 * head_tilt_up
        if self.gaze:  # face the target print, nose level, instead of along the path (see gaze_settings)
            aim = self.gaze_aim(skull_pos)
            yaw_miss = np.arctan2(head_forward_vec[1], head_forward_vec[0]) - np.arctan2(aim[1], aim[0])
            self.gaze_miss = abs(np.arctan2(np.sin(yaw_miss), np.cos(yaw_miss)))       # left-right error
            self.gaze_pitch = np.arcsin(np.clip(head_forward_vec[2], -1.0, 1.0))      # + = nose up
            self.gaze_on_target = self.gaze_miss < GAZE_AIM_TOLERANCE and abs(self.gaze_pitch) < GAZE_AIM_TOLERANCE
            head_forward_reward = 85 * max(head_forward_vec @ aim, 0.0) - GAZE_NOSE_UP_WEIGHT * head_tilt_up
        if self.head:  # steady head pointed at the trackway ahead (see head_settings)
            ramp = self.head_ramp()
            look = self.head_look_point(skull_pos) - skull_pos[:2]
            look_heading = np.arctan2(look[1], look[0])
            if self.head_prints:  # no further from the trunk than the neck can reach
                trunk = self.data.xmat[self.model.body("torso1").id].reshape(3, 3)[:, 0]
                trunk_heading = np.arctan2(trunk[1], trunk[0])
                off_trunk = np.arctan2(np.sin(look_heading - trunk_heading), np.cos(look_heading - trunk_heading))
                look_heading = trunk_heading + np.clip(off_trunk, -self.head_reach, self.head_reach)
            lead = np.arctan2(np.sin(look_heading - heading[1]), np.cos(look_heading - heading[1]))
            along = heading[1] + ramp * lead  # the nose-along-the-path term turns from the path to the target
            head_align = head_forward_vec @ np.array([np.cos(along), np.sin(along), 0.0])
            head_forward_reward = 85 * max(head_align, 0.0) - 5 * head_tilt_up
            miss = np.arctan2(head_forward_vec[1], head_forward_vec[0]) - look_heading
            miss = np.arctan2(np.sin(miss), np.cos(miss))                                   # + = nose left of target
            yaw = miss if not self.head_prints else miss + lead  # print lock: left-right angle to the path
            angles = np.array([yaw, np.arcsin(np.clip(head_forward_vec[2], -1.0, 1.0)),     # pitch, + = nose up
                               np.arctan2(xmat[2, 1], xmat[2, 2])])                         # roll
            rates = np.zeros(3)
            if self._head_prev is not None:
                d = angles - self._head_prev
                rates = np.arctan2(np.sin(d), np.cos(d)) / (SUBSTEPS_PER_STEP * self.model.opt.timestep)
            self._head_prev = angles
            self.head_miss, self.head_pitch, self.head_wobble = abs(miss), angles[1], float(np.sqrt(rates @ rates))
            head_forward_reward += ramp * (self.head_aim * np.exp(-(miss / HEAD_AIM_WIDTH) ** 2)
                                           - self.head_steady * min(float(rates @ rates), HEAD_WOBBLE_CAP))

        # if self.total_env_steps > self.early_training_cutoff:
        hip_xmat = self.data.xmat[self.model.body("torso2").id].reshape(3, 3)
        hip_forward_vec = hip_xmat[:, 0]
        hip_align = np.dot(hip_forward_vec, torso2_dir)
        hip_tilt_up = max(0.0, hip_forward_vec[2])

        moving_forward = max(0.0, v) / 3.0
        head_forward_reward += moving_forward * (100 * max(hip_align, 0.0) - 5 * hip_tilt_up)

        smoothness_weight = 2.5

        last_skull_off = getattr(self, "last_skull_off", skull_off)
        horizontal_delta = skull_off - last_skull_off
        self.last_skull_off = skull_off
        head_forward_reward += -abs(horizontal_delta) * 5

        skull_z = skull_pos[2]
        last_skull_z = getattr(self, "last_skull_z", skull_z)
        vertical_delta = skull_z - last_skull_z
        self.last_skull_z = skull_z
        head_forward_reward += -abs(vertical_delta)

        last_torso1_off = getattr(self, "last_torso1_off", torso1_off)
        t1_horizontal_delta = torso1_off - last_torso1_off
        self.last_torso1_off = torso1_off

        metatarsalL_angle = self.data.qpos[self.model.joint("metatarsalL_joint").qposadr[0]]
        metatarsalR_angle = self.data.qpos[self.model.joint("metatarsalR_joint").qposadr[0]]

        if not hasattr(self, "metatarsal_peak"):
            self.metatarsal_peak = {"Left": 0.0, "Right": 0.0}

        if self.footprints[self.index][1] == "Left":

            self.metatarsal_peak["Left"] = min(self.metatarsal_peak["Left"], metatarsalL_angle)

        else:

            self.metatarsal_peak["Right"] = min(self.metatarsal_peak["Right"], metatarsalR_angle)

        contact_reward = self._compute_contact_reward_with_more_toes() * 8
        balance_reward = self._compute_dynamic_locomotion_reward() * 4
        balance_reward += (self._compute_stride_regularization(action) * smoothness_weight)

        total_reward = contact_reward + balance_reward + head_forward_reward

        if self.gaze and self.gaze_on_target:  # flat lock-on bonus (see gaze_settings)
            total_reward += self.gaze_bonus

        # Head below the neck. The skull's centre sits 0.55 m in front of the joint it nods at, so it
        # drops below neck2 whenever the nose is level, and tipping the nose up is the cheapest way out.
        # With gaze on, where the nose must stay level, the joint's height is checked instead, so only a
        # drooping neck counts.
        head_z = self.data.xanchor[self._head_joint][2] if self.gaze else skull_pos[2]
        if head_z < neck2_pos[2]:
            total_reward += -100

        if abs(skull_off) >.05:  # skull more than 5 cm off the trackway midline (applies with gaze on too)
            total_reward += -40

        last_hip_s = getattr(self, 'last_hip_s', hip_s)
        forward_delta = hip_s - last_hip_s
        self.last_hip_s = hip_s

        if forward_delta > 0:
            total_reward += 175.0 * forward_delta

        else:
            
            total_reward += 25.0 * forward_delta

        self.skull_score = forward_delta

        if 1 > v > 0:
            total_reward += 75
        elif 1 < v < 3:
            total_reward += 150
        else:
            total_reward += -10

        if skull_s < torso1_s:
            total_reward += -95

        if torso_pos[2] < hip_pos[2]:
            total_reward += -45

        if abs(torso1_off) > .1:
            total_reward += -50

        if abs(torso3_off) > .05:
            total_reward += -100

        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = self.model.geom(c.geom1).name if c.geom1 >= 0 else "none"
            g2 = self.model.geom(c.geom2).name if c.geom2 >= 0 else "none"

            if ("_k" in (g1, g2)) and any(x in g1 + g2 for x in ["floor"]):
                total_reward -= 100

            if ("tail6" in (g1, g2)) and any(x in g1 + g2 for x in ["floor"]):

                total_reward -= 500 if self.total_env_steps > self.early_training_cutoff else 25

        if self.position_control:
            a = np.asarray(action, dtype=float)[self.pd_ids]
            total_reward -= ACTION_RATE_WEIGHT * np.sum((a - self.action_before[self.pd_ids]) ** 2)
            effort = self.data.actuator_force[self.pd_ids] / self.pd_max_force
            total_reward -= EFFORT_WEIGHT * np.sum(effort ** 2)

        self.bonus += total_reward
        return total_reward

    def _is_done(self):

        hip_height = self.data.geom_xpos[self.model.geom("HIPS").id][2]

        bad_toes = ["skull", "ARMS", "HIPS"]

        good_toes = ["metatarsalL_w", "toe_3_1_L_w", "toe_3_1_L_z", "toe_2_1_L_z", "toe_2_1_L_w",
                     "toe_4_1_L_z", "toe_4_1_L_w", "metatarsalR_w", "toe_3_1_R_w", "toe_3_1_R_x",
                     "toe_2_1_R_z", "toe_2_1_R_w", "toe_4_1_R_z", "toe_4_1_R_w"]

        if self.current_step > 70:

            for i in range(self.data.ncon):

                contact = self.data.contact[i]

                geom1_name = self.model.geom(contact.geom1).name if contact.geom1 >= 0 else "none"

                geom2_name = self.model.geom(contact.geom2).name if contact.geom2 >= 0 else "none"

                if geom1_name in ["tail6"] and geom2_name == "floor":
                    return True

                if geom2_name in ["tail6"] and geom1_name == "floor":
                    return True

            v = self.path_speed()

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