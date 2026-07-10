# viz_extras.py
# ──────────────────────────────────────────────────────────────────────────────
# Presentation-video enhancements for the T. rex locomotion sim.
#
#   1. Ground-reaction-force arrows + contact points   (vis flags / scaling)
#   2. CoM trajectory ribbon + ground-projected balance dot   (3D scene geoms)
#   3. Trackway registration coloring (prints light up as the right foot lands)
#   4. Froude number + WALK/RUN verdict   (2D overlay, top-right)
#   5. Footfall chronogram / gait diagram   (2D overlay, bottom)
#
# All per-episode state (CoM trail, gait history, original print colors) is
# stashed lazily on the raw TRexEnv instance, so the training recorder and the
# multi-camera exporter share it without any edits to trex_env.py.
#
# Colors follow the SAME channel convention as add_height_overlay (tuples are
# written onto the RGB frame, then RGB2BGR'd on save). Green is channel-safe;
# if a red/orange looks swapped in the final file, flip the tuple.
# ──────────────────────────────────────────────────────────────────────────────

from collections import deque
import numpy as np
import cv2
import mujoco

G = 9.81
TRAIL_LEN = 80      # CoM ribbon length, in render frames (~2.7 s @ 30 fps)
FR_RUN = 0.5        # Froude number at the walk -> run transition (Alexander)


# ── lazy per-env helpers ──────────────────────────────────────────────────────
def _foot_geoms(env):
    """Cache the left/right foot geom name sets on the env (matches toe naming)."""
    if not hasattr(env, "_lr_foot_geoms"):
        names = [env.model.geom(i).name for i in range(env.model.ngeom)]
        L = {n for n in names if ("toe" in n or "metatarsal" in n) and "L_" in n}
        R = {n for n in names if ("toe" in n or "metatarsal" in n) and "R_" in n}
        env._lr_foot_geoms = (L, R)
    return env._lr_foot_geoms


def _is_ground(name):
    return name == "floor" or name.startswith("footprint")


def foot_stance(env):
    """(left_down, right_down): is each foot touching the floor or any print."""
    Lg, Rg = _foot_geoms(env)
    ld = rd = False
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        g1 = env.model.geom(c.geom1).name if c.geom1 >= 0 else ""
        g2 = env.model.geom(c.geom2).name if c.geom2 >= 0 else ""
        if (g1 in Lg and _is_ground(g2)) or (g2 in Lg and _is_ground(g1)):
            ld = True
        if (g1 in Rg and _is_ground(g2)) or (g2 in Rg and _is_ground(g1)):
            rd = True
    return ld, rd


def _foot_on_print(env, side, print_name):
    """Is the assigned foot for `side` currently on this specific print geom."""
    Lg, Rg = _foot_geoms(env)
    foot = Lg if side == "Left" else Rg
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        g1 = env.model.geom(c.geom1).name if c.geom1 >= 0 else ""
        g2 = env.model.geom(c.geom2).name if c.geom2 >= 0 else ""
        if (g1 in foot and g2 == print_name) or (g2 in foot and g1 == print_name):
            return True
    return False


def clear_trails(env):
    """Call from wrapper.reset() so the ribbon/chronogram/Froude EMA restart."""
    for a in ("_com_trail", "_gait_hist", "_fr_ema"):
        if hasattr(env, a):
            delattr(env, a)


# ── one-time model / renderer setup ───────────────────────────────────────────
def tune_force_scale(model, force_map=1.0e-4, force_width=0.06):
    """
    GRF arrow scaling for a multi-tonne animal.
    Arrow length is roughly force_magnitude * force_map, so:
      arrows too LONG  -> lower  force_map (e.g. 5e-5)
      arrows INVISIBLE -> raise  force_map (e.g. 3e-4)
    """
    model.vis.map.force = force_map
    model.vis.scale.forcewidth = force_width
    model.vis.scale.contactwidth = 0.12
    model.vis.scale.contactheight = 0.04


def set_vis_flags(renderer, grf=True, com=True, contacts=True, actuator=True):
    """Toggle CoM, contact points, GRF arrows, and actuator viz independently."""
    f = renderer._scene_option.flags
    f[mujoco.mjtVisFlag.mjVIS_COM] = com
    f[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = contacts
    f[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = grf     # <-- the toggleable one
    f[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = actuator


# ── trackway registration coloring (call BEFORE update_scene) ─────────────────
def update_trackway_colors(env, n_prints=13):
    """
    Recolor footprint geoms live:
      bright green = correct foot planted on it right now
      dim green    = already registered this episode
      original     = not yet touched
    NOTE: if your footprint geoms use a <material>, geom_rgba may be ignored —
    give them a plain rgba (no material) or set the material's rgba instead.
    """
    if not hasattr(env, "_fp_orig"):
        env._fp_orig = {}
        for i in range(1, n_prints + 1):
            gid = env.model.geom(f"footprint{i}").id
            env._fp_orig[gid] = env.model.geom_rgba[gid].copy()

    has_ticker = hasattr(env, "foot_contact_ticker")
    for i in range(1, n_prints + 1):
        name = f"footprint{i}"
        gid = env.model.geom(name).id
        side = "Left" if i % 2 == 1 else "Right"
        visited = has_ticker and env.foot_contact_ticker.get(name, 0.0) > 0
        if _foot_on_print(env, side, name):
            env.model.geom_rgba[gid] = (0.10, 1.00, 0.20, 1.0)
        elif visited:
            env.model.geom_rgba[gid] = (0.15, 0.55, 0.20, 1.0)
        else:
            env.model.geom_rgba[gid] = env._fp_orig[gid]


# ── 3D scene decoration (call AFTER update_scene, BEFORE render) ──────────────
def _connector(scene, a, b, width, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3), np.zeros(3), np.eye(3).flatten(),
        np.asarray(rgba, np.float32),
    )
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if hasattr(mujoco, "mjv_connector"):                      # MuJoCo >= 3.1
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
    else:                                                     # older name
        mujoco.mjv_makeConnector(
            g, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
            a[0], a[1], a[2], b[0], b[1], b[2],
        )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def _sphere(scene, pos, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], np.float64),
        np.asarray(pos, np.float64), np.eye(3).flatten(),
        np.asarray(rgba, np.float32),
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def decorate_scene(renderer, env):
    """CoM ribbon + ground-projected balance dot + drop line."""
    scene = renderer.scene
    com = env.data.subtree_com[0].copy()

    trail = env.__dict__.setdefault("_com_trail", deque(maxlen=TRAIL_LEN))
    trail.append(com)

    pts = list(trail)
    for i in range(1, len(pts)):
        frac = i / len(pts)                          # 0 = oldest, 1 = newest
        rgba = (1.0, 0.55, 0.10, 0.15 + 0.75 * frac)
        _connector(scene, pts[i - 1], pts[i], 0.015 + 0.02 * frac, rgba)

    # ground-projected CoM dot, colored to agree with the STABILITY HUD row
    foot_L = env.data.xpos[env.model.body("toe_3_1_L").id]
    foot_R = env.data.xpos[env.model.body("toe_3_1_R").id]
    midfoot_x = 0.5 * (foot_L[0] + foot_R[0])
    ahead = com[0] - midfoot_x
    dot_rgba = (0.10, 1.00, 0.20, 0.9) if ahead > 0.3 else (1.00, 0.20, 0.20, 0.9)
    _sphere(scene, [com[0], com[1], 0.03], 0.12, dot_rgba)
    _connector(scene, com, [com[0], com[1], 0.03], 0.01, (1.0, 1.0, 1.0, 0.4))


# ── 2D overlay: Froude verdict + chronogram (call AFTER add_height_overlay) ───
def _froude(env):
    v = float(env.data.qvel[0])
    L = max(float(env.data.geom_xpos[env.model.geom("HIPS").id][2]), 0.1)
    ema = env.__dict__.get("_fr_ema", v)
    ema = 0.9 * ema + 0.1 * v                         # smooth so the label doesn't flicker
    env._fr_ema = ema
    return (ema * ema) / (G * L), ema, L


def draw_readouts(frame, env, show_froude=True, show_chronogram=True, origin=(1500, 70)):
    if show_froude:
        font = cv2.FONT_HERSHEY_DUPLEX
        x0, y0 = origin

        fr, v, L = _froude(env)
        running = fr > FR_RUN
        verdict = "RUN" if running else "WALK"
        vcolor = (0, 0, 255) if running else (0, 255, 0)   # matches HUD red/green convention

        def row(label, value, r, color=(255, 255, 255)):
            y = y0 + r * 28
            cv2.putText(frame, f"{label}: {value}", (x0 + 1, y + 1), font, 0.6, (0, 0, 0), 2)
            cv2.putText(frame, f"{label}: {value}", (x0, y), font, 0.6, color, 1)

        row("SPEED", f"{v:.2f} m/s ({v * 2.237:.1f} mph)", 0)
        row("FROUDE", f"{fr:.2f}", 1)
        row("GAIT", verdict, 2, vcolor)

    if show_chronogram:
        _draw_chronogram(frame, env)
    return frame


def _draw_chronogram(frame, env, strip_w=520, cell=2, bottom_pad=64):
    """Scrolling stance/swing bars: one row per foot along the bottom."""
    hist = env.__dict__.setdefault("_gait_hist", deque(maxlen=strip_w // cell))
    hist.append(foot_stance(env))

    H = frame.shape[0]
    font = cv2.FONT_HERSHEY_DUPLEX
    x_lab, x_track = 40, 130
    y0 = H - bottom_pad
    rh, gap = 16, 4
    L_col = (0, 220, 255)     # left foot stance
    R_col = (255, 140, 40)    # right foot stance

    for r, lab in enumerate(("GAIT L", "GAIT R")):
        y = y0 + r * (rh + gap)
        cv2.rectangle(frame, (x_track, y), (x_track + strip_w, y + rh), (28, 28, 28), -1)
        cv2.putText(frame, lab, (x_lab, y + rh - 3), font, 0.5, (220, 220, 220), 1)

    for i, (ld, rd) in enumerate(hist):
        x = x_track + i * cell
        if ld:
            cv2.rectangle(frame, (x, y0), (x + cell, y0 + rh), L_col, -1)
        if rd:
            yr = y0 + rh + gap
            cv2.rectangle(frame, (x, yr), (x + cell, yr + rh), R_col, -1)

    nx = x_track + len(hist) * cell                  # "now" marker at the leading edge
    cv2.line(frame, (nx, y0 - 3), (nx, y0 + 2 * rh + gap + 2), (255, 255, 255), 1)
