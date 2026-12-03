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
def track_point(track, s):
    """Trackway midline point (x, y) at arc length s."""
    return np.array([np.interp(s, track.s, track.points[:, 0]), np.interp(s, track.s, track.points[:, 1])])


def track_heading(track, s):
    """Direction of travel along the trackway midline (radians, CCW from +x) at arc length s."""
    return float(np.interp(s, track.s, track.vertex_heading))


# Virtual cameras that travel beside the animal along the trackway: camera name -> geom it keeps level with.
FOLLOW_CAMERAS = {"follow_hips": "HIPS", "follow_head": "skull"}

# Virtual camera that travels ahead of the animal, looking back down the trackway at its face.
FRONT_CAMERAS = {"follow_front": "HIPS"}


def follow_camera(env, target_geom, distance=12.0, elevation=-8.0, height=2.2, turn=90.0):
    """Free camera beside the trackway, level with `target_geom`'s position along the path and
    looking at the path from the animal's right, square to the direction of travel. The view
    turns with the trackway, so the animal is seen from the same side and at the same size
    round the bends; frames taken anywhere along the path are directly comparable.
    `turn` is the view direction relative to the direction of travel, in degrees anticlockwise:
    90 looks across from the animal's right, 180 looks back at it from straight ahead."""
    s = env.track.project(env.data.geom_xpos[env.model.geom(target_geom).id])[0]
    x, y = track_point(env.track, s)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (x, y, height)
    cam.distance = distance
    cam.azimuth = np.degrees(track_heading(env.track, s)) + turn
    cam.elevation = elevation
    return cam


def front_camera(env, target_geom, distance=14.0, elevation=-5.0, height=3.0):
    """follow_camera turned to face the animal: it rides ahead of `target_geom` on the tangent to
    the trackway and looks straight back along it, so the animal walks head-on toward the viewer
    round the bends. Shows left/right foot placement about the midline and where the head points."""
    return follow_camera(env, target_geom, distance=distance, elevation=elevation, height=height, turn=180.0)


# Virtual camera framed like Tippett Studio's go-motion T. rex walk test for Jurassic Park: three-quarter front
# view from the animal's left, travelling with it, against a black background (no floor or footprints).
TIPPETT_CAMERAS = {"tippett": "HIPS"}


def tippett_camera(env, target_geom, distance=7.0, elevation=-2.0, height=3.7, turn=230.0, ahead=1.2):
    """follow_camera from the animal's front left (230 deg: 40 deg round from a side view towards the head), close
    in at chest height and aimed `ahead` m in front of `target_geom` along the path, so the head fills the top left,
    the tail reaches the right edge and the feet run off the bottom, as in the go-motion test."""
    cam = follow_camera(env, target_geom, distance=distance, elevation=elevation, height=height, turn=turn)
    h = track_heading(env.track, env.track.project(env.data.geom_xpos[env.model.geom(target_geom).id])[0])
    cam.lookat[0] += ahead * np.cos(h)
    cam.lookat[1] += ahead * np.sin(h)
    return cam


def _without_ground(renderer, env, update):
    """Run update() (a renderer.update_scene call) with the floor and footprints left out of the scene: they are
    moved to geom group 5, which the renderer is told not to draw, and put back afterwards."""
    m = env.model
    hide = env.__dict__.setdefault("_ground_geoms", [i for i in range(m.ngeom)
                                                     if m.geom(i).name == "floor" or m.geom(i).name.startswith("footprint")])
    groups, opt = m.geom_group[hide].copy(), renderer._scene_option
    shown = opt.geomgroup[5]
    m.geom_group[hide], opt.geomgroup[5] = 5, 0
    try:
        update()
    finally:
        m.geom_group[hide], opt.geomgroup[5] = groups, shown


# Fixed map-style camera straight above the whole trackway.
OVERHEAD_CAMERAS = ("top_down",)


def top_down_camera(env, aspect, margin=1.5, behind=8.5, ahead=6.0):
    """Fixed orthographic camera looking straight down on the whole trackway, laid out like the
    minimap (+x right, +y up, true scale). The frame holds every print, the animal at its start
    (tail tip up to `behind` m before the first print) and its head reach `ahead` m past the last.
    It depends only on the trackway, so it never moves and every frame shares one scale.
    Returns (camera, height of the view in metres)."""
    views = env.__dict__.setdefault("_top_down_views", {})
    key = round(aspect, 4)
    if key not in views:
        m, d = env.model, env.data
        prints = [i for i in range(m.ngeom) if m.geom(i).name.startswith("footprint")]
        P, r = d.geom_xpos[prints, :2], m.geom_rbound[prints][:, None]
        s = [env.track.project(np.r_[p, 0.0])[0] for p in P]
        path = np.array([track_point(env.track, t) for t in np.linspace(min(s) - behind, max(s) + ahead, 200)])
        lo = np.minimum((P - r).min(0), path.min(0)) - margin
        hi = np.maximum((P + r).max(0), path.max(0)) + margin
        views[key] = ((lo + hi) / 2, max(hi[1] - lo[1], (hi[0] - lo[0]) / aspect))
    centre, span = views[key]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (centre[0], centre[1], 0.0)
    cam.distance, cam.azimuth, cam.elevation = 40.0, 90.0, -90.0   # azimuth 90 at -90 elevation: +x right, +y up
    return cam, span


def update_scene_for(renderer, env, camera, follow_distance=12.0):
    """renderer.update_scene for a model camera name or one of the virtual cameras above."""
    if camera in FOLLOW_CAMERAS:
        renderer.update_scene(env.data, camera=follow_camera(env, FOLLOW_CAMERAS[camera], distance=follow_distance))
    elif camera in FRONT_CAMERAS:
        renderer.update_scene(env.data, camera=front_camera(env, FRONT_CAMERAS[camera]))
    elif camera in TIPPETT_CAMERAS:
        cam = tippett_camera(env, TIPPETT_CAMERAS[camera])
        _without_ground(renderer, env, lambda: renderer.update_scene(env.data, camera=cam))
    elif camera in OVERHEAD_CAMERAS:
        cam, span = top_down_camera(env, renderer.width / renderer.height)
        g = env.model.vis.global_
        saved = (g.orthographic, g.fovy)
        g.orthographic, g.fovy = 1, span      # model-wide settings, read when the scene is built: restore after
        try:
            renderer.update_scene(env.data, camera=cam)
        finally:
            g.orthographic, g.fovy = saved
    else:
        renderer.update_scene(env.data, camera=camera)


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


def draw_hip_compass(frame, env, rect=None):
    """
    Top-down compass: arrow shows current hip yaw relative to the trackway's
    direction at the hips (Z dropped). A persistent offset from the reference
    line (rather than oscillation around it) suggests a structural pelvic
    rotation, not just gait sway.
    """
    H, W = frame.shape[:2]
    if rect is None:
        size = 110
        rect = (W - size - 20, 20, size, size)
    x0, y0, w, h = rect
    cx, cy = x0 + w // 2, y0 + h // 2
    R = min(w, h) // 2 - 8

    hip_xmat = env.data.xmat[env.model.body("HIPS").id].reshape(3, 3)
    hip_forward = hip_xmat[:, 0]
    _, path_heading, _ = env.track.project(env.data.geom_xpos[env.model.geom("HIPS").id])
    hip_yaw = np.arctan2(hip_forward[1], hip_forward[0]) - path_heading

    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.circle(frame, (cx, cy), R + 8, (24, 24, 24), -1)
    cv2.circle(frame, (cx, cy), R + 8, (90, 90, 90), 1)
    cv2.putText(frame, "HIP YAW", (x0, y0 - 6), font, 0.4, (200, 200, 200), 1)

    # dim reference line = "true forward" (along the trackway)
    cv2.line(frame, (cx, cy), (int(cx + R), cy), (90, 90, 90), 1)

    # live arrow
    ax = int(cx + R * np.cos(hip_yaw))
    ay = int(cy - R * np.sin(hip_yaw))  # screen y is flipped vs. world y
    cv2.arrowedLine(frame, (cx, cy), (ax, ay), (0, 220, 255), 2, tipLength=0.25)

    deg = np.degrees(hip_yaw) % 360
    cv2.putText(frame, f"{deg:.1f}deg", (x0, y0 + h + 14), font, 0.4, (200, 200, 200), 1)
    return frame

def draw_swing_path_panel(frame, env, rect=None):
    """
    Diagnostic panel: overlays each leg's most recently completed swing path
    (resampled, hip-relative) against the MIRRORED path of the other leg's
    most recent swing. Perfect symmetry = the two traces overlap exactly.

    Requires env.swing_path / env.last_swing_path to be populated, i.e. the
    path-mirroring tracking block in _compute_contact_reward_with_more_toes
    must be active (uncommented).
    """
    swing_path = getattr(env, "swing_path", None)
    last_swing_path = getattr(env, "last_swing_path", None)
    if swing_path is None or last_swing_path is None:
        return frame  # tracking not enabled -- nothing to draw

    H, W = frame.shape[:2]
    if rect is None:
        rect = (int(W - 0.42 * W - 20), int(H - 260 - 200), int(0.42 * W), 240)
    x0, y0, w, h = rect

    font = cv2.FONT_HERSHEY_DUPLEX
    L_col = (0, 220, 255)
    R_col = (255, 140, 40)
    MIR_col = (180, 180, 180)   # mirrored reference trace, drawn dashed/dim

    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (24, 24, 24), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (90, 90, 90), 1)
    cv2.putText(frame, "SWING PATH SYMMETRY (hip-relative, side view)",
                (x0 + 6, y0 - 6), font, 0.45, (200, 200, 200), 1)

    # Use whichever completed traces exist; skip cleanly if neither leg has
    # finished a swing yet this episode.
    paths_to_plot = []
    for side, mirror_side, col in (("Left", "Right", L_col), ("Right", "Left", R_col)):
        this_path = last_swing_path.get(side)
        other_path = last_swing_path.get(mirror_side)
        if this_path is None:
            continue
        paths_to_plot.append((side, this_path, col))
        if other_path is not None:
            mirrored = other_path.copy()
            mirrored[:, 1] *= -1
            paths_to_plot.append((f"{mirror_side} (mirrored)", mirrored, MIR_col))

    if not paths_to_plot:
        cv2.putText(frame, "no completed swings yet this episode",
                    (x0 + 6, y0 + h // 2), font, 0.5, (150, 150, 150), 1)
        return frame

    # Fit all plotted points into the panel using x (forward) and z (height) --
    # a side-view profile is usually the most diagnostic for a limp.
    all_pts = np.concatenate([p for _, p, _ in paths_to_plot], axis=0)
    xmin, xmax = all_pts[:, 0].min(), all_pts[:, 0].max()
    zmin, zmax = all_pts[:, 2].min(), all_pts[:, 2].max()
    pad = 0.05
    span_x = max(xmax - xmin, 1e-6) * (1 + pad)
    span_z = max(zmax - zmin, 1e-6) * (1 + pad)
    s = min((w - 20) / span_x, (h - 40) / span_z)
    cx, cz = 0.5 * (xmin + xmax), 0.5 * (zmin + zmax)

    def tf(pt):
        px = x0 + w / 2 + (pt[0] - cx) * s
        pz = y0 + h - 20 - (pt[2] - cz) * s
        return int(round(px)), int(round(pz))

    for label, pts, col in paths_to_plot:
        for i in range(1, len(pts)):
            cv2.line(frame, tf(pts[i - 1]), tf(pts[i]), col, 2)
        cv2.circle(frame, tf(pts[-1]), 4, col, -1)  # mark plant point

    # legend + live asymmetry score
    legend_y = y0 + h - 8
    cv2.putText(frame, "L", (x0 + 8, legend_y), font, 0.45, L_col, 1)
    cv2.putText(frame, "R", (x0 + 28, legend_y), font, 0.45, R_col, 1)
    cv2.putText(frame, "mirrored ref", (x0 + 48, legend_y), font, 0.45, MIR_col, 1)

    score = getattr(env, "last_path_asym", None)
    if score is not None:
        cv2.putText(frame, f"path_asym: {score:.3f}m",
                    (x0 + w - 180, y0 - 6), font, 0.45, (200, 200, 200), 1)

    return frame


def _footprint_polygon(center, radius, heading_rad=0.0):
    """Returns an (N,2) int array tracing a simple tridactyl (3-toe) print
    silhouette, scaled to `radius` and rotated by `heading_rad` (0 = pointing
    toward +y in local space, matches typical direction-of-travel)."""
    # Local-space outline: heel pad + three splayed toes, roughly to scale.
    # Coordinates are fractions of `radius`, tip of middle toe at (0, 1.0).
    pts = np.array([
        [ 3,  0],   # MIDDLE TOE
        [ 1,  -.3], #INTERTOE 
        [ 2,  -1.3],   # RIGHT TOE
        [ 0, -0.75],   # HEEL RIGHT EDGE
        [ -.5, 0],   # HEEL
        [0, .75],   # HEEL LEFT EDGE
        [2,  1.5],   # LEFT TOE
        [1,  .3], #LEFT INTERTOE
    ], dtype=np.float64)

    c, s = np.cos(heading_rad), np.sin(heading_rad)
    R = np.array([[c, -s], [s, c]])
    pts = (pts * radius) @ R.T
    pts += np.asarray(center)
    return pts.round().astype(np.int32)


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
    """Call from wrapper.reset() so the ribbon/chronogram/Froude EMA/landings restart."""
    for a in ("_com_trail", "_gait_hist", "_fr_ema", "_landings", "_prev_stance","_strobe_frames","_strobe_counter"):
        if hasattr(env, a):
            delattr(env, a)


def _foot_xy(env, side):
    """Planar (x, y) of the middle toe body for one foot, in world axes like the target prints
    (_targets_xy). No y flip: the old one mirrored the feet across the trackway, invisible on the
    straight trackway but on the curved one the minimap scored 4/18 for a walk that hit 16."""
    body = "toe_3_1_L" if side == "Left" else "toe_3_1_R"
    return env.data.xpos[env.model.body(body).id][:2].copy()


def _touchdowns(env):
    """Rising-edge stance detection -> running list of (side, xy) landings.
    This is where the foot ACTUALLY planted, i.e. the print the animal would
    have left, as opposed to the target print geom it was aiming for."""
    ld, rd = foot_stance(env)
    prev = env.__dict__.setdefault("_prev_stance", (ld, rd))
    landings = env.__dict__.setdefault("_landings", [])
    if ld and not prev[0]:
        landings.append(("Left", _foot_xy(env, "Left")))
    if rd and not prev[1]:
        landings.append(("Right", _foot_xy(env, "Right")))
    env._prev_stance = (ld, rd)
    return landings


# ── one-time model / renderer setup ───────────────────────────────────────────
def tune_force_scale(model, force_map=None, force_width=0.06):
    """
    GRF arrow scaling for a multi-tonne animal.
    Arrow length is roughly force_magnitude * force_map. By default the animal's
    full body weight draws as a ~1.2 m arrow, whatever its mass; pass force_map
    to override (lower = shorter arrows).
    """
    if force_map is None:
        force_map = 1.2 / (model.body_mass.sum() * 9.81)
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


# Segments drawn as solid bodies with --fleshed: the three trunk segments, whose rib meshes become filled barrels.
FLESHED_GEOMS = ("torso1", "torso2", "torso3")


def flesh_out(renderer, model, names=FLESHED_GEOMS):
    """Call after update_scene: draw these mesh geoms as their convex hulls (the shrink-wrapped solid round each
    rib cage), so the trunk reads as a body rather than bare ribs. Drawing only; the physics is unchanged."""
    ids = {model.geom(n).id for n in names}
    for g in renderer.scene.geoms[:renderer.scene.ngeom]:
        if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in ids and g.type == mujoco.mjtGeom.mjGEOM_MESH \
                and model.mesh_graphadr[model.geom_dataid[g.objid]] >= 0:
            g.dataid = 2 * int(model.geom_dataid[g.objid]) + 1   # odd dataid = the mesh's convex hull


# Fuller rib cage for videos (--ribs): three ribs a side on each trunk segment instead of one. Drawn into the scene
# only; the trunk meshes, and so the masses, contacts and the walk, are untouched.
RIB_SEGMENTS = ("torso1", "torso2", "torso3")
RIB_SPACING = 0.19           # m between ribs: each segment carries three dorsal vertebrae (its three neural spines)
RIB_POINTS = 120             # capsules per rib: short, so the bend from one to the next (and its shading) is slight


def _mesh_parts(V, F):
    """Connected pieces of a mesh: a label per vertex (vertices first merged where they coincide)."""
    _, inv = np.unique(np.round(V, 5), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    lab = np.arange(inv.max() + 1)
    while True:                                               # spread the lowest label across each face until stable
        m = lab[F].min(1)
        new = lab.copy()
        for k in range(3):
            np.minimum.at(new, F[:, k], m)
        new = new[new]
        if np.array_equal(new, lab):
            return lab[inv.ravel()]
        lab = new


def _trace_rib(V):
    """Centre line (RIB_POINTS points, head to tip) and radius profile of one rib, from its vertices. Ribs arc down
    the side from the backbone, so the vertices are binned by angle round the middle of the arc, seen from the front."""
    side = 1.0 if V[:, 1].mean() > 0 else -1.0
    zc = 0.5 * (V[:, 2].min() + V[:, 2].max())
    th = np.arctan2(side * V[:, 1], V[:, 2] - zc)             # 0 at the top, pi at the bottom, round the outside
    edges = np.linspace(th.min(), th.max(), 61)
    C = np.array([V[(th >= a) & (th < b)].mean(0) for a, b in zip(edges, edges[1:]) if ((th >= a) & (th < b)).sum() > 10])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    C = np.stack([np.interp(np.linspace(0, s[-1], RIB_POINTS), s, C[:, i]) for i in range(3)], 1)
    for _ in range(20):                                       # smooth the bends (ends fixed)
        C[1:-1] = 0.25 * C[:-2] + 0.5 * C[1:-1] + 0.25 * C[2:]
    d = np.linalg.norm(V[:, None, :] - C[None], axis=2)
    near, dist = d.argmin(1), d.min(1)
    r = np.array([np.percentile(dist[near == i], 98) if (near == i).sum() > 5 else np.nan for i in range(RIB_POINTS)])
    r = np.interp(np.arange(RIB_POINTS), np.flatnonzero(~np.isnan(r)), r[~np.isnan(r)])
    k = 15                                                    # smooth the thickness along the rib
    r = np.convolve(np.r_[[r[0]] * (k // 2), r, [r[-1]] * (k // 2)], np.ones(k) / k, mode="valid")
    return C, 1.05 * r                                         # just thick enough to cover the rib it traces


def _rib_cage(model):
    """For each trunk segment and side: the ribs to draw, as (body id, centre line in the body's frame, radii). The
    segment's own rib (traced from its mesh) is redrawn in place, with one rib RIB_SPACING ahead and one behind,
    shaped between it and the neighbouring segment's rib so the cage tapers smoothly; the rearmost rib is shortened."""
    traced = {}                                               # side -> [(head x, centre line, radii, body)] by x
    for name in RIB_SEGMENTS:
        g = model.geom(name).id; mid = model.geom_dataid[g]
        V = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]].astype(float)
        F = model.mesh_face[model.mesh_faceadr[mid]:model.mesh_faceadr[mid] + model.mesh_facenum[mid]]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, model.geom_quat[g])
        V = V @ R.reshape(3, 3).T + model.geom_pos[g]         # into the segment body's frame
        lab = _mesh_parts(V, F)
        labels, counts = np.unique(lab, return_counts=True)
        for big in labels[np.argsort(counts)[-2:]]:           # the two largest pieces are the ribs
            C, r = _trace_rib(V[lab == big])
            traced.setdefault("L" if C[:, 1].mean() > 0 else "R", []).append((C[0, 0], C, r, model.geom_bodyid[g]))
    cage = []
    for side, ribs in traced.items():
        ribs.sort(key=lambda t: t[0])
        xs = [t[0] for t in ribs]
        gap = float(np.mean(np.diff(xs)))                     # between one segment's rib and the next
        if gap <= 3.5 * RIB_SPACING:                          # the paper's body (0.6 m): three ribs per segment
            offsets = (-RIB_SPACING, 0.0, RIB_SPACING)
        else:                                                 # longer segments (the Sue body): one about every
            n = int(round(gap / RIB_SPACING))                 # RIB_SPACING, evenly spaced, the segment's own in
            n += 1 - n % 2                                    # the middle (so an odd number)
            offsets = tuple((np.arange(n) - (n - 1) / 2) * gap / n)
        for x0, C0, r0, body in ribs:
            for dx in offsets:
                x = x0 + dx
                if dx == 0.0:
                    C, r = C0, r0
                elif x > xs[-1]:                              # ahead of the front segment's rib: same shape
                    C, r = ribs[-1][1] + [x - xs[-1], 0, 0], ribs[-1][2]
                elif x < xs[0]:                               # behind the rear segment's rib: shorter
                    f = max(0.6, 1.0 - 1.3 * (xs[0] - x))
                    head = ribs[0][1][0] + [x - xs[0], 0, 0]
                    C, r = head + f * (ribs[0][1] - ribs[0][1][0]), max(f, 0.8) * ribs[0][2]
                else:                                         # between two segments' ribs: blend their shapes
                    i = int(np.searchsorted(xs, x)) - 1
                    w = (x - xs[i]) / (xs[i + 1] - xs[i])
                    (_, Ca, ra, _), (_, Cb, rb, _) = ribs[i], ribs[i + 1]
                    C = (1 - w) * Ca + w * Cb; C = C + [x - C[0, 0], 0, 0]
                    r = (1 - w) * ra + w * rb
                cage.append((body, C, r))
    return cage


RIB_VOXEL = 0.04             # m: block size of the blocky ribs (--ribs blocky)


def _rib_blocks(cage, size=RIB_VOXEL):
    """The ribs of _rib_cage as blocks on a grid in each trunk segment's own frame (so a segment's blocks line up
    and move with it). Each rib is drawn from its outline seen from the front: a band of blocks within the rib's
    thickness of its centre line (at least one block, so the band is two blocks across and joined face to face;
    at most two), each block of the band filled front to back over the rib's depth there, which hides the
    segment's own thinner rib inside the middle one. Where the rib slants back the band steps back in whole
    blocks. The filled blocks of each vertical column are merged into one box. Returns [(body, centres, half sizes)]."""
    out = []
    for body in sorted({b for b, _, _ in cage}):
        filled = set()
        for b, C, r in cage:
            if b != body:
                continue
            lo = np.floor((C[:, 1:].min(0) - 2 * size) / size).astype(int) - 1
            hi = np.ceil((C[:, 1:].max(0) + 2 * size) / size).astype(int) + 1
            px = np.stack(np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij"), -1).reshape(-1, 2)
            d = np.linalg.norm((px + 0.5)[:, None, :] * size - C[None, :, 1:], axis=2)   # in the front (y-z) view
            near = d.argmin(1)
            on = d[np.arange(len(px)), near] <= np.clip(r[near] + size / 3, size, 2 * size)
            for (j, k), n in zip(map(tuple, px[on]), near[on]):
                a, z = int(np.floor((C[n, 0] - r[n]) / size)), int(np.floor((C[n, 0] + r[n]) / size))
                filled |= {(i, j, k) for i in range(a, z + 1)}
        cols = {}
        for i, j, k in filled:
            cols.setdefault((i, j), []).append(k)
        centres, halves = [], []
        for (i, j), ks in cols.items():
            ks.sort(); start = ks[0]
            for a, b in zip(ks, ks[1:] + [None]):
                if b != a + 1:                                # end of a run of filled blocks
                    centres.append([(i + 0.5) * size, (j + 0.5) * size, 0.5 * (start + a + 1) * size])
                    halves.append([0.5 * size, 0.5 * size, 0.5 * (a + 1 - start) * size])
                    start = b
        out.append((body, np.array(centres), np.array(halves)))
    return out


def add_ribs(renderer, env, blocky=False):
    """Call after update_scene: draw the rib cage of _rib_cage in the bone colour, each rib moving with its trunk
    segment: as chains of capsules, or with blocky=True as blocks (_rib_blocks). The segment's own (thinner) rib is
    hidden inside the middle one."""
    cage = env.__dict__.get("_rib_cage") or env.__dict__.setdefault("_rib_cage", _rib_cage(env.model))
    _draw_cage(renderer, env, cage, "_rib_blocks", blocky)


# Pseudo-gastralia for videos (--gastralia): the belly ribs of theropods, simplified. Rows of slim rods form the
# floor of the belly from the pubic boot forward to the front of the rib cage, GASTRAL_SPACING apart. The belly's
# midline runs straight from the top of the boot to the bottom of the front ribs, so behind the deep front ribs the
# rows hang below the short rear ones, as the gastral basket does. Each row is a U across the belly: from
# GASTRAL_RISE up one flank (GASTRAL_WIDTH of the rib cage's half-width out from the midline, narrowing to the boot's
# width at the boot), down and in to the midline, which it crosses GASTRAL_LEAD ahead of its ends, and up the other
# flank. Not a reconstruction of any specimen's gastral basket. Drawn like the ribs, as capsules or 4 cm blocks,
# each row moving with the trunk segment (or the hips) above it.
GASTRAL_SPACING = 0.12       # m between rows
GASTRAL_LEAD = 0.10          # m the midline point of a row lies ahead of its ends
GASTRAL_RISE = 0.45          # m a row's ends rise above the belly's midline
GASTRAL_WIDTH = 0.85         # its ends' distance from the midline, as a share of the rib cage's half-width there
GASTRAL_RADIUS = 0.018       # m


def _gastral_cage(model, cage):
    """The rows of pseudo-gastralia, as cage entries (body id, centre line in the body's frame, radii) like
    _rib_cage's, from the ribs of `cage` and the pubic boot (the lowest part of the HIPS mesh)."""
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)          # the model's rest pose
    world = lambda body, P: data.xpos[body] + P @ data.xmat[body].reshape(3, 3).T
    g = model.geom("HIPS").id; mid = model.geom_dataid[g]
    V = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]].astype(float)
    V = data.geom_xpos[g] + V @ data.geom_xmat[g].reshape(3, 3).T
    boot = V[V[:, 2] < V[:, 2].min() + 0.12]
    x_boot, w_boot, z_boot = boot[:, 0].max(), max(0.08, np.abs(boot[:, 1]).max()), boot[:, 2].max()
    ribs = sorted((float(world(b, C)[:, 0].mean()), float(np.abs(C[:, 1]).max()), float(world(b, C)[:, 2].min()))
                  for b, C, _ in cage)                         # (x, half-width, lowest point) of each rib
    rx, rw, rz = (np.array(a) for a in zip(*ribs))
    x_front = rx.max(); z_front = rz[rx >= x_front - 0.2].min()
    ax, aw = np.r_[x_boot, rx], np.r_[w_boot, GASTRAL_WIDTH * rw]
    segs = []                                                  # (body, x range of its mesh at rest)
    for name in RIB_SEGMENTS:
        gi = model.geom(name).id; mi = model.geom_dataid[gi]
        P = model.mesh_vert[model.mesh_vertadr[mi]:model.mesh_vertadr[mi] + model.mesh_vertnum[mi]] @ data.geom_xmat[gi].reshape(3, 3).T + data.geom_xpos[gi]
        segs.append((model.geom_bodyid[gi], P[:, 0].min(), P[:, 0].max()))
    rear = min(lo for _, lo, _ in segs)
    out = []
    for x in np.arange(x_boot + GASTRAL_SPACING / 2, x_front - GASTRAL_SPACING / 2, GASTRAL_SPACING):
        w = np.interp(x, ax, aw)
        z_mid = np.interp(x, [x_boot, x_front], [z_boot, z_front])   # the belly's midline
        z_end = z_mid + GASTRAL_RISE
        t = np.linspace(0.0, 1.0, 30)[:, None]
        half = lambda s: ((1 - t) ** 2 * [x, s * w, z_end] + 2 * t * (1 - t) * [x + GASTRAL_LEAD / 2, s * w, z_mid]
                          + t ** 2 * [x + GASTRAL_LEAD, 0.0, z_mid])
        C = np.vstack([half(1.0), half(-1.0)[::-1][1:]])          # left end, the midline point, right end
        body = model.body("HIPS").id if x < rear else min(segs, key=lambda s: 0 if s[1] <= x <= s[2] else min(abs(x - s[1]), abs(x - s[2])))[0]
        C = (C - data.xpos[body]) @ data.xmat[body].reshape(3, 3)  # into the body's frame
        out.append((body, C, np.full(len(C), GASTRAL_RADIUS)))
    return out


def add_gastralia(renderer, env, blocky=False):
    """Call after update_scene: draw _gastral_cage in the bone colour, as capsules or (blocky=True) blocks."""
    cage = env.__dict__.get("_rib_cage") or env.__dict__.setdefault("_rib_cage", _rib_cage(env.model))
    rows = env.__dict__.get("_gastral_cage") or env.__dict__.setdefault("_gastral_cage", _gastral_cage(env.model, cage))
    _draw_cage(renderer, env, rows, "_gastral_blocks", blocky)


def _draw_cage(renderer, env, cage, blocks_key, blocky):
    """Draw cage entries (body, centre line in the body's frame, radii) in the trunk's colour and finish: as chains
    of capsules, or with blocky=True as _rib_blocks (cached on env under blocks_key)."""
    m, d, scene = env.model, env.data, renderer.scene
    look = next((g for g in scene.geoms[:scene.ngeom]                # copy the trunk mesh's colour and finish
                 if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid == m.geom(RIB_SEGMENTS[0]).id), None)
    rgba = np.array(look.rgba, np.float32) if look is not None else np.array([0.5, 0.5, 0.5, 1.0], np.float32)

    def new_geom():
        if scene.ngeom >= scene.maxgeom:
            return None
        g = scene.geoms[scene.ngeom]; scene.ngeom += 1
        return g

    def finish(g):
        if look is not None:
            g.emission, g.specular, g.shininess, g.reflectance = look.emission, look.specular, look.shininess, look.reflectance
        g.category = mujoco.mjtCatBit.mjCAT_DYNAMIC

    if blocky:
        blocks = env.__dict__.get(blocks_key) or env.__dict__.setdefault(blocks_key, _rib_blocks(cage))
        for body, centres, halves in blocks:
            R = d.xmat[body].reshape(3, 3)
            for c, h in zip(d.xpos[body] + centres @ R.T, halves):
                g = new_geom()
                if g is None:
                    return
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, h, c, d.xmat[body], rgba)
                finish(g)
        return
    for body, C, r in cage:
        P = d.xpos[body] + C @ d.xmat[body].reshape(3, 3).T
        for i in range(len(P) - 1):
            g = new_geom()
            if g is None:
                return
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.5 * (r[i] + r[i + 1]), P[i], P[i + 1])
            finish(g)


# Neural spines, chevrons and cervical ribs for videos (--spines), one set per vertebra (per spine stub on the segment
# meshes), as flat-faced blocks like the model's other simplified bones. The shapes follow tyrannosaur vertebrae
# roughly, not any specimen's measurements: over each stub a neural arch block, square to the backbone, and on it a
# neural spine, a plate thin from side to side with parallel front and back edges and a flat top. Neck spines are low
# and stand square to the neck; dorsal spines are tall, lean back a little and end in a wider top (the spine table);
# tail spines lean back further and get lower toward the tip, where only the arch is left. Chevrons hang under the
# front of the tail as slim rods leaning back, widening fore and aft into a blade at the lower end. Each neck vertebra
# has a pair of short, slim cervical ribs angled back and out from the midline. The meshes have no stubs at the joints
# between segments, so vertebrae are added there, spaced like their neighbours, to keep each row of spines even.
# Drawn into the scene only, like the ribs: the meshes, and so the physics and the walk, are untouched.
SPINE_SEGMENTS = {"neck": ("neck1", "neck2", "neck3"), "trunk": ("torso1", "torso2", "torso3"),
                  "tail": ("tail1", "tail2", "tail3", "tail4", "tail5", "tail6")}
SPINE_HEIGHT = {"neck": (0.06, 0.09), "trunk": (0.20, 0.32), "tail": (0.28, 0.0)}   # m above the arch, front to back
SPINE_LEAN = {"neck": (0.0, 0.0), "trunk": (8.0, 12.0), "tail": (25.0, 55.0)}       # degrees back from square to the
                                                                                    # backbone, front to back
TAIL_SPINES = 0.8            # tail spines get lower steadily, down to nothing this far along the tail
SPINE_LENGTH = {"neck": 0.8, "trunk": 0.8, "tail": 0.55}   # a spine's length along the backbone, x the
                                                            # spacing of the vertebrae there
SPINE_THICK = 0.05           # m from side to side
SPINE_TABLE = (1.15, 2.0, 0.04)   # the dorsal spines' top: x the spine's length and thickness, and m tall
ARCH = (0.08, 0.02)          # neural arch blocks: m from side to side; m longer and taller than the mesh's stub
CHEVRONS = (0.04, 0.7)       # chevrons from this far along the tail to this far (the second vertebra on)
CHEVRON_LENGTH = (0.45, 0.12)    # m, first to last
CHEVRON_LEAN = (30.0, 55.0)      # degrees back from straight down, first to last
CHEVRON_ROD = (0.05, 0.06)       # m: the rod's length along the tail and width at the top
CHEVRON_BLADE = (1.4, 2.4)       # the lower end's length along the tail, x the top's, first to last
NECK_RIB = (1.2, np.radians(25), np.radians(30))   # cervical ribs: x the vertebra's length; out from the midline and
                                                   # down from the neck's line, the rest of the way pointing back


def _right_triangles(a, b, c, outward):
    """Triangle abc as the right triangles MuJoCo draws (mjGEOM_TRIANGLE: a corner, legs along its frame's x and y,
    lit on the side its z faces), split at the foot of the altitude onto the longest side and turned to face
    `outward`. Returns [(corner, (leg x, leg y, 0), rotation)]."""
    P = [np.asarray(p, float) for p in (a, b, c)]
    k = int(np.argmax([np.linalg.norm(P[(i + 2) % 3] - P[(i + 1) % 3]) for i in range(3)]))   # opposite the longest
    top, q, r = P[k], P[(k + 1) % 3], P[(k + 2) % 3]
    foot = q + ((top - q) @ (r - q)) / ((r - q) @ (r - q)) * (r - q)
    out = []
    for end in (q, r):
        lu, lv = np.linalg.norm(end - foot), np.linalg.norm(top - foot)
        if lu < 1e-6 or lv < 1e-6:
            continue
        u, v = (end - foot) / lu, (top - foot) / lv
        if np.cross(u, v) @ outward < 0:
            u, v, lu, lv = v, u, lv, lu
        out.append((foot, np.array([lu, lv, 0.0]), np.stack([u, v, np.cross(u, v)], 1)))
    return out


def _prism(base, along, front, height, base_len, width, top=(1.0, 1.0), sink=0.02):
    """A flat-faced block standing on a rectangle `base_len` long (along unit vector `front`) and `width` wide (along y),
    centred on `base`. Its top face is parallel to the base, `height` above it, and top[0] x as long and top[1] x as
    wide; the block slants along unit vector `along`, so a leaning block is a parallelogram seen from the side, with a
    level base and top. It starts `sink` below the base, inside the bone it grows from. Returns its faces as right
    triangles (_right_triangles); the bottom is inside the bone, so it isn't drawn."""
    side = np.array([0.0, 1.0, 0.0])
    normal = np.cross(front, side)                            # square to the base, toward `along`
    normal = normal if normal @ along > 0 else -normal
    step = along / (along @ normal)                           # along `along`, one unit of height per unit
    corners = lambda c, l, w: [c + s1 * 0.5 * l * front + s2 * 0.5 * w * side for s1, s2 in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    FL, FR, BR, BL = corners(base - step * sink, base_len, width)
    TFL, TFR, TBR, TBL = corners(base + step * height, top[0] * base_len, top[1] * width)
    c = np.mean([FL, FR, BR, BL, TFL, TFR, TBR, TBL], 0)
    quads = [(FL, BL, TBL, TFL), (FR, BR, TBR, TFR), (FL, FR, TFR, TFL), (BL, BR, TBR, TBL), (TFL, TFR, TBR, TBL)]
    tris = [t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]
    return [r for t in tris if np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) > 1e-9
            for r in _right_triangles(*t, outward=np.mean(t, 0) - c)]


def _slab(base, u, length, thick, wide, sink=0.02):
    """A box from `base` along unit vector u (its long axis), `thick` across in the side view and `wide` side to side,
    starting `sink` inside whatever it grows from. Returns (centre, half sizes, rotation) in the body's frame."""
    y = np.array([0.0, 1.0, 0.0]) - u[1] * u
    y = y / np.linalg.norm(y) if np.linalg.norm(y) > 1e-6 else np.array([1.0, 0.0, 0.0])
    x = np.cross(y, u)
    return base + u * (0.5 * length - sink), np.array([0.5 * thick, 0.5 * wide, 0.5 * length]), np.stack([x, y, u], 1)


def _fill_joints(verts):
    """A row of vertebrae (the tuples of _spine_parts), front to back, with vertebrae added in each gap between two
    segments' stubs, spaced like the stubs within those segments. An added vertebra goes with the nearer segment (the
    rear one at the midpoint) and takes its stub's size; positions and directions are blended (the segments' frames
    coincide at rest, so they compare directly)."""
    vs = sorted(verts, key=lambda v: -v[2][0])
    within = {}
    for a, b in zip(vs, vs[1:]):
        if a[1] == b[1]:
            within.setdefault(a[1], []).append(np.linalg.norm(a[2] - b[2]))
    spacing = {body: float(np.median(g)) for body, g in within.items()}
    default = float(np.median([g for gs in within.values() for g in gs])) if within else 0.15
    out = vs[:1]
    for a, b in zip(vs, vs[1:]):
        if a[1] != b[1]:
            n = int(round(np.linalg.norm(a[2] - b[2]) / np.mean([spacing.get(a[1], default), spacing.get(b[1], default)])))
            for j in range(1, n):
                w = j / n; src = a if w < 0.5 else b
                mix = lambda k: (1 - w) * a[k] + w * b[k]
                out.append((src[0], src[1], mix(2), mix(3) / np.linalg.norm(mix(3)), mix(4) / np.linalg.norm(mix(4)), *src[5:]))
        out.append(b)
    return out


def _spine_parts(model, trunk=True):
    """The neural arches and spines, chevrons and cervical ribs to draw: [(body, geom type, position, size, rotation)]
    in each segment body's frame (blocks as triangles, cervical ribs as boxes). Each vertebra is found from a spine
    stub of its segment's mesh; the segment's centrum (its widest small piece) gives the line of the backbone, its
    width and its underside. Everything stands square to that line, so a segment's vertebrae line up."""
    TRI, BOX = mujoco.mjtGeom.mjGEOM_TRIANGLE, mujoco.mjtGeom.mjGEOM_BOX
    verts = []          # (region, body, stub base, up, back, centrum half width, centrum, stub height, stub length)
    for region, names in SPINE_SEGMENTS.items():
        if region == "trunk" and not trunk:
            continue
        for name in names:
            body = model.body(name).id
            for g in range(model.ngeom):
                if model.geom_bodyid[g] != body or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                mid = model.geom_dataid[g]
                V = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]].astype(float)
                F = model.mesh_face[model.mesh_faceadr[mid]:model.mesh_faceadr[mid] + model.mesh_facenum[mid]]
                R = np.zeros(9); mujoco.mju_quat2Mat(R, model.geom_quat[g])
                V = V @ R.reshape(3, 3).T + model.geom_pos[g]
                lab = _mesh_parts(V, F)
                parts = [np.unique(V[lab == l].round(5), axis=0) for l in np.unique(lab)]
                stubs = [P for P in parts if len(P) == 8 and np.ptp(P[:, 2]) < 0.2]
                centrum = [P for P in parts if len(P) > 8 and np.abs(P[:, 1]).max() < 0.1]
                if not stubs or not centrum:
                    continue
                centrum = max(centrum, key=len)
                axis = np.linalg.eigh(np.cov((centrum - centrum.mean(0))[:, [0, 2]].T))[1][:, -1]
                back = np.array([axis[0], 0.0, axis[1]]) * (-1.0 if axis[0] > 0 else 1.0)   # toward the tail (-x)
                up = np.array([back[2], 0.0, -back[0]])                                 # square to it, upward
                for P in stubs:
                    h = P @ up
                    base = P[np.argsort(h)[:4]].mean(0); base[1] = 0.0
                    verts.append((region, body, base, up, back, 0.5 * np.ptp(centrum[:, 1]), centrum,
                                  float(np.ptp(h)), float(np.ptp(P @ back))))
    verts = _fill_joints([v for v in verts if v[0] != "tail"]) + _fill_joints([v for v in verts if v[0] == "tail"])
    out = []
    prism = lambda body, *a, **k: [(body, TRI, *t) for t in _prism(*a, **k)]
    for region in SPINE_SEGMENTS:
        vs = sorted([v for v in verts if v[0] == region], key=lambda v: -v[2][0])   # front to back
        if not vs:
            continue
        B = np.array([v[2] for v in vs])
        gaps = np.linalg.norm(np.diff(B, axis=0), axis=1) if len(vs) > 1 else np.array([0.15])
        for i, (_, body, base, up, back, half_w, centrum, stub_h, stub_len) in enumerate(vs):
            Lv = float(min(gaps[max(i - 1, 0)], gaps[min(i, len(gaps) - 1)]))   # to the nearer neighbour: the
            t = i / max(len(vs) - 1, 1)                                         # spacing within its segment
            near = centrum[np.abs((centrum - base) @ back) < 0.6 * Lv]
            near = near if len(near) else centrum
            under = near[np.argmin(near @ up)]                # the centrum's underside below this vertebra
            gap = min(0.0, float((near @ up).max() - base @ up))   # down to the centrum where a stub stands clear of it
            arch_h = stub_h + ARCH[1]
            out += prism(body, base + up * gap, up, -back, arch_h - gap, stub_len + ARCH[1], ARCH[0])
            if region == "tail":
                H = SPINE_HEIGHT["tail"][0] * max(0.0, 1.0 - t / TAIL_SPINES)
            else:
                H = float(np.interp(t, [0, 1], SPINE_HEIGHT[region]))
            lean = np.radians(np.interp(t, [0, 1], SPINE_LEAN[region]))
            along = np.cos(lean) * up + np.sin(lean) * back
            top = base + up * arch_h
            length = SPINE_LENGTH[region] * Lv
            if region == "trunk":                             # the plate, then the wider top on it
                tl, tw, th = SPINE_TABLE
                out += prism(body, top, along, -back, H - th, length, SPINE_THICK)
                out += prism(body, top + along / (along @ up) * (H - th), along, -back, th, tl * length,
                             tw * SPINE_THICK, sink=0.01)
            elif H > 0.03:
                out += prism(body, top, along, -back, H, length, SPINE_THICK)
            if region == "tail" and CHEVRONS[0] <= t <= CHEVRONS[1]:
                f = (t - CHEVRONS[0]) / (CHEVRONS[1] - CHEVRONS[0])
                lean = np.radians(np.interp(f, [0, 1], CHEVRON_LEAN))
                d = -np.cos(lean) * up + np.sin(lean) * back
                start = base + back * 0.5 * Lv                # between this vertebra and the next
                start = start - ((start - under) @ up) * up   # on the underside
                out += prism(body, start, d, -back, float(np.interp(f, [0, 1], CHEVRON_LENGTH)) * np.cos(lean),
                             CHEVRON_ROD[0], CHEVRON_ROD[1], top=(float(np.interp(f, [0, 1], CHEVRON_BLADE)), 0.7))
            if region == "neck":
                k, out_a, down_a = NECK_RIB
                for side in (1.0, -1.0):
                    d = (np.cos(down_a) * np.cos(out_a) * back + np.sin(out_a) * np.array([0.0, side, 0.0])
                         - np.sin(down_a) * up)
                    d = d / np.linalg.norm(d)
                    start = np.array([base[0], side * half_w, base[2]])
                    start = start - ((start - under) @ up) * up      # at the centrum's lower edge
                    out.append((body, BOX, *_slab(start, d, k * Lv, 0.035, 0.035, sink=0.01)))
    return out


def add_spines(renderer, env, trunk=True):
    """Call after update_scene: draw _spine_parts in the bone colour, each moving with its segment."""
    m, d, scene = env.model, env.data, renderer.scene
    parts = env.__dict__.get("_spine_parts") or env.__dict__.setdefault("_spine_parts", _spine_parts(m, trunk))
    look = next((g for g in scene.geoms[:scene.ngeom]
                 if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid == m.geom(RIB_SEGMENTS[0]).id), None)
    rgba = np.array(look.rgba, np.float32) if look is not None else np.array([0.5, 0.5, 0.5, 1.0], np.float32)
    for body, gtype, p, size, R in parts:
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]; scene.ngeom += 1
        B = d.xmat[body].reshape(3, 3)
        mujoco.mjv_initGeom(g, gtype, size, d.xpos[body] + B @ p, (B @ R).flatten(), rgba)
        if look is not None:
            g.emission, g.specular, g.shininess, g.reflectance = look.emission, look.specular, look.shininess, look.reflectance
        g.category = mujoco.mjtCatBit.mjCAT_DYNAMIC


def clean_scene(renderer, model):
    """Uncluttered look: no MuJoCo markers (centre of mass, contact points and forces, actuators, joints), and
    the toe collision spheres and floor grid marks made invisible. Drawing only; the physics is unchanged."""
    f = renderer._scene_option.flags
    for flag in (mujoco.mjtVisFlag.mjVIS_COM, mujoco.mjtVisFlag.mjVIS_CONTACTPOINT, mujoco.mjtVisFlag.mjVIS_CONTACTFORCE,
                 mujoco.mjtVisFlag.mjVIS_ACTUATOR, mujoco.mjtVisFlag.mjVIS_JOINT, mujoco.mjtVisFlag.mjVIS_INERTIA,
                 mujoco.mjtVisFlag.mjVIS_PERTFORCE, mujoco.mjtVisFlag.mjVIS_CONSTRAINT):
        f[flag] = False
    names = [model.geom(i).name for i in range(model.ngeom)]
    hide = [i for i, n in enumerate(names) if n.endswith(("_w", "_k", "_z", "_x")) or n == "grid_marks"]
    model.geom_rgba[hide, 3] = 0.0


# ── trackway registration coloring (call BEFORE update_scene) ─────────────────
def update_trackway_colors(env, n_prints=18):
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
        visited = has_ticker and env.footprint_dwell_history.get(name, 0.0) > 0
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
    _, path_heading, _ = env.track.project(env.data.geom_xpos[env.model.geom("HIPS").id])
    midfoot = 0.5 * (foot_L[:2] + foot_R[:2])
    ahead = (com[:2] - midfoot) @ np.array([np.cos(path_heading), np.sin(path_heading)])
    dot_rgba = (0.10, 1.00, 0.20, 0.9) if ahead > 0.3 else (1.00, 0.20, 0.20, 0.9)
    _sphere(scene, [com[0], com[1], 0.03], 0.12, dot_rgba)
    _connector(scene, com, [com[0], com[1], 0.03], 0.01, (1.0, 1.0, 1.0, 0.4))


# ── 2D overlay: Froude verdict + chronogram (call AFTER add_height_overlay) ───
def _froude(env):
    v = env.path_speed()
    L = max(float(env.data.geom_xpos[env.model.geom("HIPS").id][2]), 0.1)
    # Smooth by simulated time (tau ~0.5 s) so the label doesn't flicker and
    # behaves the same however many frames are rendered per policy step.
    t = float(env.data.time)
    last_t = env.__dict__.get("_fr_t", None)
    ema = env.__dict__.get("_fr_ema", v)
    if last_t is None or t < last_t:
        ema = v                                        # first frame or env reset
    else:
        alpha = 1.0 - np.exp(-(t - last_t) / 0.475)
        ema = (1.0 - alpha) * ema + alpha * v
    env._fr_ema, env._fr_t = ema, t
    return (ema * ema) / (G * L), ema, L


def draw_readouts(frame, env, show_froude=True, show_chronogram=True,
                  show_minimap=False, origin=(1500, 70)):
    if show_froude:
        font = cv2.FONT_HERSHEY_DUPLEX
        x0, y0 = origin

        fr, v, L = _froude(env)
        running = fr > FR_RUN
        verdict = "RUN" if running else "WALK"
        vcolor = (0, 0, 255) if running else (0, 255, 0)   # matches HUD red/green convention

        def row(label, value, r, color=(255, 255, 255)):
            y = y0 + r * 28
            cv2.putText(frame, f"{label}: {value}", (x0, y), font, 0.6, color, 1)

        row("SPEED", f"{v:.2f} m/s ({v * 2.237:.1f} mph)", 0)
        row("FROUDE", f"{fr:.2f}", 1)
        row("GAIT", verdict, 2, vcolor)

    # a strip-shaped minimap owns the bottom edge, so the chronogram stacks above it;
    # a corner-box minimap sits bottom-right and leaves the chronogram in place
    if show_chronogram:
        strip = show_minimap and _minimap_layout(frame, env)[1]
        _draw_chronogram(frame, env, bottom_pad=250 if strip else 64)
    if show_minimap:
        draw_minimap(frame, env)
    return frame


def _targets_xy(env, n_prints=18):
    """Cached (n,2) array of the target footprint geom centers."""
    if not hasattr(env, "_fp_xy"):
        env._fp_xy = np.array([
            env.data.geom_xpos[env.model.geom(f"footprint{i}").id][:2]
            for i in range(1, n_prints + 1)
        ])
    return env._fp_xy


def _minimap_layout(frame, env, n_prints=18, pad_m=1.2):
    """Panel rect for the minimap and whether it is a bottom strip.
    Long, narrow trackways get the full-width bottom strip; curved ones get a
    box in the bottom-right corner shaped to the trackway, so it isn't squashed."""
    H, W = frame.shape[:2]
    T = _targets_xy(env, n_prints)
    span_x = np.ptp(T[:, 0]) + 2 * pad_m
    span_y = np.ptp(T[:, 1]) + 2 * pad_m
    strip_w, strip_h = int(0.88 * W), int(150 * H / 1080)
    if span_x / span_y >= strip_w / strip_h / 2:      # strip scale is at least half its width-limited scale
        return (int(0.06 * W), H - int(185 * H / 1080), strip_w, strip_h), True
    h = int(0.36 * H)
    w = min(int(h * span_x / span_y), int(0.45 * W))
    h = min(h, int(w * span_y / span_x)) if w == int(0.45 * W) else h
    margin = int(30 * H / 1080)
    return (W - w - margin, H - h - margin, w, h), False


def _path_headings(T):
    """Direction of travel at each print (radians, world frame), from its neighbours."""
    prev = np.vstack([T[:1], T[:-1]])
    nxt = np.vstack([T[1:], T[-1:]])
    d = nxt - prev
    return np.arctan2(d[:, 1], d[:, 0])


def draw_minimap(frame, env, n_prints=18, rect=None, pad_m=1.2, show_error=True):
    """
    Bird's-eye trackway panel.

      hollow ring  = target footprint geom (where it SHOULD land)
      filled dot   = where the foot ACTUALLY planted (the print it would leave)
      short line   = registration error, target -> actual
      dashed ring  = live foot position right now

    Left prints are odd (1,3,5...), right are even, matching the side
    convention used everywhere else in this module.
    """
    H, W = frame.shape[:2]
    if rect is None:
        rect, _ = _minimap_layout(frame, env, n_prints, pad_m)
    x0, y0, w, h = rect

    font = cv2.FONT_HERSHEY_DUPLEX
    L_col = (0, 220, 255)      # left  (same hues as the chronogram rows)
    R_col = (255, 140, 40)     # right
    HIT   = (120, 255, 120)

    T = _targets_xy(env, n_prints)
    xmin, xmax = T[:, 0].min() - pad_m, T[:, 0].max() + pad_m
    ymin, ymax = T[:, 1].min() - pad_m, T[:, 1].max() + pad_m
    span_x, span_y = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
    s = min(w / span_x, h / span_y)                   # true aspect (no lateral exaggeration)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)

    def tf(p):                                        # world (x,y) -> panel pixels
        px = x0 + w / 2 + (p[0] - cx) * s
        py = y0 + h / 2 - (p[1] - cy) * s             # flip so +y is up on screen
        return int(round(px)), int(round(py))

    x0c, y0c = max(x0, 0), max(y0, 0)                 # translucent panel so the scene shows through
    roi = frame[y0c:y0 + h, x0c:x0 + w]
    roi[:] = (0.25 * roi + 0.75 * 24).astype(frame.dtype)
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (90, 90, 90), 1)
    cv2.putText(frame, "TRACKWAY (top-down)", (x0 + 6, y0 - 6), font, 0.45, (200, 200, 200), 1)

    # trackway centreline (midpoints between consecutive prints), for lateral reference
    centre = np.vstack([T[:1], 0.5 * (T[:-1] + T[1:]), T[-1:]])
    cv2.polylines(frame, [np.array([tf(p) for p in centre], np.int32)], False, (70, 70, 70), 1, cv2.LINE_AA)

    r_t = max(int(0.22 * s), 4)                       # ~22 cm print, in pixels
    heading = _path_headings(T)

    # target prints, each pointing along the path (screen y is flipped, so negate the angle)
    for i in range(n_prints):
        side_col = L_col if (i + 1) % 2 == 1 else R_col
        poly = _footprint_polygon(tf(T[i]), r_t, heading_rad=-heading[i])
        cv2.polylines(frame, [poly], isClosed=True, color=side_col, thickness=1, lineType=cv2.LINE_AA)

    landings = _touchdowns(env)
    used = set()
    last_err = None

    for side, xy in landings:
        col = L_col if side == "Left" else R_col
        # pair each landing with the nearest UNUSED target of the correct side
        cand = [i for i in range(n_prints)
                if (("Left" if (i + 1) % 2 == 1 else "Right") == side) and i not in used]
        j = None
        if cand:
            d = [np.linalg.norm(T[i] - xy) for i in cand]
            k = int(np.argmin(d))
            if d[k] < 3.0:                            # only pair if plausibly the same print
                j = cand[k]
                used.add(j)
                last_err = d[k]

        if j is not None and show_error:
            cv2.line(frame, tf(T[j]), tf(xy), (200, 200, 200), 1)
            cv2.circle(frame, tf(T[j]), r_t, HIT, 1)  # registered target turns green
        cv2.circle(frame, tf(xy), max(r_t - 2, 2), col, -1)   # the print actually made

    # live feet
    for side in ("Left", "Right"):
        col = L_col if side == "Left" else R_col
        cv2.circle(frame, tf(_foot_xy(env, side)), max(r_t - 1, 3), col, 1)

    hits = len(used)
    txt = f"prints hit {hits}/{n_prints}"
    if last_err is not None:
        txt += f"   last err {last_err:.2f}m"
    cv2.putText(frame, txt, (x0 + w - 260, y0 - 6), font, 0.45, (200, 200, 200), 1)
    return frame

def _get_leg_chain(env, side):
    """Returns [hip, knee, ankle, toe] world positions for one leg,
    using joint anchors (accurate pivot points) plus the toe contact geom."""
    prefix = "L" if side == "Left" else "R"
    hip_joint = f"femur{prefix}_hip_joint2"
    knee_joint = f"tibia{prefix}_knee_joint"
    ankle_joint = f"metatarsal{prefix}_joint"
    toe_geom = "toe_3_1_L_z" if side == "Left" else "toe_3_1_R_x"

    hip = env.data.xanchor[env.model.joint(hip_joint).id].copy()
    knee = env.data.xanchor[env.model.joint(knee_joint).id].copy()
    ankle = env.data.xanchor[env.model.joint(ankle_joint).id].copy()
    toe = env.data.geom_xpos[env.model.geom(toe_geom).id].copy()
    return [hip, knee, ankle, toe]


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


def draw_gait_stroboscope(frame, env, rect=None, capture_every=3, max_frames=12):
    """
    Small stroboscopic side-view panel: overlays recent hip-knee-ankle-toe
    stick-figure snapshots for both legs, older frames faded, newest vivid --
    like a gymnast motion-capture diagram. Good for spotting shape/timing
    differences between legs that a single-number metric can hide.
    """
    H, W = frame.shape[:2]
    if rect is None:
        rect = (int(0.18 * W), 70, int(0.30 * W), 200)  # compact, top-right-ish
    x0, y0, w, h = rect

    strobe = env.__dict__.setdefault("_strobe_frames", deque(maxlen=max_frames))
    counter = env.__dict__.get("_strobe_counter", 0) + 1
    env._strobe_counter = counter

    if counter % capture_every == 0:
        strobe.append({
            "Left": _get_leg_chain(env, "Left"),
            "Right": _get_leg_chain(env, "Right"),
        })

    font = cv2.FONT_HERSHEY_DUPLEX
    bg = (24, 24, 24)
    L_full = (0, 220, 255)
    R_full = (255, 140, 40)

    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), bg, -1)
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (90, 90, 90), 1)
    cv2.putText(frame, "GAIT STROBOSCOPE (side view)",
                (x0 + 6, y0 - 6), font, 0.42, (200, 200, 200), 1)

    if len(strobe) < 2:
        return frame

    all_pts = np.concatenate(
        [chain for f in strobe for chain in (f["Left"], f["Right"])], axis=0
    )
    xmin, xmax = all_pts[:, 0].min(), all_pts[:, 0].max()
    zmin, zmax = all_pts[:, 2].min(), all_pts[:, 2].max()
    pad = 0.1
    span_x = max(xmax - xmin, 1e-6) * (1 + pad)
    span_z = max(zmax - zmin, 1e-6) * (1 + pad)
    s = min((w - 20) / span_x, (h - 30) / span_z)
    cx, cz = 0.5 * (xmin + xmax), 0.5 * (zmin + zmax)

    def tf(pt):
        px = x0 + w / 2 + (pt[0] - cx) * s
        pz = y0 + h - 15 - (pt[2] - cz) * s
        return int(round(px)), int(round(pz))

    def fade(base, t):
        return tuple(int(bg_c + (b_c - bg_c) * t) for bg_c, b_c in zip(bg, base))

    n = len(strobe)
    for i, snap in enumerate(strobe):
        t = 0.2 + 0.8 * (i / max(n - 1, 1))
        for side, base_col in (("Left", L_full), ("Right", R_full)):
            chain = snap[side]
            col = fade(base_col, t)
            pts2d = [tf(p) for p in chain]
            for j in range(len(pts2d) - 1):
                cv2.line(frame, pts2d[j], pts2d[j + 1], col, 2 if t > 0.7 else 1)
            for p in pts2d:
                cv2.circle(frame, p, 2, col, -1)

    cv2.putText(frame, "L", (x0 + 6, y0 + h - 4), font, 0.4, L_full, 1)
    cv2.putText(frame, "R", (x0 + 26, y0 + h - 4), font, 0.4, R_full, 1)

    return frame