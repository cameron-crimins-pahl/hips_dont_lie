# Run from the hips_dont_lie folder:  uv run python model_building/build_sue_body.py [--curved]
"""trexml_GOLD22_7500kg_pd_straight.xml -> trexml_GOLD22_sue_pd_straight.xml  (--curved: the curved-trackway pair)

The paper's body with Sue's (FMNH PR 2081) proportions where they differ from it, for showing what a body built on
the most complete adult would do. Everything else (legs, joints, joint ranges, trackway, contacts, integrator) is
the paper's, so the two differ only in the three ways below.

1. Torso length. The paper's body takes its torso from MOR 555, whose gleno-acetabular distance (GAD, shoulder to hip
   joint) Hutchinson et al. (2011, PLoS ONE 6:e26037, Table 3) single out as anomalous: 0.157 of body length against
   0.211-0.225 in the other adults. Sue's is 0.225 x 12.29 m = 2.77 m. The three trunk segments are stretched front
   to back, about the trunk's rear joint (torso3), until the shoulder (the top of the forelimbs) is 2.77 m ahead of
   the hip joints; the forelimbs ride forward with the shoulder, and the neck and head move forward by what the
   trunk gained. The legs, hips and tail are untouched: Sue's, Scotty's and MOR 555's limb bones differ by 1-4%
   (Persons et al. 2019, Anat Rec, Table 1).
2. Mass. Hutchinson et al. (2011) Tables 4-5, Sue's minimal model, segment by segment (their limb segments are both
   limbs together: they sum with the axial segments to Table 6's totals). As for the 7500 kg body, each segment's
   mass is split among its bodies by bone-mesh volume, and each body keeps its mesh's centre of mass and principal
   axes, with inertia scaled to its mass.
3. Strength, by build_pd_body.py's rule: every joint's maximum torque = max(the 7500 kg body's mass-scaled gear x
   Sue/7500 kg, 2 x its static load in this body); kp = max torque / min(0.3 rad, half joint range); kv = 1.0 x
   critical damping at the reference pose (pd_strength_table.json holds the 7500 kg body's figures).
"""
import json, os, re, sys
import mujoco
import numpy as np

CURVED = "--curved" in sys.argv
SRC = "trexml_GOLD22_7500kg_pd.xml" if CURVED else "trexml_GOLD22_7500kg_pd_straight.xml"
DST = SRC.replace("7500kg", "sue")
TABLE_7500 = "model_building/pd_strength_table.json"
TABLE_SUE = "model_building/pd_strength_table_sue.json"

SUE_GAD = 0.225 * 12.29          # m, Hutchinson et al. 2011 Table 3 (GAD/body length x body length)
SUE = {"head": 392.0, "neck": 504.0, "trunk": 5560.0, "tail": 1171.0, "arms": 11.0,       # kg, Tables 4-5,
       "thigh": 1287.0 / 2, "shank": 407.0 / 2, "foot": 123.0 / 2}                     # minimal model
META_SHARE = 62.8 / (62.8 + 41.0)  # the foot split metatarsus : toes as in the 7500 kg body (Hutchinson et al. 2007)
FLOOR, E_SAT, ZETA = 2.0, 0.3, 1.0  # build_pd_body.py's settings
TRUNK = ("torso3", "torso2", "torso1")
FORE = ("neck3", "neck2", "neck1", "skull")
G = {"head": ["skull"], "neck": ["neck3", "neck2", "neck1"], "trunk": ["HIPS", *TRUNK], "arms": ["ARMS"],
     "tail": [f"tail{i}" for i in range(1, 7)]}
for s in "LR":
    G["thigh" + s] = [f"femur{s}"]; G["shank" + s] = [f"tibia{s}"]; G["meta" + s] = [f"metatarsal{s}"]
    G["pes" + s] = [f"toe_{t}_1_{s}" for t in (2, 3, 4)]


def compile_text(text):
    tmp = "_tmp_sue.xml"
    open(tmp, "w").write(text)
    try:
        return mujoco.MjModel.from_xml_path(tmp)
    finally:
        os.remove(tmp)


def fmt(v): return " ".join(f"{a:.6g}" for a in v)


x = open(SRC).read()
old = mujoco.MjModel.from_xml_path(SRC); od = mujoco.MjData(old); mujoco.mj_forward(old, od)
OLD_TOTAL = old.body_mass.sum()

# --- 1. torso length ------------------------------------------------------------------------------------------------
hip_x = od.xanchor[old.joint("femurL_hip_joint1").id][0]
xa = od.xanchor[old.joint("torso3_joint1").id][0]          # the stretch is about the trunk's rear joint
neck_x = od.xanchor[old.joint("neck3_joint1").id][0]
g = old.geom("ARMS").id; mid = old.geom_dataid[g]
V = old.mesh_vert[old.mesh_vertadr[mid]:old.mesh_vertadr[mid] + old.mesh_vertnum[mid]] @ od.geom_xmat[g].reshape(3, 3).T + od.geom_xpos[g]
glenoid_x = V[V[:, 2] > V[:, 2].max() - 0.15, 0].mean()   # the shoulder: the top of the forelimbs
k = (hip_x + SUE_GAD - xa) / (glenoid_x - xa)
L = lambda v: xa + k * (v - xa)
arm_shift, fore_shift = L(glenoid_x) - glenoid_x, L(neck_x) - neck_x

for name in TRUNK:                                        # meshes are in world coordinates (bodies at the origin)
    x, n = re.subn(rf'(<mesh name="{name}"[^>]*?)\s*/>', rf'\1 scale="{k:.6g} 1 1"/>', x); assert n == 1, name
    x, n = re.subn(rf'(<geom name="{name}" type="mesh" mesh="{name}")\s*/>', rf'\1 pos="{xa * (1 - k):.6g} 0 0"/>', x); assert n == 1, name


def move_joint_x(text, joint, f):
    def rep(mm):
        p = [float(v) for v in mm.group(2).split()]
        return f'{mm.group(1)}{p[0] if f is None else f(p[0]):.6g} {p[1]:.6g} {p[2]:.6g}"'
    text, n = re.subn(rf'(<joint name="{joint}" pos=")([^"]+)"', rep, text); assert n == 1, joint
    return text


for j in ("torso2_joint1", "torso2_joint2", "torso1_joint1", "torso1_joint2"):
    x = move_joint_x(x, j, L)
for b in ("neck3", "neck2", "neck1", "skull"):
    for j in (1, 2):
        x = move_joint_x(x, f"{b}_joint{j}", lambda v: v + fore_shift)
x, n = re.subn(r'(<geom name="ARMS" [^>]*?)\s*/>', rf'\1 pos="{arm_shift:.6g} 0 0"/>', x); assert n == 1
for name in ("neck3", "neck2", "skull"):
    x, n = re.subn(rf'(<geom name="{name}" [^>]*?)\s*/>', rf'\1 pos="{fore_shift:.6g} 0 0"/>', x); assert n == 1, name
x, n = re.subn(r'(<geom type="mesh" [^>]*mesh="neck1")\s*/>', rf'\1 pos="{fore_shift:.6g} 0 0"/>', x); assert n == 1

# --- 2. mass ----------------------------------------------------------------------------------------------------------
x = re.sub(r"\n\s*<inertial [^>]*/>[^\n]*", "", x)        # mesh volumes, centres and axes of the reshaped body
vol = compile_text(re.sub(r'(<geom\b[^>]*?)\s+mass="[\d.]+"', r"\1", x))
T = {"head": SUE["head"], "neck": SUE["neck"], "trunk": SUE["trunk"], "tail": SUE["tail"], "arms": SUE["arms"]}
for s in "LR":
    T["thigh" + s] = SUE["thigh"]; T["shank" + s] = SUE["shank"]
    T["meta" + s] = SUE["foot"] * META_SHARE; T["pes" + s] = SUE["foot"] * (1 - META_SHARE)
new_mass = {}
for grp, bodies in G.items():
    w = np.array([vol.body_mass[vol.body(b).id] for b in bodies]); w /= w.sum()
    new_mass.update({b: T[grp] * f for b, f in zip(bodies, w)})
assert set(new_mass) == {old.body(i).name for i in range(1, old.nbody)}, "unmapped bodies"
for b, M in new_mass.items():
    i = vol.body(b).id; s = M / vol.body_mass[i]
    tag = (f'<inertial pos="{fmt(vol.body_ipos[i])}" quat="{fmt(vol.body_iquat[i])}" mass="{M:.3f}" '
           f'diaginertia="{fmt(vol.body_inertia[i] * s)}"/>   <!-- Sue: Hutchinson et al. 2011 Tables 4-5, minimal model -->')
    mm = re.search(rf'(<body\b[^>]*\bname="{re.escape(b)}"[^>]*>)', x); assert mm, b
    x = x[:mm.end()] + "\n      " + tag + x[mm.end():]
NEW_TOTAL = sum(new_mass.values()); ratio = NEW_TOTAL / OLD_TOTAL

# --- 3. strength (build_pd_body.py's rule) -----------------------------------------------------------------------------
m = compile_text(x); d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
for j in range(m.njnt):
    if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE and m.jnt_limited[j]:
        a = m.jnt_qposadr[j]; d.qpos[a] = np.clip(m.qpos0[a], *m.jnt_range[j])
mujoco.mj_forward(m, d)
W = m.body_mass.sum() * 9.81; F = np.array([0, 0, W])


def stance(side):
    jn = {"L": "toe_3_1_L", "R": "toe_3_1_R"}[side]; ball = d.xanchor[m.joint(jn).id].copy(); ball[1] = 0.0
    jacp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jacp, None, ball, int(m.jnt_bodyid[m.joint(jn).id]))
    return d.qfrc_bias - jacp.T @ F


cases = [d.qfrc_bias.copy(), stance("L"), stance("R")]
Mfull = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, Mfull)
load = lambda j: max(abs(c[m.jnt_dofadr[j]]) for c in cases)
base = {r["name"]: r["old"] for r in json.load(open(TABLE_7500))}   # the 7500 kg body's mass-scaled gears
rows = []


def repl(mm):
    tag = mm.group(0); name = re.search(r'name="([^"]+)"', tag).group(1)
    i = m.actuator(name).id; j = m.actuator_trnid[i, 0]; G0 = base[name] * ratio
    if "toe" in name: Gn = G0
    elif base[name] == 0:
        b = name.rsplit("_", 1)[0]; Gn = FLOOR * max(load(m.joint(b + "_joint1").id), load(m.joint(b + "_joint2").id))
    else: Gn = max(G0, FLOOR * load(j))
    lo, hi = m.jnt_range[j]; Mii = Mfull[m.jnt_dofadr[j], m.jnt_dofadr[j]]
    e = min(E_SAT, 0.5 * (hi - lo)); kp = Gn / e; kv = 2 * ZETA * np.sqrt(kp * Mii)
    rows.append(dict(name=name, old=G0, load=load(j), new=Gn, kp=kp, kv=kv))
    return (f'<position name="{name}" joint="{m.joint(j).name}" kp="{kp:.6g}" kv="{kv:.6g}" '
            f'ctrlrange="{lo:.6g} {hi:.6g}" forcerange="{-Gn:.6g} {Gn:.6g}"/>')


a0, a1 = x.index("<actuator>"), x.index("</actuator>")
x = x[:a0] + re.sub(r'<position\b[^>]*/>', repl, x[a0:a1]) + x[a1:]
x = x.replace("<mujoco", (
    f"<!-- Sue (FMNH PR 2081) variant of {SRC}, written by model_building/build_sue_body.py:\n"
    f"     trunk stretched x{k:.3f} front to back about torso3's joint (shoulder {SUE_GAD:.2f} m ahead of the hips, Hutchinson\n"
    f"     et al. 2011 Table 3), forelimbs +{arm_shift:.3f} m, neck and head +{fore_shift:.3f} m; segment masses from their\n"
    f"     Tables 4-5 (Sue, minimal model), {NEW_TOTAL:.0f} kg; strength by build_pd_body.py's rule. -->\n<mujoco"), 1)
open(DST, "w").write(x)
if not CURVED: json.dump(rows, open(TABLE_SUE, "w"), indent=1)

# --- report ---------------------------------------------------------------------------------------------------------------
n = mujoco.MjModel.from_xml_path(DST); nd = mujoco.MjData(n); mujoco.mj_forward(n, nd)
assert (n.nu, n.njnt, n.nbody, n.nq) == (old.nu, old.njnt, old.nbody, old.nq), "the body's joints or actuators changed"
com = (n.body_mass[:, None] * nd.xipos).sum(0) / n.body_mass.sum()


def x_extent(model, data, body):
    lo, hi = 1e9, -1e9
    for gi in range(model.ngeom):
        if model.geom_bodyid[gi] != model.body(body).id or model.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH: continue
        mi = model.geom_dataid[gi]
        P = model.mesh_vert[model.mesh_vertadr[mi]:model.mesh_vertadr[mi] + model.mesh_vertnum[mi]] @ data.geom_xmat[gi].reshape(3, 3).T + data.geom_xpos[gi]
        lo, hi = min(lo, P[:, 0].min()), max(hi, P[:, 0].max())
    return lo, hi


length = x_extent(n, nd, "skull")[1] - x_extent(n, nd, "tail6")[0]
print(f"wrote {DST}")
print(f"  trunk x{k:.3f}: shoulder {L(glenoid_x) - hip_x:.2f} m ahead of the hips (was {glenoid_x - hip_x:.2f}); forelimbs +{arm_shift:.2f} m, "
      f"neck and head +{fore_shift:.2f} m; body length {length:.2f} m (Sue's mount 12.29)")
print(f"  mass {NEW_TOTAL:.0f} kg (was {OLD_TOTAL:.0f}); centre of mass {com[0] - hip_x:+.2f} m ahead of the hips, "
      f"{com[2] - nd.xanchor[n.joint('femurL_hip_joint1').id][2]:+.2f} m up (Sue's minimal model: +0.80, -0.36)")
for grp in ("head", "neck", "trunk", "tail", "arms"):
    print(f"    {grp:6s} {sum(new_mass[b] for b in G[grp]):7.0f} kg  {100 * sum(new_mass[b] for b in G[grp]) / NEW_TOTAL:5.1f}%")
legs = sum(new_mass[b] for gname in G if gname[:-1] in ("thigh", "shank", "meta", "pes") for b in G[gname])
print(f"    legs   {legs:7.0f} kg  {100 * legs / NEW_TOTAL:5.1f}%")
up = [r for r in rows if r["new"] > r["old"] * 1.0001]
print(f"  strength: {len(rows) - len(up)} joints at the mass-scaled gear (x{ratio:.3f}), {len(up)} raised to 2 x static load:")
for r in up:
    print(f"    {r['name']:20s} {r['old']:9.0f} -> {r['new']:9.0f} N m")
