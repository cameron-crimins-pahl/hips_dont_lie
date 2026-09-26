# Run from the hips_dont_lie folder:  uv run python model_building/build_pd_body.py [E_SAT] [ZETA]
"""trexml_GOLD22_7500kg.xml -> trexml_GOLD22_7500kg_pd.xml
Strength floor: every joint's max torque >= FLOOR x its static load (body level at the reference pose;
leg joints also carry the whole body in single support with the stance foot on the trackway midline).
PD gains: kp = max torque / min(E_SAT, half joint range); kv = ZETA x critical damping at the reference pose."""
import mujoco, numpy as np, re, sys, json
SRC="trexml_GOLD22_7500kg.xml"; DST="trexml_GOLD22_7500kg_pd.xml"
FLOOR=2.0; E_SAT=float(sys.argv[1]) if len(sys.argv)>1 else 0.3; ZETA=float(sys.argv[2]) if len(sys.argv)>2 else 1.0   # 1.0 chosen: smoothest, <5% overshoot (see test_pd_body.py)
m=mujoco.MjModel.from_xml_path(SRC); d=mujoco.MjData(m); mujoco.mj_resetData(m,d)
for j in range(m.njnt):                                   # reference pose: every hinge clipped into its range
    if m.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE and m.jnt_limited[j]:
        a=m.jnt_qposadr[j]; d.qpos[a]=np.clip(m.qpos0[a],*m.jnt_range[j])
mujoco.mj_forward(m,d)
W=m.body_mass.sum()*9.81; F=np.array([0,0,W])
def stance_torques(side):
    jn={"L":"toe_3_1_L","R":"toe_3_1_R"}[side]; ball=d.xanchor[m.joint(jn).id].copy(); ball[1]=0.0   # foot on the midline
    jacp=np.zeros((3,m.nv)); mujoco.mj_jac(m,d,jacp,None,ball,int(m.jnt_bodyid[m.joint(jn).id]))
    return d.qfrc_bias-jacp.T@F
cases=[d.qfrc_bias.copy(),stance_torques("L"),stance_torques("R")]
M=np.zeros((m.nv,m.nv)); mujoco.mj_fullM(m,d,M)
def load(j): return max(abs(c[m.jnt_dofadr[j]]) for c in cases)
leg=lambda n:any(k in n for k in ("femur","tibia","metatars"))
x=open(SRC).read(); a0=x.index("<actuator>"); a1=x.index("</actuator>"); act=x[a0:a1]; rows=[]
def seg_partner_load(name):                                 # newly powered tail joints: size to the heavier axis
    base=name.rsplit("_",1)[0]; return max(load(m.joint(base+"_joint1").id),load(m.joint(base+"_joint2").id))
def repl(mm):
    tag=mm.group(0); name=re.search(r'name="([^"]+)"',tag).group(1)
    if name=="dummy_root_x": return tag
    i=m.actuator(name).id; j=m.actuator_trnid[i,0]; G0=m.actuator_gear[i,0]; L=load(j)
    if "toe" in name: G=G0                                   # ball-of-foot support puts ~no load on the toes
    elif G0==0: G=FLOOR*seg_partner_load(name)
    else: G=max(G0,FLOOR*L)
    lo,hi=m.jnt_range[j]; Mii=M[m.jnt_dofadr[j],m.jnt_dofadr[j]]
    e=min(E_SAT,0.5*(hi-lo)); kp=G/e; kv=2*ZETA*np.sqrt(kp*Mii)
    rows.append(dict(name=name,old=G0,load=L,new=G,kp=kp,kv=kv,wdt=np.sqrt(kp/Mii)*m.opt.timestep,kvdt=kv*m.opt.timestep/Mii))
    return (f'<position name="{name}" joint="{m.joint(j).name}" kp="{kp:.6g}" kv="{kv:.6g}" '
            f'ctrlrange="{lo:.6g} {hi:.6g}" forcerange="{-G:.6g} {G:.6g}"/>')
act=re.sub(r'<general\b[^>]*/>',repl,act); x=x[:a0]+act+x[a1:]
assert 'integrator="RK4"' in x
x=x.replace('integrator="RK4"','integrator="implicitfast"',1)   # PD damping must be integrated implicitly (see header)
x=x.replace("<mujoco",f"<!-- Joint-angle (PD) control. Max torque = max(mass-ratio-scaled gear, {FLOOR} x static load); tail4/tail5 newly powered.\n     kp = max torque / min({E_SAT} rad, half joint range); kv = {ZETA} x critical damping at the reference pose.\n     integrator=implicitfast: joint chains have tiny effective inertias, so explicit RK4 cannot integrate this damping stably. -->\n<mujoco",1)
open(DST,"w").write(x); json.dump(rows,open("model_building/pd_strength_table.json","w"),indent=1)
mm=mujoco.MjModel.from_xml_path(DST)
print(f"wrote {DST}: {int(np.sum(mm.actuator_biastype==mujoco.mjtBias.mjBIAS_AFFINE))} PD actuators | body weight {W/1000:.1f} kN")
print(f"{'joint':20s}{'scaled':>9s}{'load':>9s}{'new max':>9s}   (N·m)")
for r in rows:
    if r["new"]!=r["old"]: print(f"{r['name']:20s}{r['old']:9.0f}{r['load']:9.0f}{r['new']:9.0f}  x{r['new']/r['old'] if r['old'] else float('inf'):.1f}")
w=max(rows,key=lambda r:r["wdt"]); v=max(rows,key=lambda r:r["kvdt"])
print(f"unchanged: {sum(r['new']==r['old'] for r in rows)} joints | integrator margins (RK4 limit ~2.8): omega*dt {w['wdt']:.2f} ({w['name']}), kv*dt/M {v['kvdt']:.2f} ({v['name']})")
