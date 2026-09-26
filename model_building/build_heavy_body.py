"""Run from the hips_dont_lie folder:  uv run python model_building/build_heavy_body.py
Rescales trexml_GOLD22.xml to TARGET kg using Hutchinson et al. 2007 Table 3 segment fractions and
scales motor gears by the mass ratio. Change TARGET to rescale (e.g. to a published Samson estimate)."""
import mujoco, numpy as np, re, os, sys
SRC="trexml_GOLD22.xml"; DST="trexml_GOLD22_7500kg.xml"; TARGET=7500.0
x=open(SRC).read()
old=mujoco.MjModel.from_xml_path(SRC); OLD_TOTAL=old.body_mass[1:].sum()
# within-group split weights = bone-mesh volume (explicit geom masses stripped, density 1000)
tmp="_tmp_volume.xml"; open(tmp,"w").write(re.sub(r'(<geom\b[^>]*?)\s+mass="[\d.]+"',r"\1",x)); vol=mujoco.MjModel.from_xml_path(tmp); os.remove(tmp)
# Hutchinson et al. 2007 (J Theor Biol 246:660-680) Table 3, T. rex (MOR 555) body model, kg (sum 5451)
H07={"head":347.0,"neck":165.0,"trunk":2708.0,"tail":679.0,"thigh":500.0,"shank":172.0,"metatarsus":62.8,"pes":41.0}
scale=TARGET/5451.0
ARMS=30.0   # forelimbs are absent from H07; ~15 kg each, in line with Hutchinson et al. 2011 Table 5
G={"head":["skull"],"neck":["neck3","neck2","neck1"],"trunk":["HIPS","torso3","torso2","torso1"],"tail":[f"tail{i}" for i in range(1,7)],
   "thighL":["femurL"],"thighR":["femurR"],"shankL":["tibiaL"],"shankR":["tibiaR"],"metaL":["metatarsalL"],"metaR":["metatarsalR"],
   "pesL":["toe_3_1_L","toe_2_1_L","toe_4_1_L"],"pesR":["toe_2_1_R","toe_3_1_R","toe_4_1_R"],"arms":["ARMS"]}
T={"head":H07["head"]*scale,"neck":H07["neck"]*scale,"trunk":H07["trunk"]*scale-ARMS,"tail":H07["tail"]*scale,"arms":ARMS}
for s in "LR": T["thigh"+s]=H07["thigh"]*scale; T["shank"+s]=H07["shank"]*scale; T["meta"+s]=H07["metatarsus"]*scale; T["pes"+s]=H07["pes"]*scale
new_mass={}
for g,bodies in G.items():
    w=np.array([vol.body_mass[vol.body(b).id] for b in bodies]); w=w/w.sum()
    for b,f in zip(bodies,w): new_mass[b]=T[g]*f
assert set(new_mass)=={old.body(i).name for i in range(1,old.nbody)}, "unmapped bodies"
# explicit <inertial>: keep each body's current COM position & principal axes; scale inertia with mass
def fmt(v): return " ".join(f"{a:.6g}" for a in v)
for b,M in new_mass.items():
    i=old.body(b).id; k=M/old.body_mass[i]
    tag=f'<inertial pos="{fmt(old.body_ipos[i])}" quat="{fmt(old.body_iquat[i])}" mass="{M:.3f}" diaginertia="{fmt(old.body_inertia[i]*k)}"/>'
    m=re.search(r'(<body\b[^>]*\bname="%s"[^>]*>)'%re.escape(b),x); assert m and not m.group(1).endswith("/>"),b
    x=x[:m.end()]+"\n      "+tag+"   <!-- 7500 kg mass set: Hutchinson et al. 2007 Table 3 -->"+x[m.end():]
# motor strength scaled by the mass ratio
ratio=TARGET/OLD_TOTAL
def sg(m): return m.group(1)+f'{float(m.group(2))*ratio:.0f}"'
a0=x.index("<actuator>"); a1=x.index("</actuator>")
x=x[:a0]+re.sub(r'(<general\b[^>]*\bgear=")([\d.]+)"',sg,x[a0:a1])+x[a1:]
x=x.replace("<mujoco","<!-- Derived from trexml_GOLD22.xml: segment masses rescaled to 7500 kg (Hutchinson et al. 2007 Table 3 fractions,\n     split within each segment by bone-mesh volume), motor gears scaled by %.3f (mass ratio). -->\n<mujoco"%ratio,1)
open(DST,"w").write(x)
new=mujoco.MjModel.from_xml_path(DST)
print(f"old total {OLD_TOTAL:.0f} kg -> new total {new.body_mass[1:].sum():.0f} kg | gear ratio x{ratio:.3f}")
reg=lambda n:("head" if "skull" in n else "neck" if "neck" in n else "tail" if "tail" in n else "arms" if "arm" in n else "thighs" if "femur" in n else "shanks" if "tibia" in n else "feet" if ("metatars" in n or "toe" in n) else "trunk+hips")
for nm,mm in (("OLD",old),("NEW",new)):
    t={}; 
    for i in range(1,mm.nbody): t[reg(mm.body(i).name.lower())]=t.get(reg(mm.body(i).name.lower()),0)+mm.body_mass[i]
    tot=sum(t.values()); print(f"{nm}: "+" | ".join(f"{k} {v/tot*100:.1f}%" for k,v in sorted(t.items(),key=lambda z:-z[1])))
for nm,mm in (("OLD",old),("NEW",new)):
    d=mujoco.MjData(mm); mujoco.mj_forward(mm,d)
    hipx=(d.xanchor[mm.joint("femurL_hip_joint1").id][0]+d.xanchor[mm.joint("femurR_hip_joint1").id][0])/2
    print(f"{nm}: whole-body COM {d.subtree_com[1][0]-hipx:+.2f} m ahead of the hip joints, COM height {d.subtree_com[1][2]:.2f} m")
print("gears: hip", new.actuator_gear[new.actuator("femurL_hip_joint1").id,0], "knee", new.actuator_gear[new.actuator("tibiaL_knee_joint").id,0])
