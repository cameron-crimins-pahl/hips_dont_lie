# Offline checks for a joint-angle body: step response, free standing, torque-vs-PD smoothness.
# Run from the hips_dont_lie folder:  uv run python model_building/test_pd_body.py [pd_xml]   (SUMMARY=1 for short output)
import mujoco, numpy as np, re, sys, os
PD=sys.argv[1] if len(sys.argv)>1 else "trexml_GOLD22_7500kg_pd.xml"; TQ="trexml_GOLD22_7500kg.xml"
def pd_info(m):
    ids=[i for i in range(m.nu) if m.actuator_biastype[i]==mujoco.mjtBias.mjBIAS_AFFINE]
    lo=m.actuator_ctrlrange[ids,0]; hi=m.actuator_ctrlrange[ids,1]
    q0=np.array([m.qpos0[m.jnt_qposadr[m.actuator_trnid[i,0]]] for i in ids]); ref=np.clip(q0,lo,hi)
    return np.array(ids),lo,hi,ref
def to_ctrl(a,lo,hi,ref): return np.where(a>=0, ref+a*(hi-ref), ref+a*(ref-lo))
# ---------- 1. fixed-base step responses ----------
x=open(PD).read()
x=re.sub(r'\s*<joint name="root" type="free"[^>]*/>','',x); x=re.sub(r'\s*<general name="dummy_root_x"[^>]*/>','',x)
x=x.replace('<body name="HIPS" pos="0 0 3">','<body name="HIPS" pos="0 0 5.5">')
# welding HIPS to the world disables MuJoCo's parent-child contact filter, so restore it explicitly
_kids=[b for b in ("torso3","tail1","femurL","femurR")]
x=x.replace("</mujoco>","<contact>"+"".join(f'<exclude body1="HIPS" body2="{k}"/>' for k in _kids)+"</contact></mujoco>",1)
open("_fixed.xml","w").write(x); m=mujoco.MjModel.from_xml_path("_fixed.xml"); os.remove("_fixed.xml"); d=mujoco.MjData(m)
ids,lo,hi,ref=pd_info(m); rows=[]
for k,i in enumerate(ids):
    mujoco.mj_resetData(m,d); d.qpos[:]=m.qpos0; ctrl=ref.copy(); d.ctrl[ids]=ctrl
    j=m.actuator_trnid[i,0]; qa=m.jnt_qposadr[j]
    for _ in range(200): mujoco.mj_step(m,d)
    q_before=d.qpos[qa]; step=0.3*(hi[k]-lo[k])*(1 if hi[k]-ref[k]>=ref[k]-lo[k] else -1)
    ctrl[k]=ref[k]+step; d.ctrl[ids]=ctrl; tr=[]
    for _ in range(300): mujoco.mj_step(m,d); tr.append(d.qpos[qa])
    tr=np.array(tr)-q_before; final=tr[-40:].mean(); 
    over=max(0.0,(np.max(tr*np.sign(step))-abs(final)))/abs(step)*100
    t90=(np.argmax(np.abs(tr)>=0.9*abs(final))+1)*m.opt.timestep*1000
    osc=np.std(np.diff(tr[-100:]))/m.opt.timestep
    rows.append((m.actuator(i).name,np.degrees(step),np.degrees(step-final),over,t90,osc))
print("1) FIXED-BASE STEP RESPONSE (step = 30% of joint range, legs hanging, gravity on)")
print(f"{'joint':20s}{'step°':>7s}{'miss°':>7s}{'overshoot%':>11s}{'t90 ms':>8s}{'late jitter':>12s}")
if not os.environ.get("SUMMARY"):
    for r in rows: print(f"{r[0]:20s}{r[1]:7.1f}{r[2]:7.2f}{r[3]:11.1f}{r[4]:8.0f}{r[5]:12.4f}")
legs=[r for r in rows if any(k in r[0] for k in ("femur","tibia","metatars","toe"))]; ax=[r for r in rows if r not in legs]
print(f"   legs: t90 median {np.median([r[4] for r in legs]):.0f} ms, max {max(r[4] for r in legs):.0f} ms | spine/neck/tail: t90 median {np.median([r[4] for r in ax]):.0f} ms, max {max(r[4] for r in ax):.0f} ms")
print(f"   worst overshoot {max(r[3] for r in rows):.1f}% | slowest t90 {max(r[4] for r in rows):.0f} ms | worst miss {max(abs(r[2]) for r in rows):.2f}°")
# ---------- 2. free standing at the reference pose ----------
m=mujoco.MjModel.from_xml_path(PD); d=mujoco.MjData(m); ids,lo,hi,ref=pd_info(m); mujoco.mj_resetData(m,d); d.ctrl[ids]=ref
hip=m.body("HIPS").id; h=[];tilt=[]; err=[]; fell=None
for s in range(1000):
    mujoco.mj_step(m,d); z=d.xpos[hip][2]; R=d.xmat[hip].reshape(3,3); h.append(z); tilt.append(np.degrees(np.arccos(np.clip(R[2,2],-1,1))))
    qa=[m.jnt_qposadr[m.actuator_trnid[i,0]] for i in ids]; err.append(np.max(np.abs(d.qpos[qa]-ref)))
    if fell is None and (z<1.5 or tilt[-1]>45): fell=(s+1)*m.opt.timestep
print(f"\n2) FREE STANDING, all targets = standing pose: hip height {h[0]:.2f} -> {h[99]:.2f} (0.5 s) -> {h[-1]:.2f} m (5 s) | max tilt {max(tilt):.0f}° | "
      f"fell at {fell:.2f} s" if fell else f"\n2) FREE STANDING: hip height {h[0]:.2f} -> {h[99]:.2f} (0.5 s) -> {h[-1]:.2f} m (5 s) | max tilt {max(tilt):.0f}° | stayed up 5 s")
print(f"   max joint tracking error during first 0.5 s: {np.degrees(max(err[:100])):.1f}°")
# ---------- 3. same random commands: torque vs joint-angle ----------
def run(xml,pd,seed=1,steps=40):
    m=mujoco.MjModel.from_xml_path(xml); d=mujoco.MjData(m); mujoco.mj_resetData(m,d); rng=np.random.default_rng(seed)
    if pd: ids,lo,hi,ref=pd_info(m)
    P=[];V=[];ok=True
    for s in range(steps):
        a=rng.uniform(-1,1,m.nu)
        if pd: c=a.copy(); c[ids]=to_ctrl(a[ids],lo,hi,ref); d.ctrl[:]=c
        else: d.ctrl[:]=a
        for _ in range(10):
            mujoco.mj_step(m,d); P.append(np.r_[d.xpos[m.body("skull").id],d.xpos[m.body("tail6").id],d.xpos[m.body("toe_3_1_L").id]]); V.append(d.qvel[6:].copy())
            if not np.all(np.isfinite(d.qpos)): ok=False; break
        if not ok: break
    P=np.array(P); V=np.array(V); k=20; sm=np.array([P[max(0,i-k//2):i+k//2+1].mean(0) for i in range(len(P))])
    jit=np.sqrt(((P-sm)**2).reshape(len(P),3,3).sum(2).mean(0))*1000
    acc=np.abs(np.diff(V,axis=0)).mean()/m.opt.timestep
    return ok,jit,acc,np.abs(V).max()
print("\n3) SAME RANDOM COMMANDS FOR 2 s (a new random command every 50 ms), 3 seeds")
for label,xml,pd in (("torque control",TQ,False),("joint-angle control",PD,True)):
    res=[run(xml,pd,seed) for seed in (1,2,3)]
    jit=np.mean([r[1] for r in res],axis=0); acc=np.mean([r[2] for r in res])
    print(f"   {label:20s} stable={all(r[0] for r in res)} | jitter (<100 ms motion, mm): skull {jit[0]:.0f}, tail tip {jit[1]:.0f}, left foot {jit[2]:.0f} | mean joint accel {acc:.0f} rad/s² | peak joint speed {max(r[3] for r in res):.1f} rad/s")
