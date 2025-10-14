import os, json, numpy as np, opensim as osim
OUTDIR=os.path.expanduser("~/SpasmBurst/data/out/dev"); os.makedirs(OUTDIR, exist_ok=True)
K_V, TH_V, TAU, DT = 0.9, 0.0, 0.030, 0.001; ROM=np.deg2rad(60); VELS={"slow":20,"med":90,"fast":180}
MODEL=os.path.expanduser("~/SpasmBurst/opensim-models/Models/Arm26/arm26.osim")
if not os.path.isfile(MODEL):
    hits=os.popen("find ~/SpasmBurst/opensim-models -iname '*arm26*.osim' -print").read().strip().splitlines(); assert hits, "Arm26 model not found"; MODEL=hits[0]
def fv(mdl, st, musc="TRIlong"): return mdl.getMuscles().get(musc).getFiberVelocity(st)
def run_one(vel_deg_s=180, secs=2.5, tag="fast", U=80.0):
    m=osim.Model(MODEL); st0=m.initSystem(); m.getCoordinateSet().get("r_shoulder_elev").setLocked(st0, True)
    drv=osim.CoordinateActuator("r_elbow_flex"); drv.setName("drive_elbow"); drv.setOptimalForce(1000); drv.setMinControl(-1000); drv.setMaxControl(1000); m.addForce(drv)
    ctrl=osim.PrescribedController(); ctrl.addActuator(drv); ctrl.prescribeControlForActuator("drive_elbow", osim.Constant(float(U))); m.addController(ctrl)
    m.finalizeFromProperties(); st=m.initSystem()
    coord=m.getCoordinateSet().get("r_elbow_flex"); v=np.deg2rad(vel_deg_s); t_ramp=float(ROM/max(1e-6,v)); t_end=float(secs)
    mgr=osim.Manager(m); mgr.initialize(st)
    N=int(t_end/DT); tgrid=np.arange(N)*DT; lagN=max(1,int(TAU/DT)); buf=np.zeros(lagN,np.float32)
    ang=np.zeros(N,np.float32); angv=np.zeros(N,np.float32); act=np.zeros(N,np.float32); ref=np.zeros(N,np.float32); y=np.zeros(N,np.uint8)
    flipped=False; t=0.0
    for i in range(N):
        t += DT
        if (not flipped) and t>=t_ramp: ctrl.prescribeControlForActuator("drive_elbow", osim.Constant(0.0)); flipped=True
        st=mgr.integrate(t); m.realizeVelocity(st)
        ang[i]=coord.getValue(st); angv[i]=coord.getSpeedValue(st)
        r=max(0.0, K_V*(fv(m,st,"TRIlong")-TH_V)); buf=np.roll(buf,-1); buf[-1]=r; ref[i]=buf[0]; y[i]=1 if ref[i]>0 else 0
        act[i]=m.getMuscles().get("TRIlong").getActivation(st)
    win=max(1,int(0.050/DT)); x_raw=act.astype(np.float32); x_env=np.sqrt(np.convolve(x_raw**2, np.ones(win)/win, mode='same')); x_env+=0.02*np.random.randn(*x_env.shape)
    ev=[]; on=None
    for i in range(N):
        if y[i]==1 and on is None: on=i
        if y[i]==0 and on is not None: ev.append(dict(start=float(on*DT), stop=float(i*DT))); on=None
    if on is not None: ev.append(dict(start=float(on*DT), stop=float(N*DT)))
    meta=dict(model=os.path.basename(MODEL), vel_deg_s=vel_deg_s, ROM_deg=float(np.rad2deg(ROM)), delay_s=TAU, kv=K_V, dt=DT, joint="r_elbow_flex", muscle="TRIlong", tag=tag)
    idx=len([f for f in os.listdir(OUTDIR) if f.startswith("rec_")])
    np.savez_compressed(os.path.join(OUTDIR,f"rec_{idx:03d}.npz"), x_raw=x_raw, x_env=x_env.astype(np.float32), y_binary=y, angle=ang, angvel=angv, reflex=ref)
    with open(os.path.join(OUTDIR,"events.json"),"a") as fh: fh.write(json.dumps(dict(times=tgrid.tolist(), events=ev, meta=meta))+"\n")
for tag,vd in VELS.items(): run_one(vd, secs=2.5, tag=tag)
print("OK")
