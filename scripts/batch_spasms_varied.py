import os, json, numpy as np, opensim as osim
from math import pi, sin
ROOT=os.path.expanduser('~/SpasmBurst/data/out'); os.makedirs(ROOT, exist_ok=True)
DT=0.001

MAS = {"0":(0.2,0.030),"1":(0.5,0.030),"1p":(0.7,0.030),
       "2":(0.9,0.027),"3":(1.2,0.024),"4":(1.6,0.020)}
VELS = {"slow":20,"med":90,"fast":180}
ROMS = {"small":30,"med":60,"large":90}
MUSCLES = ["TRIlong","BIClong"]
REPS=2

def fib_vel(mdl, st, name): return mdl.getMuscles().get(name).getFiberVelocity(st)

def run_one(model, muscle, kv, dly, v_deg_s, rom_deg, secs, clonus=False, f_clonus=6.5, amp=40.0, seed=0):
    rng=np.random.default_rng(seed)
    kv *= rng.uniform(0.85,1.15); dly=max(0.010, dly*rng.uniform(0.9,1.1))
    U0=amp*rng.uniform(0.8,1.2)
    ROM=rom_deg*pi/180.0; v=v_deg_s*pi/180.0; t_ramp=float(ROM/max(1e-6,v)); t_end=secs

    m=osim.Model(model); st0=m.initSystem()
    m.getCoordinateSet().get("r_shoulder_elev").setLocked(st0, True)
    drv=osim.CoordinateActuator("r_elbow_flex"); drv.setName("drive_elbow")
    drv.setOptimalForce(1500); drv.setMinControl(-1500); drv.setMaxControl(1500)
    m.addForce(drv)
    ctrl=osim.PrescribedController(); ctrl.addActuator(drv)
    ctrl.prescribeControlForActuator("drive_elbow", osim.Constant(0.0))
    m.addController(ctrl)
    m.finalizeFromProperties(); st=m.initSystem()
    coord=m.getCoordinateSet().get("r_elbow_flex")
    mgr=osim.Manager(m); mgr.initialize(st)

    N=int(t_end/DT); lagN=max(1,int(dly/DT)); buf=np.zeros(lagN,np.float32)
    ang=np.zeros(N,np.float32); angv=np.zeros(N,np.float32)
    ref=np.zeros(N,np.float32); y=np.zeros(N,np.uint8)
    t=0.0; flipped=False; started=False; t0_cl=None; t_start=float(np.random.uniform(0.2,0.8))
    for i in range(N):
        t+=DT
        if (not started) and t>=t_start:
            ctrl.prescribeControlForActuator("drive_elbow", osim.Constant(float(U0)))
            started=True
        if started and (not flipped) and (t >= t_start + t_ramp):
            ctrl.prescribeControlForActuator("drive_elbow", osim.Constant(0.0))
            flipped=True; t0_cl=t
        if flipped and clonus:
            phase = 2*np.pi*f_clonus*(t - t0_cl)
            Uosc = U0*0.6*sin(phase)
            ctrl.prescribeControlForActuator("drive_elbow", osim.Constant(float(Uosc)))
        st=mgr.integrate(t); m.realizeVelocity(st)
        ang[i]=coord.getValue(st); angv[i]=coord.getSpeedValue(st)
        r=max(0.0, kv*float(fib_vel(m,st,muscle)))
        buf=np.roll(buf,-1); buf[-1]=r; ref[i]=buf[0]; y[i]=1 if ref[i]>0 else 0

    # --- EMG-like from reflex ---
    win=max(1,int(0.050/DT))
    ref_n = ref/(ref.max()+1e-6)
    k = max(3,int(0.1/DT)); tker = np.arange(k)*DT
    twitch = np.exp(-tker/0.040) - np.exp(-tker/0.005)
    twitch = np.clip(twitch,0,None); twitch/=twitch.sum()+1e-9
    x_raw = np.convolve(ref_n, twitch, mode='same').astype(np.float32)
    x_env = np.sqrt(np.convolve(x_raw**2, np.ones(win)/win, mode='same'))
    x_env += 0.01*np.random.randn(*x_env.shape)

    return dict(
        arr=dict(x_raw=x_raw, x_env=x_env.astype(np.float32), y_binary=y,
                 angle=ang, angvel=angv, reflex=ref),
        meta=dict(muscle=muscle, kv=float(kv), delay_s=float(dly),
                  vel_deg_s=v_deg_s, rom_deg=rom_deg, dt=DT,
                  clonus=bool(clonus), f_clonus=float(f_clonus), U0=float(U0),
                  t_ramp=float(t_ramp), t_start=float(t_start))
    )

# --- locate model ---
MODEL=os.path.expanduser('~/SpasmBurst/opensim-models/Models/Arm26/arm26.osim')
if not os.path.isfile(MODEL):
    hits=os.popen("find ~/SpasmBurst/opensim-models -iname '*arm26*.osim' -print").read().strip().splitlines()
    MODEL=hits[0]

# --- splits & generation ---
rng=np.random.default_rng(42)
grid=[(mas,vtag,rtag,musc,rep) for mas in MAS for vtag in VELS for rtag in ROMS for musc in MUSCLES for rep in range(REPS)]
rng.shuffle(grid)
n=len(grid); cut1=int(0.7*n); cut2=int(0.85*n)
splits={'train':grid[:cut1],'val':grid[cut1:cut2],'test':grid[cut2:]}
manifest=[]

for split, items in splits.items():
    outdir=os.path.join(ROOT, split); os.makedirs(outdir, exist_ok=True)
    for i,(mas,vtag,rtag,musc,rep) in enumerate(items):
        kv,delay = MAS[mas]; vel=VELS[vtag]; rom=ROMS[rtag]
        cl = (mas in ['3','4']) or (vtag=='fast')
        rec=f"rec_{i:03d}.npz"; p=os.path.join(outdir, rec)
        pack=run_one(MODEL, musc, kv, delay, vel, rom, secs=2.5,
                     clonus=cl, f_clonus=rng.uniform(5.0,8.0),
                     seed=int(rng.integers(1e9)))
        np.savez_compressed(p, **pack['arr'])
        entry=dict(split=split, file=rec, mas=mas, velocity=vtag, rom=rtag,
                   rep=rep, **pack['meta'])
        manifest.append(entry)

with open(os.path.join(ROOT,"MANIFEST.json"),"w") as f:
    json.dump(manifest,f,indent=2)
print("OK", len(manifest), "records")
