import os, glob, json, numpy as np, opensim as osim, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRC_DIR = os.path.expanduser("~/SpasmBurst/data/spasticsim/work/trc")
MODEL   = os.path.expanduser("~/SpasmBurst/opensim-models/Models/Arm26/arm26.osim")
OUTDIR  = os.path.expanduser("~/SpasmBurst/data/spasticsim/labeled")
os.makedirs(OUTDIR, exist_ok=True)

def run_ik(trc, model_path):
    tool = osim.InverseKinematicsTool()
    tool.set_model_file(model_path)
    tool.set_marker_file(trc)
    base = os.path.splitext(os.path.basename(trc))[0]
    mot  = os.path.join(OUTDIR, base + "_ik.mot")
    tool.set_output_motion_file(mot)
    tbl = osim.TimeSeriesTableVec3(trc)
    t0  = float(tbl.getIndependentColumn()[0]); t1 = float(tbl.getIndependentColumn()[-1])
    tool.setStartTime(t0); tool.setEndTime(t1)
    tool.run()
    return mot

def load_elbow_from_mot(mot):
    m = osim.TimeSeriesTable(mot)
    labels = [str(m.getColumnLabel(i)) for i in range(m.getNumColumns())]
    if 'r_elbow_flex' in labels:
        j = labels.index('r_elbow_flex')
    else:
        cand = [i for i,l in enumerate(labels) if ('elbow' in l.lower() and 'flex' in l.lower())]
        if not cand: raise RuntimeError(f"elbow flex coordinate not found in {labels}")
        j = cand[0]
    t = np.array(m.getIndependentColumn(), dtype=float)
    q = np.array([m.getRowAtIndex(k).to_numpy()[j] for k in range(m.getNumRows())], dtype=float)
    v = np.gradient(q, t)
    return t, q, v

def emg_from_velocity(t, v, rng, mas_level=None):
    # Randomized MAS-like reflex: gain, delay, threshold vary by MAS
    # MAS mapping (coarse): 0..4 (skip 1+) -> increasing gain & small delay
    if mas_level is None:
        mas_level = rng.integers(0, 5)
    # Base params
    K_V_base = [0.2, 0.4, 0.7, 1.0, 1.3][mas_level]
    TAU_base = [0.045, 0.040, 0.035, 0.030, 0.025][mas_level]
    TH_base  = [0.15, 0.12, 0.10, 0.08, 0.06][mas_level]  # rad/s threshold on fiber/joint velocity proxy

    # Light randomization per trial
    K_V = K_V_base * float(rng.uniform(0.9, 1.15))
    TAU = TAU_base * float(rng.uniform(0.9, 1.1))
    TH  = TH_base  * float(rng.uniform(0.85, 1.15))

    dt = np.median(np.diff(t)); dt = dt if dt>0 else 0.005
    # Reflex drive ~ max(0, K*(v-TH)), delayed by TAU
    ref = np.maximum(0.0, K_V*(v - TH))
    lagN = max(1, int(round(TAU/dt)))
    if lagN>0:
        ref = np.concatenate([np.zeros(lagN), ref[:-lagN]])

    # Twitch/impulse response to shape MUAP trains
    k = max(5, int(round(0.10/dt)))  # 100 ms kernel
    tt = np.arange(k)*dt
    twitch = np.exp(-tt/0.040) - np.exp(-tt/0.005)
    twitch = np.clip(twitch, 0, None)
    s = twitch.sum(); twitch = twitch/s if s>1e-12 else np.ones_like(tt)/len(tt)

    # Raw EMG-like (rectified-ish via nonlinearity)
    x_raw = np.convolve(ref, twitch, mode='same').astype(np.float32)
    # Add small colored noise
    noise = rng.normal(0, 0.02, size=x_raw.shape)
    x_raw = (x_raw + noise).astype(np.float32)

    # Envelope (RMS over 50 ms)
    win = max(1, int(round(0.050/dt)))
    ker = np.ones(win, dtype=float)/win
    x_env = np.sqrt(np.convolve(x_raw**2, ker, mode='same'))

    return ref.astype(np.float32), x_raw, x_env, dict(K_V=K_V, TAU=TAU, TH=TH, mas=mas_level)

def label_onsets(t, x_env):
    # Baseline from first 15% of trial
    n = len(x_env); nb = max(10, int(0.15*n))
    mu = float(np.median(x_env[:nb])); sig = float(np.median(np.abs(x_env[:nb]-mu))+1e-6)
    thr = mu + 4.0*sig
    above = x_env > thr
    # Hysteresis cleanup
    y = np.zeros_like(above, dtype=np.uint8)
    i = 0
    while i < n:
        if above[i]:
            j = i
            while j<n and above[j]: j+=1
            # only keep bursts >= 20 ms
            if (t[j-1]-t[i]) >= 0.020:
                y[i:j] = 1
            i = j
        else:
            i += 1
    # Pack events
    idx = np.flatnonzero(np.diff(np.pad(y.astype(int),(1,0)))==1)
    jdx = np.flatnonzero(np.diff(np.pad(y.astype(int),(0,1)))==-1)
    events = []
    for s,e in zip(idx,jdx):
        events.append({'start': float(t[s]), 'stop': float(t[e-1])})
    return y, events, dict(threshold=thr, baseline=mu, noise=sig)

def qc_plot(path, t, q, v, x_raw, x_env, y, events):
    plt.figure(figsize=(9,6))
    ax1 = plt.subplot(3,1,1)
    ax1.plot(t, np.rad2deg(q)); ax1.set_ylabel('Elbow angle [deg]'); ax1.grid(alpha=0.3)
    ax2 = plt.subplot(3,1,2, sharex=ax1)
    ax2.plot(t, np.rad2deg(v)); ax2.set_ylabel('Elbow vel [deg/s]'); ax2.grid(alpha=0.3)
    ax3 = plt.subplot(3,1,3, sharex=ax1)
    ax3.plot(t, x_raw, alpha=0.6, label='raw')
    ax3.plot(t, x_env, lw=1.5, label='env')
    ax3.fill_between(t, 0, y*x_env.max(), color='C3', alpha=0.2, step='pre', label='onset')
    for ev in events:
        ax3.axvspan(ev['start'], ev['stop'], color='C3', alpha=0.15)
    ax3.set_ylabel('EMG (a.u.)'); ax3.set_xlabel('Time [s]'); ax3.legend(); ax3.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()

def main():
    rng = np.random.default_rng(12345)
    trcs = sorted(glob.glob(os.path.join(TRC_DIR, "*.trc")))
    assert trcs, f"No TRC files in {TRC_DIR}"
    manifest = []
    for trc in trcs:
        base = os.path.splitext(os.path.basename(trc))[0]
        try:
            mot = run_ik(trc, MODEL)
            t,q,v = load_elbow_from_mot(mot)
            ref,x_raw,x_env, reflex_meta = emg_from_velocity(t, v, rng)
            y,events, thr_meta = label_onsets(t, x_env)
            rec = os.path.join(OUTDIR, f"{base}.npz")
            np.savez_compressed(rec,
                t=t.astype(np.float32), angle=q.astype(np.float32), angvel=v.astype(np.float32),
                ref=ref, x_raw=x_raw, x_env=x_env, y_onset=y.astype(np.uint8),
            )
            png = os.path.join(OUTDIR, f"{base}_qc.png")
            qc_plot(png, t,q,v, x_raw,x_env,y, events)
            meta = dict(file=os.path.basename(rec), png=os.path.basename(png),
                        n_onsets=int(y.sum()>0), events=events)
            meta.update(reflex_meta); meta.update(thr_meta)
            manifest.append(meta)
            print(f"[OK] {base}: bursts={len(events)} -> {rec}")
        except Exception as e:
            print(f"[FAIL] {base}: {e}")

    with open(os.path.join(OUTDIR, "manifest.jsonl"), "w") as fh:
        for m in manifest:
            fh.write(json.dumps(m)+"\n")
    print(f"[DONE] wrote {len(manifest)} records to {OUTDIR}")

if __name__ == "__main__":
    main()
