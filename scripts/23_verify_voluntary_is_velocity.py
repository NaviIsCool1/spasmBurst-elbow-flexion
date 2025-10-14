#!/usr/bin/env python3
import argparse, os, subprocess, numpy as np, pandas as pd, matplotlib.pyplot as plt

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout, end=""); p.check_returncode()

def lowpass_iir(x, fs, fc):
    if fc <= 0: return x.astype(float)
    rc = 1.0/(2*np.pi*fc); dt = 1.0/max(fs,1e-9); a = dt/(rc+dt)
    y = np.zeros_like(x, dtype=float)
    for i in range(1, len(x)):
        y[i] = y[i-1] + a*(x[i]-y[i-1])
    return y

def best_shift(a, b, max_samp=10):
    best_r, best_k = -1, 0
    for k in range(-max_samp, max_samp+1):
        if k < 0: r = np.corrcoef(a[-k:], b[:len(b)+k])[0,1]
        elif k > 0: r = np.corrcoef(a[:len(a)-k], b[k:])[0,1]
        else: r = np.corrcoef(a, b)[0,1]
        if np.isfinite(r) and r > best_r:
            best_r, best_k = r, k
    return best_k, best_r

def rankdata_np(x):
    x = np.asarray(x)
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    # tie-handling: average ranks for equal values
    vals = x[order]
    i = 0
    while i < len(x):
        j = i
        while j+1 < len(x) and vals[j+1] == vals[i]:
            j += 1
        avg = (i + j) / 2.0
        ranks[order[i:j+1]] = avg
        i = j + 1
    return ranks

def spearman_np(a, b):
    ra, rb = rankdata_np(a), rankdata_np(b)
    return float(np.corrcoef(ra, rb)[0,1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='data/out/dev/<SUBJECT_PREFIX> (no suffix)')
    ap.add_argument('--trc_dir', default='data/spasticsim/work/trc')
    ap.add_argument('--theta_dir', default='data/spasticsim/work/ik')
    ap.add_argument('--vol_gain', type=float, default=1.8)
    ap.add_argument('--vol_sat',  type=float, default=60.0)
    ap.add_argument('--coact_ratio', type=float, default=0.4)
    ap.add_argument('--lpf_hz', type=float, default=12.0)
    args = ap.parse_args()

    sub = os.path.basename(args.root)
    theta = os.path.join(args.theta_dir, f"{sub}__theta.csv")
    if not os.path.exists(theta):
        trc = os.path.join(args.trc_dir, sub + ".trc")
        os.makedirs(args.theta_dir, exist_ok=True)
        run(['python','scripts/02_trc_to_theta.py','--trc',trc,'--out',theta])

    vol_only = os.path.join(args.theta_dir, f"{sub}__vol_only_verify.csv")
    run(['python','scripts/11_reflex_from_trc.py',
         '--theta',theta,'--out',vol_only,'--subject_id',sub,
         '--kv','0','--vol_gain',str(args.vol_gain),'--vol_sat',str(args.vol_sat),
         '--coact_ratio',str(args.coact_ratio),'--noise_rms','0','--lpf_hz',str(args.lpf_hz)])

    th = pd.read_csv(theta); vo = pd.read_csv(vol_only)
    t = th['time'].to_numpy()
    dt = np.median(np.diff(t)); fs = 1.0/dt if dt>0 else 200.0
    speed = np.abs(th['dtheta_deg_s'].to_numpy())
    vol   = vo['emg_sum'].to_numpy()

    speed_lp  = lowpass_iir(speed, fs, args.lpf_hz)
    speed_map = np.tanh(speed / max(args.vol_sat,1e-6))
    speed_map_lp = lowpass_iir(speed_map, fs, args.lpf_hz)

    def nz(x): return (x - x.min()) / (np.ptp(x) + 1e-9)
    s_map  = nz(speed_map_lp)
    v_norm = nz(vol)

    r_raw   = float(np.corrcoef(nz(speed), v_norm)[0,1])
    r_map   = float(np.corrcoef(s_map, v_norm)[0,1])
    k, r_sh = best_shift(s_map, v_norm, max_samp=10)
    rho     = spearman_np(s_map, v_norm)

    print(f"[VERIFY] Pearson r (raw speed vs voluntary)        = {r_raw:.3f}")
    print(f"[VERIFY] Pearson r (matched path, no shift)       = {r_map:.3f}")
    print(f"[VERIFY] Pearson r (matched path, best shift k={k:+d}) = {r_sh:.3f}")
    print(f"[VERIFY] Spearman rho (matched path)              = {rho:.3f}")

    outdir = 'data/out/dev/qc_plots'; os.makedirs(outdir, exist_ok=True)
    fig = plt.figure(figsize=(10,3)); ax = plt.gca()
    ax.plot(t, s_map,  label='matched(|dθ/dt|) → tanh → LPF (norm)')
    ax.plot(t, v_norm, label='voluntary-only envelope (norm)')
    ax.set_xlabel('time (s)'); ax.legend(loc='upper right'); fig.tight_layout()
    p1 = os.path.join(outdir, f"{sub}__verify_voluntary_overlay_matched.png"); fig.savefig(p1, dpi=150); plt.close(fig)

    fig = plt.figure(figsize=(4,4)); ax = plt.gca()
    ax.scatter(s_map, v_norm, s=6, alpha=0.7)
    ax.set_xlabel('matched speed (norm)'); ax.set_ylabel('voluntary (norm)')
    ax.set_title(f"r={r_map:.3f}, r*={r_sh:.3f} (shift {k:+d})")
    fig.tight_layout()
    p2 = os.path.join(outdir, f"{sub}__verify_voluntary_scatter_matched.png"); fig.savefig(p2, dpi=150); plt.close(fig)
    print("[OK] wrote", p1, "and", p2)
if __name__ == '__main__':
    main()
