#!/usr/bin/env python3
import argparse, os, subprocess, numpy as np, pandas as pd, matplotlib.pyplot as plt

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout, end="")
    if p.returncode != 0: raise SystemExit(p.returncode)

def safe_read_bursts(path):
    if not os.path.exists(path) or os.path.getsize(path)==0:
        return pd.DataFrame(columns=['onset_s','offset_s'])
    try:
        df = pd.read_csv(path)
        # accept header-only as empty
        if df is None or len(df)==0: 
            return pd.DataFrame(columns=['onset_s','offset_s'])
        # keep only the columns we need if present
        cols = [c for c in ['onset_s','offset_s'] if c in df.columns]
        return df[cols] if cols else pd.DataFrame(columns=['onset_s','offset_s'])
    except Exception:
        # unreadable -> treat as empty
        return pd.DataFrame(columns=['onset_s','offset_s'])

def ensure_theta(sub, trc_dir, theta_path):
    if os.path.exists(theta_path): return
    trc = os.path.join(trc_dir, sub + ".trc")
    if not os.path.exists(trc):
        raise SystemExit(f"[ERR] Missing TRC: {trc}")
    os.makedirs(os.path.dirname(theta_path), exist_ok=True)
    run(['python','scripts/02_trc_to_theta.py','--trc',trc,'--out',theta_path])

def ensure_component(theta_path, out_csv, sub, kv, vol_gain, vol_sat, coact, noise, lpf_hz, vol_model=None, vol_lpf_hz=None):
    if os.path.exists(out_csv): return
    cmd = ['python','scripts/11_reflex_from_trc.py',
           '--theta', theta_path, '--out', out_csv,
           '--subject_id', sub,
           '--kv', str(kv), '--vol_gain', str(vol_gain), '--vol_sat', str(vol_sat),
           '--coact_ratio', str(coact), '--noise_rms', str(noise), '--lpf_hz', str(lpf_hz)]
    if vol_model:   cmd += ['--vol_model', vol_model]
    if vol_lpf_hz:  cmd += ['--vol_lpf_hz', str(vol_lpf_hz)]
    run(cmd)

def spans_from_labels(t, y):
    t = np.asarray(t); y = np.asarray(y, int)
    d = np.diff(np.r_[0, y, 0])
    on  = np.where(d== 1)[0]
    off = np.where(d==-1)[0] - 1
    return [(float(t[i]), float(t[j])) for i, j in zip(on, off)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='data/out/dev/<SUBJECT_PREFIX> (no suffix)')
    ap.add_argument('--trc_dir', default='data/spasticsim/work/trc')
    ap.add_argument('--theta_dir', default='data/spasticsim/work/ik')
    ap.add_argument('--out_dir', default='data/out/figs')
    ap.add_argument('--vol_model', default='linear')
    ap.add_argument('--vol_gain', type=float, default=3.0)
    ap.add_argument('--vol_sat',  type=float, default=80.0)
    ap.add_argument('--vol_lpf_hz', type=float, default=30.0)
    ap.add_argument('--coact_ratio', type=float, default=0.25)
    ap.add_argument('--reflex_lpf_hz', type=float, default=12.0)
    args = ap.parse_args()

    sub  = os.path.basename(args.root)
    theta_path = os.path.join(args.theta_dir, f"{sub}__theta.csv")
    emg_csv    = args.root + "__arm26_elbow_flex_emg.csv"
    labels_csv = args.root + "__arm26_elbow_flex_labels.csv"
    bursts_csv = args.root + "__arm26_elbow_flex_bursts.csv"

    if not (os.path.exists(emg_csv) and os.path.exists(labels_csv)):
        raise SystemExit(f"[ERR] Missing EMG/labels:\n  {emg_csv}\n  {labels_csv}")

    # ensure theta + components
    ensure_theta(sub, args.trc_dir, theta_path)
    reflex_only_csv   = os.path.join(args.theta_dir, f"{sub}__reflex_only_plot.csv")
    voluntary_only_csv= os.path.join(args.theta_dir, f"{sub}__voluntary_only_plot.csv")
    ensure_component(theta_path, reflex_only_csv, sub, kv=8.0, vol_gain=0,    vol_sat=args.vol_sat, coact=0.0,             noise=0, lpf_hz=args.reflex_lpf_hz, vol_model=args.vol_model, vol_lpf_hz=args.vol_lpf_hz)
    ensure_component(theta_path, voluntary_only_csv, sub, kv=0.0, vol_gain=args.vol_gain, vol_sat=args.vol_sat, coact=args.coact_ratio, noise=0, lpf_hz=args.reflex_lpf_hz, vol_model=args.vol_model, vol_lpf_hz=args.vol_lpf_hz)

    th   = pd.read_csv(theta_path)
    emg  = pd.read_csv(emg_csv)
    lab  = pd.read_csv(labels_csv)
    bur  = safe_read_bursts(bursts_csv)

    refx = pd.read_csv(reflex_only_csv)[['time','emg_sum']].rename(columns={'emg_sum':'emg_reflex'})
    vol  = pd.read_csv(voluntary_only_csv)[['time','emg_sum']].rename(columns={'emg_sum':'emg_voluntary'})

    df = th.merge(emg[['time','emg_sum']], on='time')\
           .merge(refx, on='time')\
           .merge(vol, on='time')\
           .merge(lab[['time','label']], on='time')
    df.rename(columns={'emg_sum':'emg_contraction'}, inplace=True)
    t = df['time'].to_numpy()

    os.makedirs(args.out_dir, exist_ok=True)
    out_png = os.path.join(args.out_dir, f"{sub}__summary.png")

    fig = plt.figure(figsize=(12,7))
    ax1 = fig.add_subplot(3,1,1)
    ax1.plot(t, df['emg_contraction'], label='EMG_sum (voluntary + spasm)')
    # shade our label windows
    for a,z in spans_from_labels(df['time'], df['label']):
        ax1.axvspan(a, z, color='C0', alpha=0.2)
    ax1.set_ylabel('EMG (a.u.)'); ax1.set_title(sub); ax1.legend(loc='upper right')

    ax2 = fig.add_subplot(3,1,2)
    ax2.plot(t, df['emg_reflex'],    '--', label='spasm (reflex-only)')
    ax2.plot(t, df['emg_voluntary'], ':',  label='voluntary-only')
    ax2.plot(t, df['emg_contraction'],     label='contraction', alpha=0.8)
    for a,z in spans_from_labels(df['time'], df['label']):
        ax2.axvspan(a, z, color='C0', alpha=0.12)
    ax2.set_ylabel('EMG (a.u.)'); ax2.legend(loc='upper right')

    ax3 = fig.add_subplot(3,1,3)
    ax3.plot(t, np.abs(df['dtheta_deg_s']), label='|dθ/dt| (deg/s)')
    ax3b = ax3.twinx()
    ax3b.plot(t, df['emg_contraction'], alpha=0.6, label='EMG_sum', linestyle='-')
    for a,z in spans_from_labels(df['time'], df['label']):
        ax3.axvspan(a, z, color='C0', alpha=0.08)
    ax3.set_xlabel('time (s)'); ax3.set_ylabel('|dθ/dt| (deg/s)'); ax3b.set_ylabel('EMG (a.u.)')

    # if we have reference bursts, draw them in red (optional)
    ref_b = f"data/external/spasticsim_ref/{sub}__bursts_spasticsim.csv"
    if os.path.exists(ref_b) and os.path.getsize(ref_b)>0:
        try:
            rb = pd.read_csv(ref_b)
            for a,z in rb[['onset_s','offset_s']].itertuples(index=False):
                for ax in (ax1,ax2,ax3):
                    ax.axvspan(float(a), float(z), color='C3', alpha=0.10)
        except Exception:
            pass

    fig.tight_layout(); fig.savefig(out_png, dpi=200); plt.close(fig)
    print("[OK] wrote", out_png)

if __name__ == '__main__':
    main()
