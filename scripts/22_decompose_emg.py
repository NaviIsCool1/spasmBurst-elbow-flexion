#!/usr/bin/env python3
import argparse, os, subprocess, numpy as np, pandas as pd, matplotlib.pyplot as plt

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout, end="")
    if p.returncode != 0:
        raise SystemExit(p.returncode)

def ensure_theta(sub, trc_dir, theta_path):
    if os.path.exists(theta_path): return
    trc = os.path.join(trc_dir, sub + ".trc")
    if not os.path.exists(trc):
        raise SystemExit(f"[ERR] Missing TRC: {trc}")
    os.makedirs(os.path.dirname(theta_path), exist_ok=True)
    run(['python','scripts/02_trc_to_theta.py','--trc',trc,'--out',theta_path])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help="data/out/dev/<SUBJECT_PREFIX> (no suffix)")
    ap.add_argument('--trc_dir', default='data/spasticsim/work/trc')
    ap.add_argument('--theta_dir', default='data/spasticsim/work/ik')
    ap.add_argument('--vol_gain', type=float, default=0.6, help='voluntary strength for the demo')
    args = ap.parse_args()

    root = args.root
    sub  = os.path.basename(root)
    emg_sum_csv   = root + "__arm26_elbow_flex_emg.csv"
    labels_csv    = root + "__arm26_elbow_flex_labels.csv"
    if not (os.path.exists(emg_sum_csv) and os.path.exists(labels_csv)):
        raise SystemExit(f"[ERR] Missing EMG/labels:\n  {emg_sum_csv}\n  {labels_csv}")

    theta_path      = os.path.join(args.theta_dir, f"{sub}__theta.csv")
    reflex_only_csv = os.path.join(args.theta_dir, f"{sub}__reflex_only.csv")
    voluntary_only_csv = os.path.join(args.theta_dir, f"{sub}__voluntary_only.csv")

    ensure_theta(sub, args.trc_dir, theta_path)

    # Reflex-only: vol_gain=0, noise=0
    run(['python','scripts/11_reflex_from_trc.py',
         '--theta', theta_path, '--out', reflex_only_csv,
         '--subject_id', sub, '--vol_gain', '0', '--noise_rms', '0'])

    # Voluntary-only: zero reflex by setting kv=0 (gates still computed but no reflex drive)
    run(['python','scripts/11_reflex_from_trc.py',
         '--theta', theta_path, '--out', voluntary_only_csv,
         '--subject_id', sub, '--kv', '0', '--vol_gain', str(args.vol_gain), '--noise_rms', '0'])

    # Load all
    emg_sum = pd.read_csv(emg_sum_csv)[['time','emg_sum']]
    lab     = pd.read_csv(labels_csv)
    reflex  = pd.read_csv(reflex_only_csv)[['time','emg_sum']].rename(columns={'emg_sum':'emg_reflex'})
    volunt  = pd.read_csv(voluntary_only_csv)[['time','emg_sum']].rename(columns={'emg_sum':'emg_voluntary'})

    # Merge on time
    df = emg_sum.merge(reflex, on='time').merge(volunt, on='time')
    df['contraction'] = df['emg_reflex'] + df['emg_voluntary']

    # Print magnitudes
    def rms(x): x=np.asarray(x); return float(np.sqrt(np.mean(x**2)))
    print("\n[COMPONENT RMS]")
    print(f"  reflex-only   RMS: {rms(df['emg_reflex']):.3f}")
    print(f"  voluntary-only RMS: {rms(df['emg_voluntary']):.3f}")
    print(f"  contraction    RMS: {rms(df['contraction']):.3f}")

    # Plot
    fig = plt.figure(figsize=(11,4))
    ax  = plt.gca()
    ax.plot(df['time'], df['emg_reflex'],    '--', label='spasm (reflex-only)')
    ax.plot(df['time'], df['emg_voluntary'], ':',  label='voluntary-only')
    ax.plot(df['time'], df['contraction'],        label='contraction = reflex + voluntary')
    # Shade labels
    t = lab['time'].to_numpy(); y = lab['label'].to_numpy(int)
    d = np.diff(np.r_[0,y,0]); on=np.where(d== 1)[0]; off=np.where(d==-1)[0]-1
    for i_on,i_off in zip(on,off):
        ax.axvspan(t[i_on], t[i_off], alpha=0.25)
    ax.set_xlabel('time (s)'); ax.set_ylabel('EMG envelope (a.u.)'); ax.set_title(sub)
    ax.legend(loc='upper right'); fig.tight_layout()
    out = os.path.join('data/out/dev/qc_plots', f"{sub}__decompose.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150); plt.close(fig)
    print("[OK] wrote", out)

if __name__ == '__main__':
    main()
