#!/usr/bin/env python3
import argparse, os, subprocess, pandas as pd, numpy as np, matplotlib.pyplot as plt

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout, end="")
    if p.returncode != 0:
        raise SystemExit(p.returncode)

def spans_from_labels(t, y):
    t = np.asarray(t); y = np.asarray(y, int)
    d = np.diff(np.r_[0, y, 0])
    on  = np.where(d== 1)[0]
    off = np.where(d==-1)[0] - 1
    return [(float(t[i]), float(t[j])) for i, j in zip(on, off)]

def ensure_theta(sub, trc_dir, theta_path):
    if os.path.exists(theta_path): return
    trc = os.path.join(trc_dir, sub + ".trc")
    if not os.path.exists(trc):
        raise SystemExit(f"[ERR] Missing TRC: {trc}")
    os.makedirs(os.path.dirname(theta_path), exist_ok=True)
    run(['python','scripts/02_trc_to_theta.py','--trc',trc,'--out',theta_path])

def ensure_reflex_only(sub, theta_path, reflex_only_csv):
    if os.path.exists(reflex_only_csv): return
    os.makedirs(os.path.dirname(reflex_only_csv), exist_ok=True)
    # reflex-only = voluntary OFF by setting vol_gain=0 and noise_rms=0
    run(['python','scripts/11_reflex_from_trc.py',
         '--theta', theta_path,
         '--out',   reflex_only_csv,
         '--subject_id', sub,
         '--vol_gain', '0', '--noise_rms', '0'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True,
        help="Subject root in data/out/dev (no suffix). Example: data/out/dev/Paciente9_..._BaseAnimation")
    ap.add_argument('--trc_dir', default='data/spasticsim/work/trc')
    ap.add_argument('--theta_dir', default='data/spasticsim/work/ik')
    ap.add_argument('--out_png', default='')
    args = ap.parse_args()

    root = args.root.rstrip('_')
    sub  = os.path.basename(root)
    emg_csv    = root + "__arm26_elbow_flex_emg.csv"       # voluntary+reflex (your current)
    labels_csv = root + "__arm26_elbow_flex_labels.csv"    # gate-mode labels
    if not os.path.exists(emg_csv) or not os.path.exists(labels_csv):
        raise SystemExit(f"[ERR] Missing EMG/labels:\n  {emg_csv}\n  {labels_csv}")

    theta_path      = os.path.join(args.theta_dir, f"{sub}__theta.csv")
    reflex_only_csv = os.path.join(args.theta_dir, f"{sub}__reflex_only_emg.csv")
    ensure_theta(sub, args.trc_dir, theta_path)
    ensure_reflex_only(sub, theta_path, reflex_only_csv)

    emg  = pd.read_csv(emg_csv)
    lab  = pd.read_csv(labels_csv)
    refx = pd.read_csv(reflex_only_csv)

    # Plot
    fig = plt.figure(figsize=(11, 4))
    ax  = plt.gca()
    ax.plot(emg['time'], emg['emg_sum'], label='contraction = voluntary + spasm', linewidth=1.5)
    ax.plot(refx['time'], refx['emg_sum'], linestyle='--', label='spasm (reflex-only)', linewidth=1.2)

    # Shade labels (spasm windows)
    for a, z in spans_from_labels(lab['time'], lab['label']):
        ax.axvspan(a, z, alpha=0.25)

    ax.set_xlabel('time (s)'); ax.set_ylabel('EMG envelope (a.u.)')
    ax.set_title(sub)
    ax.legend(loc='upper right')
    fig.tight_layout()

    out_png = args.out_png or os.path.join('data/out/dev/qc_plots', f"{sub}__contract_vs_spasm.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150); plt.close(fig)
    print("[OK] wrote", out_png)

if __name__ == '__main__':
    main()
