#!/usr/bin/env python3
import argparse, os, numpy as np, pandas as pd

BARS = "▁▂▃▄▅▆▇█"

def spark(vals, width=80):
    vals = np.asarray(vals, float)
    if len(vals)==0: return ""
    idx = np.linspace(0, len(vals)-1, width).astype(int)
    v = vals[idx]
    vmin = np.nanmin(v); vmax = np.nanmax(v)
    rng = (vmax - vmin) if np.isfinite(vmax - vmin) and (vmax - vmin) > 0 else 1.0
    v = (v - vmin) / rng
    return "".join(BARS[min(int(x*(len(BARS)-1)), len(BARS)-1)] for x in v)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='data/out/dev/<SUBJECT_PREFIX> (no suffix)')
    ap.add_argument('--theta_dir', default='data/spasticsim/work/ik')
    ap.add_argument('--width', type=int, default=90)
    args = ap.parse_args()

    sub  = os.path.basename(args.root)
    thf  = os.path.join(args.theta_dir, f"{sub}__theta.csv")
    emgf = args.root + "__arm26_elbow_flex_emg.csv"
    labf = args.root + "__arm26_elbow_flex_labels.csv"
    if not (os.path.exists(thf) and os.path.exists(emgf) and os.path.exists(labf)):
        raise SystemExit("[ERR] Missing required CSVs.")

    th  = pd.read_csv(thf)
    emg = pd.read_csv(emgf)
    lab = pd.read_csv(labf)

    df = th[['time','dtheta_deg_s']].merge(emg[['time','emg_sum']], on='time')\
                                     .merge(lab[['time','label']], on='time')
    speed = np.abs(df['dtheta_deg_s'].to_numpy())
    emgs  = df['emg_sum'].to_numpy()
    label = df['label'].to_numpy()

    def rms(x): x=np.asarray(x,float); return float(np.sqrt(np.mean(x**2)))
    sp_line  = spark(speed, args.width)
    emg_line = spark(emgs,  args.width)

    idx = np.linspace(0, len(label)-1, args.width).astype(int)
    bar = "".join("▉" if label[i]==1 else " " for i in idx)

    t0, t1 = float(df['time'].iloc[0]), float(df['time'].iloc[-1])
    print(f"\nSubject: {sub}")
    print(f"Samples: {len(df)}    Duration: {t1 - t0:.3f} s   Width: {args.width} chars")
    print(f"RMS |velocity|: {rms(speed):.2f}    RMS EMG_sum: {rms(emgs):.2f}")
    print(f"0s{' '*(args.width-8)}{t1:.2f}s")
    print("EMG_sum : " + emg_line)
    print("Speed   : " + sp_line)
    print("Bursts  : " + bar)
    print("\nLegend: EMG_sum (voluntary+spasm) blocks; Speed=|dθ/dt| blocks; Bursts=▉ where label==1\n")

if __name__ == '__main__':
    main()
