#!/usr/bin/env python3
import argparse, os, numpy as np, pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
        help="Subject root (no suffix). Example: data/out/dev/Paciente7_..._BaseAnimation")
    ap.add_argument("--max_rows", type=int, default=1000000, help="print cap")
    args = ap.parse_args()

    emg_csv    = args.root + "__arm26_elbow_flex_emg.csv"
    bursts_csv = args.root + "__arm26_elbow_flex_bursts.csv"
    labels_csv = args.root + "__arm26_elbow_flex_labels.csv"
    for p in [emg_csv, bursts_csv, labels_csv]:
        if not os.path.exists(p):
            raise SystemExit(f"[ERR] Missing: {p}")

    emg = pd.read_csv(emg_csv)
    lab = pd.read_csv(labels_csv)
    b   = pd.read_csv(bursts_csv)

    # merge timeline
    df = emg[['time','dtheta_deg_s','emg_sum']].merge(lab, on='time', how='left')
    df['label'] = df['label'].fillna(0).astype(int)

    # annotate burst index for each sample (- for none)
    df['burst_idx'] = '-'
    for i,(on,off) in enumerate(zip(b.get('onset_s',[]), b.get('offset_s',[])), start=1):
        m = (df['time']>=on) & (df['time']<=off)
        df.loc[m,'burst_idx'] = str(i)

    # print header
    print("[INFO] subject =", os.path.basename(args.root))
    print("[INFO] rows =", len(df))
    print("[INFO] bursts =", len(b))
    if len(b):
        print(b.to_string(index=False))

    # pretty full dump
    with pd.option_context('display.max_rows', args.max_rows,
                           'display.max_columns', None,
                           'display.width', 160,
                           'display.float_format', '{:.6f}'.format):
        print("\n[Timeline]")
        print(df[['time','burst_idx','label','dtheta_deg_s','emg_sum']].to_string(index=True))

if __name__ == "__main__":
    main()
