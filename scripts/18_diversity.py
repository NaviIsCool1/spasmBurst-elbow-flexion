#!/usr/bin/env python3
import glob, os, pandas as pd, numpy as np
from collections import Counter

def sig(b):  # a simple signature of burst timings rounded to 3 ms
    if b.empty: return "NONE"
    r = np.round(b[['onset_s','offset_s']].to_numpy(), 3)
    return ';'.join([f"{x[0]}-{x[1]}" for x in r])

def main():
    files = sorted(glob.glob("data/out/dev/*__arm26_elbow_flex_bursts.csv"))
    rows=[]
    for f in files:
        sub = os.path.basename(f).replace("__arm26_elbow_flex_bursts.csv","")
        b = pd.read_csv(f)
        rows.append({
            "subject": sub,
            "n_bursts": len(b),
            "sig": sig(b),
            "total_burst_s": float(b['duration_s'].sum()) if len(b) else 0.0
        })
    df = pd.DataFrame(rows)
    print("[SUMMARY] subjects:", len(df))
    print("[SUMMARY] unique timing signatures:", df['sig'].nunique())
    print("\nCounts of the most common signatures:")
    cnt = Counter(df['sig'])
    for s, c in cnt.most_common(10):
        print(f"{c:3d}  {s}")
    # spread of onsets/offsets across all bursts
    allb = []
    for f in files:
        b = pd.read_csv(f)
        if len(b): allb.append(b[['onset_s','offset_s']])
    if allb:
        B = pd.concat(allb, ignore_index=True)
        print("\nOnset_s: mean={:.3f} sd={:.3f} | Offset_s: mean={:.3f} sd={:.3f}".format(
            B['onset_s'].mean(), B['onset_s'].std(), B['offset_s'].mean(), B['offset_s'].std()))
if __name__ == "__main__": main()
