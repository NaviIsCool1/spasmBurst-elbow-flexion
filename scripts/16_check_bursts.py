#!/usr/bin/env python3
import argparse, os, numpy as np, pandas as pd

def idx_of_time(t, target):
    # nearest index
    return int(np.argmin(np.abs(t - target)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
        help="Subject file root (without suffix). Example: data/out/dev/Paciente7_..._BaseAnimation")
    args = ap.parse_args()

    emg_csv    = args.root + "__arm26_elbow_flex_emg.csv"
    bursts_csv = args.root + "__arm26_elbow_flex_bursts.csv"
    labels_csv = args.root + "__arm26_elbow_flex_labels.csv"

    if not (os.path.exists(emg_csv) and os.path.exists(bursts_csv) and os.path.exists(labels_csv)):
        raise SystemExit(f"[ERR] Missing one of:\n  {emg_csv}\n  {bursts_csv}\n  {labels_csv}")

    emg = pd.read_csv(emg_csv)
    b   = pd.read_csv(bursts_csv)
    lab = pd.read_csv(labels_csv)

    t = emg["time"].to_numpy()
    fs = 1.0 / np.median(np.diff(t))
    print(f"[INFO] fs ≈ {fs:.2f} Hz, N={len(t)} samples")

    rows = []
    for k,(on,off,dur) in enumerate(zip(b["onset_s"], b["offset_s"], b["duration_s"]), start=1):
        i_on  = idx_of_time(t, on)
        i_off = idx_of_time(t, off)
        n_fr  = i_off - i_on + 1

        # verify labels
        inside = lab["label"].iloc[i_on:i_off+1].to_numpy()
        outside_left  = lab["label"].iloc[max(0,i_on-3):i_on].to_numpy()
        outside_right = lab["label"].iloc[i_off+1:min(len(lab), i_off+4)].to_numpy()
        ok_inside  = inside.size>0 and np.all(inside==1)
        ok_outside = (outside_left.size==0 or np.all(outside_left==0)) and \
                     (outside_right.size==0 or np.all(outside_right==0))

        # speeds if present
        if "peak_speed_deg_s" in b.columns:
            peak = float(b.loc[k-1, "peak_speed_deg_s"])
            mean = float(b.loc[k-1, "mean_speed_deg_s"])
        else:
            peak = mean = float("nan")

        rows.append({
            "burst#": k,
            "onset_s": on, "offset_s": off, "duration_s": dur,
            "i_on": i_on, "i_off": i_off, "n_frames": n_fr,
            "peak_speed_deg_s": peak, "mean_speed_deg_s": mean,
            "labels_ok": ok_inside and ok_outside
        })

    out = pd.DataFrame(rows, columns=[
        "burst#", "onset_s", "offset_s", "duration_s",
        "i_on", "i_off", "n_frames",
        "peak_speed_deg_s", "mean_speed_deg_s",
        "labels_ok"
    ])
    # pretty print
    with pd.option_context('display.max_columns', None, 'display.width', 140):
        print(out.to_string(index=False))

    # also print a tiny window around each onset/offset
    for r in rows:
        k, i_on, i_off = r["burst#"], r["i_on"], r["i_off"]
        lo = max(0, i_on-3); hi = min(len(t)-1, i_off+3)
        sl = emg.iloc[lo:hi+1][["time","dtheta_deg_s","emg_sum"]].copy()
        sl["label"] = lab["label"].iloc[lo:hi+1].to_numpy()
        print(f"\n[Context] burst {k} (rows {lo}..{hi})")
        print(sl.head(6).to_string(index=True))
        print(" ... ")
        print(sl.tail(6).to_string(index=True))

if __name__ == "__main__":
    main()
