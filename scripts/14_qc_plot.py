#!/usr/bin/env python3
import argparse, os, glob
import numpy as np, pandas as pd, matplotlib.pyplot as plt

def spans_from_labels(time, label):
    time = np.asarray(time); lab = np.asarray(label, dtype=int)
    d = np.diff(np.r_[0, lab, 0])
    on_idx  = np.where(d ==  1)[0]
    off_idx = np.where(d == -1)[0] - 1
    spans = []
    for i_on, i_off in zip(on_idx, off_idx):
        spans.append((float(time[i_on]), float(time[i_off])))
    return spans

def plot_one(root, out_png):
    emg_csv    = root + "__arm26_elbow_flex_emg.csv"
    bursts_csv = root + "__arm26_elbow_flex_bursts.csv"
    labels_csv = root + "__arm26_elbow_flex_labels.csv"
    if not (os.path.exists(emg_csv) and os.path.exists(labels_csv)):
        return

    df  = pd.read_csv(emg_csv)
    lab = pd.read_csv(labels_csv)
    b   = pd.read_csv(bursts_csv) if os.path.exists(bursts_csv) else pd.DataFrame()

    t = df["time"]; y = df["emg_sum"]

    fig = plt.figure(figsize=(10,3.2))
    ax = plt.gca()
    ax.plot(t, y, label="emg_sum")

    # FULL HEIGHT shading from label spans
    spans = spans_from_labels(lab["time"], lab["label"])
    for (a, z) in spans:
        ax.axvspan(a, z, alpha=0.25)

    # Also draw dashed lines from burst table (for cross-check)
    if not b.empty:
        for _, r in b.iterrows():
            ax.axvline(r.onset_s, linestyle="--", linewidth=1)
            ax.axvline(r.offset_s, linestyle="--", linewidth=1)

    # bottom strip to show label==1
    y0 = y.min()
    y1 = y0 + 0.05*(y.max() - y.min() + 1e-9)
    ax.fill_between(lab["time"], y0, y1, where=(lab["label"]>0), step="post", alpha=0.5, label="label=1")

    ax.set_xlabel("time (s)"); ax.set_ylabel("envelope")
    ax.set_title(os.path.basename(emg_csv))
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out_png, dpi=150); plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data/out/dev")
    ap.add_argument("--qc_dir", default="data/out/dev/qc_plots")
    args = ap.parse_args()
    os.makedirs(args.qc_dir, exist_ok=True)

    emgs = sorted(glob.glob(os.path.join(args.in_dir, "*__arm26_elbow_flex_emg.csv")))
    for emg in emgs:
        root = emg.replace("__arm26_elbow_flex_emg.csv","")
        out_png = os.path.join(args.qc_dir, os.path.basename(root) + "__bursts.png")
        try:
            plot_one(root, out_png)
        except Exception as e:
            print("[WARN]", os.path.basename(root), e)
    print("[OK] QC plots in", args.qc_dir)

if __name__ == "__main__":
    main()
