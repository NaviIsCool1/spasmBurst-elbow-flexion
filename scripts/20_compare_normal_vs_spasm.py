#!/usr/bin/env python3
import glob, os, pandas as pd, numpy as np, matplotlib.pyplot as plt

def read_csv_safe(path, expect_cols=None):
    try:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return pd.DataFrame(columns=expect_cols or [])
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=expect_cols or [])

def spans_from_labels(time,label):
    t=np.asarray(time); y=np.asarray(label,int)
    d=np.diff(np.r_[0,y,0]); on=np.where(d== 1)[0]; off=np.where(d==-1)[0]-1
    return [(float(t[i]), float(t[j])) for i,j in zip(on,off)]

def plot_subject(root, ax, title):
    emg = root + "__arm26_elbow_flex_emg.csv"
    lab = root + "__arm26_elbow_flex_labels.csv"
    df  = read_csv_safe(emg)
    lb  = read_csv_safe(lab, expect_cols=["time","label"])
    if df.empty or lb.empty:
        ax.text(0.5, 0.5, "Missing EMG/labels", ha='center', va='center'); return
    ax.plot(df['time'], df['emg_sum'], label='emg_sum')
    # shade label spans; add legend entry only once
    label_added = False
    for a,z in spans_from_labels(lb['time'], lb['label']):
        if not label_added:
            ax.axvspan(a, z, alpha=0.25, label='label=1')
            label_added = True
        else:
            ax.axvspan(a, z, alpha=0.25)
    ax.set_title(title); ax.set_xlabel('time (s)'); ax.set_ylabel('envelope')
    ax.legend(loc='upper right')

def main():
    burst_files = sorted(glob.glob("data/out/dev/*__arm26_elbow_flex_bursts.csv"))
    spasm_roots, normal_roots = [], []
    for bf in burst_files:
        root = bf.replace("__arm26_elbow_flex_bursts.csv","")
        b = read_csv_safe(bf, expect_cols=["onset_s","offset_s","duration_s","peak_speed_deg_s","mean_speed_deg_s"])
        (spasm_roots if len(b) > 0 else normal_roots).append(root)

    if not spasm_roots:
        print("[ERR] No spasm subjects found."); return
    if not normal_roots:
        print("[ERR] No zero-burst (normal) subjects found."); return

    fig = plt.figure(figsize=(11,5))
    ax1 = fig.add_subplot(211); ax2 = fig.add_subplot(212)
    plot_subject(spasm_roots[0], ax1, os.path.basename(spasm_roots[0]) + "  (spasm)")
    plot_subject(normal_roots[0], ax2, os.path.basename(normal_roots[0]) + "  (normal)")
    fig.tight_layout()
    out = "data/out/dev/qc_plots/_compare_normal_vs_spasm.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150); plt.close(fig)
    print("[OK] wrote", out)
if __name__ == '__main__':
    main()
