#!/usr/bin/env python3
import os, glob, subprocess, pandas as pd

VOL_MODEL="linear"; VOL_GAIN="3.0"; VOL_SAT="80"; VOL_LPF="30"; COACT="0.25"
REFLEX_LPF="12"; NOISE_RMS="2"; NOISE_LPF="25"

def run(cmd):
    p=subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode!=0:
        print(p.stdout); raise SystemExit(p.returncode)

os.makedirs("data/out/neg", exist_ok=True)

subs = sorted([os.path.basename(p).split("__")[0] for p in glob.glob("data/spasticsim/work/ik/*__theta.csv")])
for sub in subs:
    th = f"data/spasticsim/work/ik/{sub}__theta.csv"
    emg_neg = f"data/out/neg/{sub}__arm26_elbow_flex_emg.csv"
    lab_neg = f"data/out/neg/{sub}__arm26_elbow_flex_labels.csv"
    bur_neg = f"data/out/neg/{sub}__arm26_elbow_flex_bursts.csv"

    # Voluntary-only EMG (reflex OFF: kv=0). Same voluntary settings as the positive set.
    run([
        "python","scripts/11_reflex_from_trc.py",
        "--theta", th, "--out", emg_neg, "--subject_id", sub,
        "--kv","0",
        "--vol_model", VOL_MODEL, "--vol_gain", VOL_GAIN, "--vol_sat", VOL_SAT, "--vol_lpf_hz", VOL_LPF,
        "--coact_ratio", COACT, "--lpf_hz", REFLEX_LPF,
        "--noise_rms", NOISE_RMS, "--noise_lpf_hz", NOISE_LPF
    ])

    # Labels: all zeros, aligned to EMG time column
    df = pd.read_csv(emg_neg, usecols=["time"])
    df["label"] = 0
    df.to_csv(lab_neg, index=False)

    # Bursts: header only (no events)
    pd.DataFrame(columns=["onset_s","offset_s","duration_s","peak_speed_deg_s","mean_speed_deg_s"]).to_csv(bur_neg, index=False)

print("[DONE] Negative controls in data/out/neg/")
