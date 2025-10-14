#!/usr/bin/env python3
import argparse, os, glob, subprocess

def run(cmd):
    p=subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout, end="")
    if p.returncode!=0: raise SystemExit(p.returncode)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--trc_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--label_mode', choices=['gate','envelope'], default='gate')  # <- SPASTM truth
    args=ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir,'qc_plots'), exist_ok=True)

    trcs=sorted(glob.glob(os.path.join(args.trc_dir,'*.trc')))
    print(f"[INFO] Found {len(trcs)} TRCs.")

    for trc in trcs:
        sub=os.path.splitext(os.path.basename(trc))[0]
        theta=f"data/spasticsim/work/ik/{sub}__theta.csv"
        emg  =f"{args.out_dir}/{sub}__arm26_elbow_flex_emg.csv"
        labels=f"{args.out_dir}/{sub}__arm26_elbow_flex_labels.csv"
        bursts=f"{args.out_dir}/{sub}__arm26_elbow_flex_bursts.csv"
        os.makedirs(os.path.dirname(theta), exist_ok=True)

        print(f"[RUN] {sub}")
        run(['python','scripts/02_trc_to_theta.py','--trc',trc,'--out',theta])
        run(['python','scripts/11_reflex_from_trc.py','--theta',theta,'--out',emg,'--subject_id',sub])
        run(['python','scripts/13_label_from_reflex_gates.py','--emg',emg,'--labels',labels,'--bursts',bursts,'--label_mode',args.label_mode])

    print("[DONE] Batch complete.")
if __name__=="__main__": main()
