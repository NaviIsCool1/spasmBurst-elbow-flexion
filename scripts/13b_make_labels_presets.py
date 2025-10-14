#!/usr/bin/env python3
import argparse, subprocess, os, sys

PRESETS = {
    # Sustained gate for vibrotherapy (covers full reflex ON time)
    "vibro": dict(label_mode="gate", min_on_s=0.08, refrac_s=0.12, max_dur_s=10.0, edge_ignore_s=0.20),
    # Short phasic bursts for benchmarking/classification
    "burst": dict(label_mode="gate", min_on_s=0.06, refrac_s=0.12, max_dur_s=0.25, edge_ignore_s=0.35),
}

def run(cmd):
    p = subprocess.run(cmd, text=True)
    if p.returncode != 0:
        sys.exit(p.returncode)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emg", required=True, help=".../SUBJECT__arm26_elbow_flex_emg.csv")
    ap.add_argument("--mode", choices=PRESETS.keys(), required=True, help="vibro or burst")
    ap.add_argument("--prefix_out", help="output prefix (default = EMG path without suffix)")
    ap.add_argument("--also_update_default", action="store_true",
                    help="copy generated labels to the default names (*_labels.csv / *_bursts.csv)")
    args = ap.parse_args()

    preset = PRESETS[args.mode]
    base = args.emg
    if not os.path.exists(base):
        sys.exit(f"[ERR] EMG not found: {base}")

    if args.prefix_out:
        out_prefix = args.prefix_out.rstrip("_")
    else:
        # strip __arm26_elbow_flex_emg.csv
        out_prefix = base.replace("__arm26_elbow_flex_emg.csv","")

    labels = f"{out_prefix}__arm26_elbow_flex_labels_{args.mode.upper()}.csv"
    bursts = f"{out_prefix}__arm26_elbow_flex_bursts_{args.mode.upper()}.csv"

    cmd = ["python","scripts/13_label_from_reflex_gates.py",
           "--emg", args.emg,
           "--labels", labels,
           "--bursts", bursts,
           "--label_mode", preset["label_mode"],
           "--min_on_s", str(preset["min_on_s"]),
           "--refrac_s", str(preset["refrac_s"]),
           "--max_dur_s", str(preset["max_dur_s"]),
           "--edge_ignore_s", str(preset["edge_ignore_s"])
           ]
    run(cmd)

    if args.also_update_default:
        # overwrite the default files used by plots/trainers
        run(["/bin/cp","-f", labels,  f"{out_prefix}__arm26_elbow_flex_labels.csv"])
        run(["/bin/cp","-f", bursts,  f"{out_prefix}__arm26_elbow_flex_bursts.csv"])

    print(f"[OK] wrote:\n  {labels}\n  {bursts}")
    if args.also_update_default:
        print("[OK] synced to default label/burst filenames.")

if __name__ == "__main__":
    main()
