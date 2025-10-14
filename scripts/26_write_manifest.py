#!/usr/bin/env python3
import glob, os, numpy as np, pandas as pd
rows=[]
for f in glob.glob('data/out/dev/*__arm26_elbow_flex_emg.csv'):
    sub=os.path.basename(f).split('__')[0]
    df=pd.read_csv(f, usecols=['time'])
    if len(df)>=2:
        dt=np.median(np.diff(df['time'].to_numpy()))
        fs= (1.0/dt) if dt>0 else np.nan
    else:
        fs=np.nan
    rows.append(dict(subject=sub, fs_hz=fs,
                     v_thresh=30.0, kv=8.0, reflex_delay_ms=35, reflex_lpf_hz=12,
                     vol_model='linear', vol_gain=3.0, vol_sat=80, vol_lpf_hz=30,
                     coact_ratio=0.25, noise_rms=2, noise_lpf_hz=25))
pd.DataFrame(rows).sort_values('subject').to_csv('data/out/dev/dataset_manifest.csv', index=False)
print('[OK] manifest -> data/out/dev/dataset_manifest.csv')
