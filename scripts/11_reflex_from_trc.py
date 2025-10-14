#!/usr/bin/env python3
import argparse, numpy as np, pandas as pd, math, hashlib

def lowpass_iir(x, fs, fc):
    if fc <= 0: return x.astype(float)
    rc=1.0/(2*math.pi*fc); dt=1.0/max(fs,1e-9); a=dt/(rc+dt)
    y=np.zeros_like(x,dtype=float)
    for i in range(1,len(x)): y[i]=y[i-1]+a*(x[i]-y[i-1])
    return y

def rng_from_subject(s):
    if not s: return np.random.default_rng(0)
    h=int(hashlib.sha256(s.encode()).hexdigest(),16) & 0xffffffff
    return np.random.default_rng(h)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--theta',required=True)
    ap.add_argument('--out',required=True)
    # Reflex (labels)
    ap.add_argument('--v_thresh',type=float,default=30.0)
    ap.add_argument('--kv',type=float,default=8.0)
    ap.add_argument('--delay_ms',type=float,default=35.0)
    ap.add_argument('--lpf_hz',type=float,default=12.0)
    # Voluntary (visual realism; trajectory-driven)
    ap.add_argument('--add_voluntary',action='store_true',default=True)
    ap.add_argument('--vol_model',choices=['tanh','linear'],default='tanh')
    ap.add_argument('--vol_gain',type=float,default=1.2)
    ap.add_argument('--vol_sat', type=float,default=120.0)    # tanh/linear scaling
    ap.add_argument('--vol_lpf_hz',type=float,default=25.0)   # faster than reflex LPF
    ap.add_argument('--coact_ratio',type=float,default=0.30)
    ap.add_argument('--noise_rms',type=float,default=0.0)
    ap.add_argument('--noise_lpf_hz',type=float,default=20.0)
    # Deterministic per-subject visual variety
    ap.add_argument('--subject_id',type=str,default='')
    ap.add_argument('--jitter_kv_pct',type=float,default=0.15)
    ap.add_argument('--jitter_vol_pct',type=float,default=0.25)
    args=ap.parse_args()

    df=pd.read_csv(args.theta)
    t=df['time'].to_numpy(); vel=df['dtheta_deg_s'].to_numpy()
    dt=np.median(np.diff(t)); fs=1.0/dt if dt>0 else 200.0

    # === Reflex gates (truth) ===
    gate_flex=(vel> args.v_thresh).astype(float)
    gate_ext =(vel<-args.v_thresh).astype(float)
    n_delay=int(round((args.delay_ms/1000.0)*fs))
    if n_delay>0:
        gate_flex=np.concatenate([np.zeros(n_delay),gate_flex[:-n_delay]])
        gate_ext =np.concatenate([np.zeros(n_delay),gate_ext [:-n_delay]])
    drive_flex=np.clip(np.abs(vel)-args.v_thresh,0,None)*gate_flex*args.kv
    drive_ext =np.clip(np.abs(vel)-args.v_thresh,0,None)*gate_ext *args.kv

    # subject-deterministic jitter (visual only)
    rng=rng_from_subject(args.subject_id)
    kv_scale = 1.0 + rng.uniform(-args.jitter_kv_pct,  args.jitter_kv_pct)
    vol_scale= 1.0 + rng.uniform(-args.jitter_vol_pct, args.jitter_vol_pct)

    # === Voluntary from |velocity| ===
    if args.add_voluntary:
        speed = np.abs(vel)
        if args.vol_model=='tanh':
            vol = np.tanh(speed / max(args.vol_sat,1e-6)) * args.vol_gain * vol_scale
        else:  # linear with soft clip
            vol = np.clip(speed / max(args.vol_sat,1e-6), 0, 1) * args.vol_gain * vol_scale
        vol_env = lowpass_iir(vol, fs, args.vol_lpf_hz)
        vol_flex = np.where(vel>=0, vol_env, args.coact_ratio*vol_env)
        vol_ext  = np.where(vel< 0, vol_env, args.coact_ratio*vol_env)
    else:
        vol_flex = vol_ext = np.zeros_like(vel)

    # noise floor (optional)
    if args.noise_rms>0:
        noise = rng.normal(0.0, args.noise_rms, size=len(vel))
        noise = lowpass_iir(noise, fs, args.noise_lpf_hz)
        noise = np.clip(noise, 0, None)
    else:
        noise = np.zeros_like(vel)

    # === Channel envelopes ===
    emg_BIClong  = lowpass_iir(drive_flex*kv_scale, fs, args.lpf_hz) + vol_flex + 0.25*noise
    emg_BICshort = lowpass_iir(0.9*drive_flex*kv_scale, fs, args.lpf_hz) + 0.9*vol_flex + 0.25*noise
    emg_BRA      = lowpass_iir(0.8*drive_flex*kv_scale, fs, args.lpf_hz) + 0.8*vol_flex + 0.25*noise
    emg_TRIlong  = lowpass_iir(drive_ext *kv_scale, fs, args.lpf_hz) + vol_ext  + 0.25*noise
    for arr in (emg_BIClong, emg_BICshort, emg_BRA, emg_TRIlong):
        np.maximum(arr, 0, out=arr)

    emg_sum = emg_BIClong + emg_BICshort + emg_BRA + emg_TRIlong

    out=pd.DataFrame({
        'time':t, 'dtheta_deg_s':vel,
        'emg_BIClong':emg_BIClong, 'emg_BICshort':emg_BICshort,
        'emg_BRA':emg_BRA, 'emg_TRIlong':emg_TRIlong,
        'emg_sum':emg_sum,
        'reflex_on_BIClong': (gate_flex>0).astype(int),
        'reflex_on_BICshort':(gate_flex>0).astype(int),
        'reflex_on_BRA':     (gate_flex>0).astype(int),
        'reflex_on_TRIlong': (gate_ext >0).astype(int),
    })
    out['reflex_on_any']=out[['reflex_on_BIClong','reflex_on_BICshort','reflex_on_BRA','reflex_on_TRIlong']].max(axis=1)
    out.to_csv(args.out,index=False)
    print(f"[OK] {args.out} rows={len(out)} subj='{args.subject_id}'")
if __name__=="__main__": main()
