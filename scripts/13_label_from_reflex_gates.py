#!/usr/bin/env python3
import argparse, numpy as np, pandas as pd

def to_bursts(t, g, edge_ignore_s=0.35, min_on=0.06, max_dur=0.25, refrac=0.12):
    t=t.to_numpy(); g=g.to_numpy().astype(int)
    keep=(t>=t[0]+edge_ignore_s)&(t<=t[-1]-edge_ignore_s)
    g=g.copy(); g[~keep]=0
    d=np.diff(np.r_[0,g,0])
    on=np.where(d== 1)[0]; off=np.where(d==-1)[0]-1
    bursts=[]; last_off=-1e9
    for i_on,i_off in zip(on,off):
        t_on,t_off=t[i_on],t[i_off]; dur=t_off-t_on
        if dur<min_on: continue
        if dur>max_dur: t_off=t_on+max_dur; dur=max_dur
        if (t_on-last_off)<refrac and bursts:
            bursts[-1]['offset_s']=t_off
            bursts[-1]['duration_s']=bursts[-1]['offset_s']-bursts[-1]['onset_s']
            last_off=bursts[-1]['offset_s']
        else:
            bursts.append({'onset_s':t_on,'offset_s':t_off,'duration_s':dur})
            last_off=t_off
    return pd.DataFrame(bursts)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--emg',required=True)     # from step 11 (contains time, dtheta_deg_s, emg_sum, reflex_on_any)
    ap.add_argument('--labels',required=True)
    ap.add_argument('--bursts',required=True)
    ap.add_argument('--edge_ignore_s',type=float,default=0.35)
    ap.add_argument('--min_on_s',type=float,default=0.06)
    ap.add_argument('--max_dur_s',type=float,default=0.25)
    ap.add_argument('--refrac_s',type=float,default=0.12)
    ap.add_argument('--label_mode',choices=['gate','envelope'],default='gate',
                    help="gate: label exact reflex window; envelope: expand labels to envelope hump")
    ap.add_argument('--env_frac',type=float,default=0.10,
                    help="for envelope mode, extend labels while emg_sum >= env_frac * local peak")
    args=ap.parse_args()

    df=pd.read_csv(args.emg)
    # 1) get bursts by gate (physio truth)
    bursts=to_bursts(df['time'], df['reflex_on_any'],
                     edge_ignore_s=args.edge_ignore_s,
                     min_on=args.min_on_s, max_dur=args.max_dur_s, refrac=args.refrac_s)

    # 2) labels from bursts (gate mode)
    lab=pd.DataFrame({'time':df['time'],'label':0})
    for _,r in bursts.iterrows():
        lab.loc[(lab['time']>=r.onset_s)&(lab['time']<=r.offset_s),'label']=1

    # 3) optionally expand labels to cover the envelope hump
    if args.label_mode=='envelope' and len(bursts):
        t=df['time'].to_numpy(); env=df['emg_sum'].to_numpy()
        lab_env=lab['label'].to_numpy()
        for i,br in bursts.iterrows():
            # window around gate burst (±0.6 s, clipped)
            lo=max(t[0], br.onset_s-0.6); hi=min(t[-1], br.offset_s+0.6)
            m=(t>=lo)&(t<=hi)
            # peak in that region
            peak=float(env[m].max()) if m.any() else 0.0
            thr=args.env_frac*peak
            # walk left from onset while env>=thr
            i_on=int(np.argmin(np.abs(t-br.onset_s)))
            j=i_on
            while j>0 and env[j]>=thr: j-=1
            env_on=t[j+1]
            # walk right from offset while env>=thr
            i_off=int(np.argmin(np.abs(t-br.offset_s)))
            j=i_off
            while j<len(t)-1 and env[j]>=thr: j+=1
            env_off=t[j-1]
            lab_env[(t>=env_on)&(t<=env_off)]=1
            bursts.at[i,'onset_s']=env_on
            bursts.at[i,'offset_s']=env_off
            bursts.at[i,'duration_s']=env_off-env_on
        lab['label']=lab_env

    # 4) fill speed stats from |velocity|
    absvel=df['dtheta_deg_s'].abs().to_numpy()
    for i in range(len(bursts)):
        on=bursts.at[i,'onset_s']; off=bursts.at[i,'offset_s']
        m=(df['time']>=on)&(df['time']<=off)
        seg=absvel[m.to_numpy()]
        bursts.at[i,'peak_speed_deg_s']=float(seg.max()) if seg.size else 0.0
        bursts.at[i,'mean_speed_deg_s']=float(seg.mean()) if seg.size else 0.0

    lab.to_csv(args.labels,index=False); bursts.to_csv(args.bursts,index=False)
    print(f"[OK] {args.labels} ; {args.bursts}  bursts={len(bursts)}  mode={args.label_mode}")
if __name__=="__main__": main()
