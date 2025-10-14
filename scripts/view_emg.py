import glob, os, numpy as np, matplotlib.pyplot as plt
out=os.path.expanduser('~/SpasmBurst/data/out')
f=sorted(glob.glob(os.path.join(out,'*','rec_*.npz')))[-1]
d=np.load(f); t=np.arange(d['x_env'].size)*0.001
plt.figure(figsize=(10,4))
plt.plot(t,d['x_raw'],label='x_raw (activation-derived)', alpha=0.6)
plt.plot(t,d['x_env'],label='x_env (EMG-like envelope)')
plt.step(t,d['y_binary'],where='post',label='labels',alpha=0.8)
plt.xlabel('time [s]'); plt.ylabel('amplitude'); plt.legend(); plt.tight_layout()
png=os.path.join(os.path.dirname(f),'emg_preview.png'); plt.savefig(png, dpi=150); print(png)
