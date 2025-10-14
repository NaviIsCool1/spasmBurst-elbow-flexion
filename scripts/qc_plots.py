import os, glob, numpy as np, matplotlib.pyplot as plt, random, json
ROOT=os.path.expanduser('~/SpasmBurst/data/out'); DT=0.001
splits=['train','val','test']
for split in splits:
    files=sorted(glob.glob(os.path.join(ROOT,split,'rec_*.npz')))
    if not files: continue
    f=random.choice(files); d=np.load(f); t=np.arange(d['x_env'].size)*DT
    fig,axs=plt.subplots(4,1,figsize=(12,7),sharex=True)
    axs[0].plot(t,d['angle']); axs[0].set_ylabel('angle [rad]')
    axs[1].plot(t,d['angvel']); axs[1].set_ylabel('vel [rad/s]')
    axs[2].plot(t,d['reflex']); axs[2].set_ylabel('reflex')
    axs[3].plot(t,d['x_env']); axs[3].step(t,d['y_binary'],where='post',alpha=0.8)
    axs[3].set_ylabel('EMG env / y'); axs[3].set_xlabel('time [s]')
    fig.suptitle(f"{split}: {os.path.basename(f)}"); fig.tight_layout()
    out=f.replace('.npz','_qc.png'); plt.savefig(out, dpi=150); print(out)
