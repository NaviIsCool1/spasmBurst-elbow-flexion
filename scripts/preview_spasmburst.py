import glob, os, numpy as np, matplotlib.pyplot as plt
out = os.path.expanduser('~/SpasmBurst/data/out/dev')
f = sorted(glob.glob(os.path.join(out,'rec_*.npz')))[-1]
d = np.load(f); t = np.arange(d['x_env'].size)*0.001
fig = plt.figure(figsize=(10,6))
ax1=plt.subplot(4,1,1); ax1.plot(t,d['angle']); ax1.set_ylabel('elbow angle [rad]')
ax2=plt.subplot(4,1,2); ax2.plot(t,d['angvel']); ax2.set_ylabel('elbow vel [rad/s]')
ax3=plt.subplot(4,1,3); ax3.plot(t,d['reflex']); ax3.set_ylabel('reflex drive')
ax4=plt.subplot(4,1,4); ax4.plot(t,d['x_env']); ax4.step(t,d['y_binary'],where='post'); ax4.set_ylabel('EMG env / y'); ax4.set_xlabel('time [s]')
plt.tight_layout(); outpng=os.path.join(out,'preview.png'); plt.savefig(outpng, dpi=150); print(outpng)
