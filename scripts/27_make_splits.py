#!/usr/bin/env python3
import glob, os, pandas as pd, numpy as np, random
random.seed(0); np.random.seed(0)

def safe_count_bursts(path: str) -> int:
    # empty file -> 0
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0
    try:
        df = pd.read_csv(path)
        # header-only -> 0
        if df is None or len(df) == 0:
            return 0
        # some writers include header only; guard columns
        if 'onset_s' in df.columns and 'offset_s' in df.columns:
            return int(len(df))
        return 0
    except Exception:
        # unreadable -> treat as zero bursts
        return 0

rows = []
for b in glob.glob('data/out/dev/*__arm26_elbow_flex_bursts.csv'):
    sub = os.path.basename(b).split('__')[0]
    n   = safe_count_bursts(b)
    rows.append((sub, n))

df = pd.DataFrame(rows, columns=['subject','n_bursts']).sort_values('subject')
# stratify: 0, 1, 2+
df['bucket'] = pd.cut(df['n_bursts'], bins=[-1,0,1,10_000], labels=['zero','one','multi'])

splits = []
for bucket, grp in df.groupby('bucket', dropna=False):
    idx = list(grp.index)
    random.shuffle(idx)
    n = len(idx)
    n_train = int(0.70 * n)
    n_val   = int(0.15 * n)
    for i, k in enumerate(idx):
        split = 'train' if i < n_train else ('val' if i < n_train + n_val else 'test')
        splits.append((df.loc[k,'subject'], split))

out = pd.DataFrame(splits, columns=['subject','split']).sort_values('subject')
os.makedirs('data/out/dev', exist_ok=True)
out.to_csv('data/out/dev/splits.csv', index=False)

# tiny summary files per split (handy for batching)
for s in ['train','val','test']:
    out[out.split==s]['subject'].to_csv(f'data/out/dev/split_{s}.txt', index=False, header=False)

print('[OK] splits -> data/out/dev/splits.csv')
print(out['split'].value_counts().to_string())
