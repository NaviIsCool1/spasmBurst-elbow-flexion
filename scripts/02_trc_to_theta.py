#!/usr/bin/env python3
import argparse, numpy as np, pandas as pd, sys, re

def read_trc_standard(path):
    lines = open(path,'r',encoding='utf-8',errors='ignore').read().splitlines()
    # Find the line that starts with 'Frame#' (marker names row)
    hdr_names_idx = None
    for i, ln in enumerate(lines[:100]):
        if ln.strip().startswith('Frame#'):
            hdr_names_idx = i
            break
    if hdr_names_idx is None:
        raise RuntimeError("TRC header with 'Frame#' not found.")
    # Next line should contain 'X1 Y1 Z1 X2 Y2 Z2 ...'
    hdr_xyz_idx = hdr_names_idx + 1
    names_row = re.split(r'[,\t ]+', lines[hdr_names_idx].strip())
    xyz_row   = re.split(r'[,\t ]+', lines[hdr_xyz_idx].strip())
    # names_row: ['Frame#','Time', 'marker1', 'marker2', ...]
    marker_names = names_row[2:]
    # xyz_row:   ['','', 'X1','Y1','Z1','X2','Y2','Z2', ...] (some files have 'n/a','n/a' first two)
    # Build column names per marker triplet
    cols = ['Frame#','Time']
    triplets = []  # list of (marker_name, col_indices [start,end))
    for mi, m in enumerate(marker_names, start=1):
        # triplet indices in xyz_row start at 2; each marker adds three entries
        # But some TRCs have empty tokens—be defensive and just assign generic names
        cols += [f"{m}_X", f"{m}_Y", f"{m}_Z"]
        triplets.append(m)
    # Read numeric data starting two lines after names row
    data_lines = lines[hdr_xyz_idx+1:]
    table = []
    for ln in data_lines:
        if not ln.strip(): continue
        parts = re.split(r'[,\t ]+', ln.strip())
        # Some exporters include trailing blanks; ensure length >= 2+3*len(marker_names)
        if len(parts) < 2 + 3*len(marker_names): break
        row = []
        # Frame#, Time
        row.append(float(parts[0]))
        row.append(float(parts[1]))
        # Then 3 floats per marker in order
        base = 2
        for mi in range(len(marker_names)):
            x = float(parts[base + 3*mi + 0])
            y = float(parts[base + 3*mi + 1])
            z = float(parts[base + 3*mi + 2])
            row.extend([x,y,z])
        table.append(row)
    if not table:
        raise RuntimeError("No TRC data rows parsed.")
    df = pd.DataFrame(table, columns=cols)
    return df, marker_names

def pick_side(marker_names):
    # Prefer right if present (R), else left (L)
    lower = [m.lower() for m in marker_names]
    hasR = any(m.endswith('_r') or m.endswith('right') for m in lower)
    hasL = any(m.endswith('_l') or m.endswith('left')  for m in lower)
    if hasR: return 'R'
    if hasL: return 'L'
    return None

def choose_markers(marker_names):
    # Accept segment-style labels found in your sample: upperarm_L, lowerarm_L, hand_L
    side = pick_side(marker_names)
    side_key = '_R' if side=='R' else ('_L' if side=='L' else '')
    cand_sh = ['shoulder','acrom','clav','upperarm']
    cand_el = ['elbow','lowerarm','forearm']
    cand_wr = ['wrist','hand']
    def pick(cands):
        # 1) prefer exact side
        for m in marker_names:
            ml = m.lower()
            if side_key and not m.endswith(side_key): 
                continue
            if any(c in ml for c in cands):
                return m
        # 2) any side
        for m in marker_names:
            ml = m.lower()
            if any(c in ml for c in cands):
                return m
        return None
    mS = pick(cand_sh); mE = pick(cand_el); mW = pick(cand_wr)
    return mS, mE, mW

def elbow_angle_deg(S,E,W):
    v1 = S - E
    v2 = W - E
    n1 = np.linalg.norm(v1,axis=1); n2 = np.linalg.norm(v2,axis=1)
    mask=(n1>0)&(n2>0)
    cosang = np.zeros(len(n1))
    cosang[mask] = (v1[mask]*v2[mask]).sum(axis=1)/(n1[mask]*n2[mask])
    cosang = np.clip(cosang, -1.0, 1.0)
    return np.degrees(np.arccos(cosang))

def sg_diff(y,t,win=11,poly=3):
    if win%2==0: win+=1
    if len(y)<win:
        dt=np.gradient(t); return np.gradient(y,dt)
    half=win//2
    X=np.vstack([np.arange(-half,half+1)**i for i in range(poly+1)]).T
    c=np.linalg.pinv(X)[1]
    dt=np.median(np.diff(t))
    out=np.zeros_like(y,dtype=float)
    for i in range(half,len(y)-half):
        out[i]=np.dot(c,y[i-half:i+half+1])/dt
    out[:half]=(y[1:half+1]-y[:half])/np.maximum(t[1:half+1]-t[:half],1e-9)
    out[-half:]=(y[-half:]-y[-half-1:-1])/np.maximum(t[-half:]-t[-half-1:-1],1e-9)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trc', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    df, marker_names = read_trc_standard(args.trc)
    mS, mE, mW = choose_markers(marker_names)
    if not all([mS, mE, mW]):
        print("[ERROR] Could not find upperarm/lowerarm/hand (or shoulder/elbow/wrist) markers.", file=sys.stderr)
        print("Markers available:", marker_names[:40], file=sys.stderr)
        sys.exit(2)

    # Build XYZ arrays from the flat table
    S = df[[f"{mS}_X", f"{mS}_Y", f"{mS}_Z"]].to_numpy(dtype=float)
    E = df[[f"{mE}_X", f"{mE}_Y", f"{mE}_Z"]].to_numpy(dtype=float)
    W = df[[f"{mW}_X", f"{mW}_Y", f"{mW}_Z"]].to_numpy(dtype=float)
    t = df['Time'].to_numpy(dtype=float)

    theta = elbow_angle_deg(S,E,W)
    dtheta = sg_diff(theta,t,win=11,poly=3)

    out = pd.DataFrame({'time':t, 'theta_deg':theta, 'dtheta_deg_s':dtheta})
    out.to_csv(args.out, index=False)
    print(f"[OK] Wrote {args.out} rows={len(out)} using {mS}/{mE}/{mW}")
if __name__=="__main__": main()
