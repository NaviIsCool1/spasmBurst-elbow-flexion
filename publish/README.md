# spasmBurst — Elbow Flexion (v1.0)
**What:** Synthetic, reflex-grounded spasticity dataset built from OpenSim TRC elbow flexion (Synthetic-patients_2023).  
**Inputs:** EMG-like envelopes (`emg_sum` + 4 channels) aligned to `time`.  
**Labels:** per-sample `label` (1 across entire spasm windows), plus event table (`onset_s,offset_s,duration_s,peak/mean speed`).  
**Splits:** positives in `data/out/dev/`; negative controls in `data/out/neg/`.  
**Generation:** velocity-thresholded stretch-reflex (delay 35 ms, LPF 12 Hz) + linear voluntary tied to |dθ/dt| (LPF 30 Hz), mild co-contraction; tiny band-limited noise; fixed defaults with light subject jitter.
**Files to download:** see GitHub Release asset `spasmBurst_release.zip` and checksums.

**Licenses:** Code = MIT (`LICENSE`). Data = CC BY 4.0 (`LICENSE-CC-BY-4.0.txt`).  
**Attribution:** includes content derived from *Synthetic-patients_2023*.

**Folders (after unzip):**
- `data/out/dev/` — positive (spastic) EMG + labels + bursts + QC figs  
- `data/out/neg/` — voluntary-only EMG, all-zero labels, empty bursts  
- `data/out/figs*/` — per-subject PNG summaries  
- `data/out/dev/dataset_manifest.csv` — per-subject parameters & fs
