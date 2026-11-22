"""HR + HRV benchmark on UBFC-rPPG.
"""

import os, json, glob, argparse
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, butter, sosfiltfilt

F_LO, F_HI = 0.87, 3.0        
WIN = 10.0                     

def bandpass(x, fs, lo=0.5, hi=5.0):
    sos = butter(2, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x)

def fft_peak(x, fs, lo=F_LO, hi=F_HI):
    n = len(x)
    if n < 64:
        return np.nan
    f = np.fft.rfftfreq(n, 1 / fs)
    mag = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n)))
    m = (f >= lo) & (f <= hi)
    if not m.any():
        return np.nan
    return 60 * f[m][mag[m].argmax()]

def gt_ibi_series(t, ppg):
    """Ground-truth IBI (ms) & beat times from the oximeter waveform."""
    fs = 1 / np.median(np.diff(t))
    x = bandpass(ppg, fs, 0.5, 5.0)
    x = (x - x.min()) / (np.ptp(x) + 1e-12)
    pk, _ = find_peaks(x, height=0.4, distance=int(0.25 * fs))
    if len(pk) < 3:
        return np.array([]), np.array([])
    return t[pk], np.diff(t[pk]) * 1000

def rmssd_artifact_corrected(ibi, smooth=1):
    ibi = np.asarray(ibi, float)
    if len(ibi) < 4:
        return (np.nan,) * 4
    med = pd.Series(ibi).rolling(5, center=True, min_periods=1).median().values
    bad = np.abs(ibi - med) > 0.30 * med
    cleaned = ibi.copy()
    cleaned[bad] = med[bad]
    if smooth and smooth > 1:
        cleaned = pd.Series(cleaned).rolling(smooth, center=True, min_periods=1).median().values
    art_pct = 100.0 * bad.mean()
    d = np.diff(cleaned)
    rmssd = float(np.sqrt(np.mean(d * d)))
    sdnn = float(np.std(cleaned, ddof=0))
    mean_hr = 60000 / float(np.median(cleaned))
    return rmssd, sdnn, mean_hr, art_pct

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rois", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    hr_rows, hrv_rows = [], []
    for sj in sorted(glob.glob(os.path.join(args.rois, "*_session.json"))):
        S = os.path.basename(sj)[:-len("_session.json")]
        try:
            d = json.load(open(sj))
            gt = pd.read_csv(os.path.join(args.rois, f"{S}_gt.csv"))
        except Exception as e:
            print(f"{S}: skip ({e})"); continue

        t_gt, ppg = gt.t_s.values, gt.ppg.values
        fs_gt = 1 / np.median(np.diff(t_gt))
        gt_bt, gt_ibi = gt_ibi_series(t_gt, ppg)
        if len(gt_ibi) < 8:
            print(f"{S}: insufficient GT beats"); continue

        for r in d["rows"]:
            if not r["snrOk"]:
                continue
            w0 = r["t"] - WIN
            m = (t_gt >= w0) & (t_gt <= r["t"])
            if m.sum() < int(6 * fs_gt):
                continue
            gt_hr = fft_peak(ppg[m], fs_gt)
            if np.isnan(gt_hr):
                continue
            row = dict(subject=S, t=r["t"], gt_hr=gt_hr, snr=r["snr"],
                       chrom_bpm=r["chromBpm"], cross=r["cross"])
            if r["bpm"] is not None:
                row["pos_bpm"] = r["bpm"]
                row["pos_err"] = r["bpm"] - gt_hr
            if r.get("chromBpm") and r["chromSnr"] and r["chromSnr"] >= 1.5:
                row["chrom_err"] = r["chromBpm"] - gt_hr
            hr_rows.append(row)

        beats = [b for b in d["beats"] if b["ibi"] is not None]
        if len(beats) >= 8:
            bt = np.array([b["t"] for b in beats])
            bi = np.array([b["ibi"] for b in beats])
            ours = rmssd_artifact_corrected(bi, smooth=3)
            span = float(bt[-1] - bt[0])
            m = (gt_bt >= bt[0]) & (gt_bt <= bt[-1])
            g_ibi = np.diff(gt_bt[m]) * 1000
            g = rmssd_artifact_corrected(g_ibi)
            hrv_rows.append(dict(
                subject=S, n_beats=len(beats), span_s=span,
                rmssd_ours=ours[0], sdnn_ours=ours[1], mean_hr_ours=ours[2],
                artifact_pct_ours=ours[3],
                rmssd_gt=g[0], sdnn_gt=g[1], mean_hr_gt=g[2], artifact_pct_gt=g[3],
                rmssd_ratio=(ours[0] / g[0]) if g[0] else np.nan))

    hr = pd.DataFrame(hr_rows)
    hrv = pd.DataFrame(hrv_rows)
    hr.to_csv(os.path.join(args.out, "hr_windows.csv"), index=False)
    hrv.to_csv(os.path.join(args.out, "hrv_subjects.csv"), index=False)

    summary = {}
    if len(hr):
        pe = hr.pos_err.dropna()
        ce = hr.chrom_err.dropna()
        pos = dict(n=int(len(pe)), mae=float(pe.abs().mean()),
                   rmse=float(np.sqrt((pe**2).mean())), bias=float(pe.mean()),
                   lo95=float(1.96 * pe.std()) if len(pe) > 1 else None)
        if len(pe) > 2:
            pos["pearson_r"] = float(np.corrcoef(hr.loc[pe.index, "gt_hr"],
                                                 hr.loc[pe.index, "pos_bpm"])[0, 1])
            hi = hr.loc[pe.index, "gt_hr"] > 100
            if hi.sum() > 10 and (~hi).sum() > 10:
                pos["mae_hr_gt100"] = float(pe[hi.values].abs().mean())
                pos["mae_hr_le100"] = float(pe[(~hi).values].abs().mean())
        summary["hr"] = dict(
            n_windows=len(hr), n_subjects=hr.subject.nunique(),
            median_snr=float(hr.snr.median()), pos=pos,
            chrom=(dict(n=int(len(ce)), mae=float(ce.abs().mean()),
                        rmse=float(np.sqrt((ce**2).mean())), bias=float(ce.mean()))
                   if len(ce) else None),
            chrom_agree_pct=float(100 * (hr.cross == True).mean()) if len(hr) else None,
        )
    if len(hrv):
        ok = hrv.dropna(subset=["rmssd_ours", "rmssd_gt"])
        rel = (ok.rmssd_ours - ok.rmssd_gt) / ok.rmssd_gt
        summary["hrv"] = dict(
            n_subjects=len(ok),
            median_rmssd_ours=float(ok.rmssd_ours.median()),
            median_rmssd_gt=float(ok.rmssd_gt.median()),
            median_rel_error=float(rel.abs().median()),
            mean_rel_error=float(rel.abs().mean()),
            median_artifact_pct_ours=float(ok.artifact_pct_ours.median()),
            within_2x_pct=float(100 * ((ok.rmssd_ours / ok.rmssd_gt).between(0.5, 2.0)).mean()),
        )
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()
