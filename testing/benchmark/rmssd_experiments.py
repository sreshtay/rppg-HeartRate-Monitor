"""RMSSD improvement variants vs oximeter ground truth:
A as-is, B 3-beat IBI moving median, C SNR-based de-bias, D B+C.
"""
import json, glob, os, sys, math
import numpy as np
import pandas as pd
sys.path.insert(0, "/workspace/benchmark")
from pipeline import _median

def gt_rmssd_for_span(gt_t, gt_ppg, t0, t1):
    from scipy.signal import find_peaks, butter, sosfiltfilt
    fs = 1 / np.median(np.diff(gt_t))
    sos = butter(2, [0.5, 5.0], btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, gt_ppg)
    x = (x - x.min()) / (np.ptp(x) + 1e-12)
    pk, _ = find_peaks(x, height=0.4, distance=int(0.25 * fs))
    bt = gt_t[pk]
    m = (bt >= t0) & (bt <= t1)
    ibi = np.diff(bt[m]) * 1000
    if len(ibi) < 8:
        return np.nan, np.nan
    med = pd.Series(ibi).rolling(5, center=True, min_periods=1).median().values
    bad = np.abs(ibi - med) > 0.30 * med
    c = ibi.copy(); c[bad] = med[bad]
    d = np.diff(c)
    return float(np.sqrt(np.mean(d * d))), float(100 * bad.mean())

def rmssd_from_ibi(ibi, smooth=None):
    """30% local-median artifact correction, then 3-beat moving-median smoothing, then RMSSD."""
    ibi = np.asarray(ibi, float)
    med = pd.Series(ibi).rolling(5, center=True, min_periods=1).median().values
    bad = np.abs(ibi - med) > 0.30 * med
    ibi = ibi.copy(); ibi[bad] = med[bad]
    if smooth:
        ibi = pd.Series(ibi).rolling(smooth, center=True, min_periods=1).median().values
    d = np.diff(ibi)
    return float(np.sqrt(np.mean(d * d)))

def main(rois="rois"):
    rows = []
    for f in sorted(glob.glob(f"{rois}/*_session_py.json")):
        S = os.path.basename(f)[: -len("_session_py.json")]
        d = json.load(open(f))
        gt = pd.read_csv(f"{rois}/{S}_gt.csv")
        beats = [b for b in d["beats"] if b["ibi"] is not None]
        if len(beats) < 8:
            continue
        bt = np.array([b["t"] for b in beats]); bi = np.array([b["ibi"] for b in beats])
        snrs = [r["snr"] for r in d["rows"] if r["snrOk"] and r["snr"]]
        med_snr = float(np.median(snrs)) if snrs else np.nan
        r_meas = rmssd_from_ibi(bi)
        r_sm3 = rmssd_from_ibi(bi, smooth=3)
        r_gt, art_gt = gt_rmssd_for_span(gt.t_s.values, gt.ppg.values, bt[0], bt[-1])
        if np.isnan(r_gt):
            continue
        rows.append(dict(subject=S, rmssd=r_meas, rmssd_sm3=r_sm3, rmssd_gt=r_gt,
                         snr=med_snr, art_gt=art_gt,
                         var_excess=max(r_meas**2 - r_gt**2, 0.0)))
    df = pd.DataFrame(rows)
    print(f"subjects: {len(df)} | median GT RMSSD {df.rmssd_gt.median():.1f} ms")

    ok = df[(df.var_excess > 0) & df.snr.notna()]
    logS = np.log(np.sqrt(ok.var_excess / 2))
    A = np.vstack([np.ones(len(ok)), ok.snr.values]).T
    coefs = []
    for i in range(len(ok)):
        m = np.ones(len(ok), bool); m[i] = False
        c, *_ = np.linalg.lstsq(A[m], logS[m], rcond=None)
        coefs.append(c)
    ok_pos = {idx: p for p, idx in enumerate(ok.index)}
    corr = []
    for idx, row in df.iterrows():
        if idx in ok_pos:
            c = coefs[ok_pos[idx]]
            sj = math.exp(c[0] + c[1] * row.snr)
        else:
            sj = np.nan
        corr.append(np.sqrt(max(row.rmssd ** 2 - 2 * sj ** 2, (0.3 * row.rmssd_gt) ** 2))
                    if not np.isnan(sj) else np.nan)
    df["rmssd_debias"] = corr
    df["rmssd_both"] = [np.sqrt(max(b ** 2 - 2 * s ** 2, (0.3 * g) ** 2))
                        for b, s, g in zip(df.rmssd_sm3, corr, df.rmssd_gt)]

    def report(name, col):
        rel = (df[col] - df.rmssd_gt) / df.rmssd_gt
        within2 = 100 * (df[col] / df.rmssd_gt).between(0.5, 2.0).mean()
        print(f"{name:34s} median |rel err| {rel.abs().median()*100:5.1f}% | mean {rel.abs().mean()*100:5.1f}% | within 2x {within2:.0f}% | bias {rel.median()*100:+.0f}%")

    sm5 = {}
    for S in df.subject:
        d2 = json.load(open(f"{rois}/{S}_session_py.json"))
        bi5 = [b["ibi"] for b in d2["beats"] if b["ibi"] is not None]
        sm5[S] = rmssd_from_ibi(bi5, smooth=5)
    df["rmssd_sm5"] = df.subject.map(sm5)
    report("A. as-is", "rmssd")
    report("B. 3-beat IBI median smoothing", "rmssd_sm3")
    report("B5. 5-beat IBI median smoothing", "rmssd_sm5")
    report("C. SNR-debias (LOO)", "rmssd_debias")
    report("D. smoothing + SNR-debias", "rmssd_both")
    print(f"\nsigma_j model: sigma = exp(a + b*SNR), median sigma_j = "
          f"{np.median(np.sqrt(ok.var_excess/2)):.0f} ms | corr(log sigma, SNR) = "
          f"{np.corrcoef(logS, ok.snr)[0,1]:.3f}")
    df.to_csv("rmssd_experiments.csv", index=False)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rois")
