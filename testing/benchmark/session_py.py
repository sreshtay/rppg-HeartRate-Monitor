import sys, json, math, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import PosExtractor, estimate_bpm_detailed, chrom_peak, HrvTracker, reset_dsp

csv_path, out_path = sys.argv[1], sys.argv[2]
fps_arg = float(sys.argv[3]) if len(sys.argv) > 3 else None

by_t = {}
for line in open(csv_path).read().strip().split("\n")[1:]:
    f = line.split(",")
    if len(f) < 5:
        continue
    t, roi, r, g, b = [float(v) for v in f[:5]]
    if not all(math.isfinite(v) for v in (t, roi, r, g, b)):
        continue
    by_t.setdefault(t, [None, None, None])[int(roi)] = [r, g, b]
frames = sorted(by_t.items())
dts = sorted(frames[i][0] - frames[i - 1][0] for i in range(1, len(frames)))
fps = fps_arg if fps_arg else 1 / dts[len(dts) // 2]

reset_dsp()
pos = PosExtractor(seconds=10, fps=fps)
hrv = HrvTracker()
CHROM_TOL_BPM, CHROM_SNR_MIN = 5, 1.5
rows, last_rppg_bpm = [], None
next_t = frames[0][0] + 9

for t, rgb in frames:
    pos.samples.append((t, rgb))
    while pos.samples and pos.samples[0][0] < t - pos.seconds:
        pos.samples.pop(0)
    if t >= next_t:
        next_t = t + 1
        win = pos.values(0)
        est = estimate_bpm_detailed(win["y"], 1 / win["dt"])
        if est.get("bpm") is not None and math.isfinite(est["bpm"]):
            last_rppg_bpm = est["bpm"]
        win_c = pos.chrom_values(0)
        chrom = chrom_peak(win_c["y"], 1 / win_c["dt"])
        cross = None
        if chrom["bpm"] is not None and chrom["snr"] >= CHROM_SNR_MIN and est.get("bpm") is not None:
            cross = bool(abs(chrom["bpm"] - est["bpm"]) <= CHROM_TOL_BPM)
        h = hrv.update(est.get("filtered") or win["y"], 1 / win["dt"], win["t0"],
                       est["snr_ok"], last_rppg_bpm)
        rows.append({
            "t": t, "bpm": est.get("bpm"), "rawBpm": est.get("raw_bpm"),
            "snrOk": est["snr_ok"], "snr": est.get("snr"),
            "chromBpm": chrom["bpm"], "chromSnr": chrom["snr"], "cross": cross,
            "hrvValid": h.get("valid", False), "reason": h.get("reason"),
            "rmssd": h.get("rmssd"), "sdnn": h.get("sdnn"), "meanHr": h.get("mean_hr"),
            "nBeats": h.get("n_beats"), "artifactPct": h.get("artifact_pct"),
            "marginal": h.get("marginal", False),
        })

json.dump({"fps": fps, "tEnd": frames[-1][0], "rows": rows,
           "beats": hrv.beats, "roiSnr": pos.snr},
          open(out_path, "w"), indent=1)
print(f"{csv_path}: fps={fps:.3f}, {len(rows)} estimates -> {out_path}")
