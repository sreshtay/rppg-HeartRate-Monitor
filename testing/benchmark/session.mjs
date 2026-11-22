import fs from "fs";
import { PosExtractor } from "./js/signal/pos.js";
import { estimateBpmDetailed, chromPeak } from "./js/hr/spectral.js";
import { HrvTracker } from "./js/hrv/index.js";

const [csvPath, outPath] = process.argv.slice(2);
const fpsArg = process.argv[4] ? parseFloat(process.argv[4]) : null;

// load ROI means
const lines = fs.readFileSync(csvPath, "utf8").trim().split("\n").slice(1);
const byT = new Map();
for (const line of lines) {
  const f = line.split(",");
  if (f.length < 5) continue;            
  const [t, roi, r, g, b] = f.map(Number);
  if (![t, roi, r, g, b].every(Number.isFinite)) continue;
  if (!byT.has(t)) byT.set(t, []);
  byT.get(t)[roi] = [r, g, b];
}
const frames = [...byT.entries()].sort((a, b) => a[0] - b[0])
  .map(([t, rgb]) => ({ t, rgb }));
// fps from median dt
const dts = [];
for (let i = 1; i < frames.length; i++) dts.push(frames[i].t - frames[i - 1].t);
dts.sort((a, b) => a - b);
const fps = fpsArg ?? 1 / dts[Math.floor(dts.length / 2)];

const pos = new PosExtractor({ seconds: 10, fps });
const hrv = new HrvTracker();
const CHROM_TOL_BPM = 5;
const CHROM_SNR_MIN = 1.5;

const rows = [];
let lastRppgBpm = null;
let nextT = frames[0].t + 9;
const tEnd = frames[frames.length - 1].t;

for (const f of frames) {
  pos.samples.push({ t: f.t, rgb: f.rgb });
  while (pos.samples.length && pos.samples[0].t < f.t - pos.seconds) pos.samples.shift();

  if (f.t >= nextT) {
    nextT = f.t + 1;
    const win = pos.values(0);
    const est = estimateBpmDetailed(win.y, 1 / win.dt);
    if (est.bpm != null && Number.isFinite(est.bpm)) lastRppgBpm = est.bpm;

    const winC = pos.chromValues(0);
    const chrom = chromPeak(winC.y, 1 / winC.dt);
    let cross = null;
    if (chrom.bpm != null && chrom.snr >= CHROM_SNR_MIN && est.bpm != null) {
      cross = Math.abs(chrom.bpm - est.bpm) <= CHROM_TOL_BPM;
    }

    const h = hrv.update(est.filtered ?? win.y, 1 / win.dt, win.t0, est.snrOk, lastRppgBpm);
    rows.push({
      t: f.t, bpm: est.bpm, rawBpm: est.rawBpm ?? null, snrOk: est.snrOk,
      snr: est.snr ?? null, chromBpm: chrom.bpm, chromSnr: chrom.snr, cross,
      hrvValid: h.valid, reason: h.reason ?? null, rmssd: h.rmssd ?? null,
      sdnn: h.sdnn ?? null, meanHr: h.meanHr ?? null,
      nBeats: h.nBeats ?? null, artifactPct: h.artifactPct ?? null,
      marginal: h.marginal ?? false,
    });
  }
}

fs.writeFileSync(outPath, JSON.stringify({ fps, tEnd, rows, beats: hrv.beats, roiSnr: pos.snr }, null, 1));
console.log(`${csvPath}: fps=${fps.toFixed(3)}, ${rows.length} per-second estimates -> ${outPath}`);
