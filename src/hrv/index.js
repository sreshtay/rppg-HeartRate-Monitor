// Stage 1 heart-rate variability. Detects beats in the filtered
// signal, times them against a persistent template for sub-sample IBI accuracy,
// and reports RMSSD/SDNN over a rolling 60 s window with artifact correction.

const REFRACTORY_S = 0.25;        // min beat spacing (180 BPM max)
const PEAK_THRESH_FRAC = 0.5;     // peak threshold, fraction of robust peak-to-peak range
const VALLEY_FRAC = 0.3;         
const ARTIFACT_DEV = 0.30;        // IBI deviating >30% from local median is artifact
const MAX_ARTIFACT_PCT = 5;       // window is low-quality above this artifact share
const MARGINAL_ARTIFACT_PCT = 20; // 5-20%: still report, but tagged low-quality
const RMSSD_SMOOTH_BEATS = 3;
const WINDOW_SECS = 60;           // rolling HRV window
const MIN_RUN = 3;                // min consecutive intervals before a run is used
const MIN_BEATS = 30;             // min beats in the window
const MIN_SPAN_SECS = 30;         // min seconds of valid measured data. Gaps don't count
const DEDUPE_S = 0.2;             
const REFRACTORY_FRAC = 0.7;      // min beat spacing
const EDGE_MARGIN_S = 1.5;        

export class HrvTracker {
  constructor(opts = {}) {
    this.windowSecs = opts.windowSecs ?? WINDOW_SECS;
    this.minBeats = opts.minBeats ?? MIN_BEATS;
    this.minSpanSecs = opts.minSpanSecs ?? MIN_SPAN_SECS;
    this.maxArtifactPct = opts.maxArtifactPct ?? MAX_ARTIFACT_PCT;
    /** @type {Array<{t: number, ibi: number}>} beat times (s) + IBI (ms) */
    this.beats = [];
    this.lastBeatT = null;
    /** Persistent beat-shape template */
    this.tpl = null;
    /** Last trusted heart rate (BPM) from the FFT tracker */
    this.lastHr = null;
    this.pendingBreak = true;
    this.invalidUntil = -Infinity;
  }

  reset() {
    this.beats.length = 0;
    this.lastBeatT = null;
    this.tpl = null;
    this.lastHr = null;
    this.pendingBreak = true;
    this.invalidUntil = -Infinity;
  }

  /**
   * Accumulate beats from one filtered signal window and compute HRV.
   * Call once per second with the same window given to estimateBpmDetailed.
   */
  update(y, fs, t0 = 0, qualityOk = true, hrBpm = null) {
    const haveWindow = y && y.length >= 16 && Number.isFinite(fs) && fs > 0;
    const now = haveWindow ? t0 + y.length / fs : null; // end of this window (s)

    if (!qualityOk) {
      this.pendingBreak = true;
      if (now !== null) this.invalidUntil = Math.max(this.invalidUntil, now);
    }

    if (!haveWindow) {
      return { valid: false, reason: "no-signal" };
    }

    if (Number.isFinite(hrBpm) && hrBpm > 30 && hrBpm < 220) this.lastHr = hrBpm;

    if (qualityOk) {
      const res = timeWindow(y, fs, t0, this.tpl, this.lastHr);
      this.tpl = res.tpl;
      for (const t of res.times) {
        if (t <= this.invalidUntil) continue;
        if (this.lastBeatT === null || t > this.lastBeatT + DEDUPE_S) {
          const ibi = (this.lastBeatT === null || this.pendingBreak) ? null : (t - this.lastBeatT) * 1000; // ms
          this.beats.push({ t, ibi });
          this.lastBeatT = t;
          this.pendingBreak = false;
        }
      }
    }

    while (this.beats.length && this.beats[0].t < now - this.windowSecs - 2) {
      this.beats.shift();
    }

    // Group beats into runs of consecutive valid intervals; when ibi === null starts a new run.
    const runs = [];
    let cur = [];
    for (const b of this.beats) {
      if (b.ibi === null) { if (cur.length) runs.push(cur); cur = []; }
      else cur.push(b);
    }
    if (cur.length) runs.push(cur);

    const usable = runs.filter(r => r.length >= MIN_RUN);
    const nUsed = usable.reduce((a, r) => a + r.length, 0);
    const measuredSecs = usable.reduce((a, r) => a + r.reduce((x, b) => x + b.ibi, 0), 0) / 1000;

    if (nUsed < 2) {
      return { valid: false, reason: "collecting", nBeats: nUsed, spanSecs: 0 };
    }
    if (nUsed < this.minBeats || measuredSecs < this.minSpanSecs) {
      return { valid: false, reason: "collecting", nBeats: nUsed, spanSecs: measuredSecs };
    }

    // Artifact detection & correction inside each run
    let nArtifacts = 0;
    const cleanedRuns = usable.map(run => {
      const raw = run.map(b => b.ibi);
      const cleaned = raw.slice();
      for (let i = 0; i < raw.length; i++) {
        const neighbors = [];
        for (let j = Math.max(0, i - 2); j <= Math.min(raw.length - 1, i + 2); j++) {
          if (j !== i) neighbors.push(raw[j]);
        }
        const med = median(neighbors);
        if (med > 0 && Math.abs(raw[i] - med) / med > ARTIFACT_DEV) {
          cleaned[i] = med; // local median replacement
          nArtifacts++;
        }
      }
      return { raw, cleaned };
    });
    const artifactPct = (100 * nArtifacts) / nUsed;
    if (artifactPct > MARGINAL_ARTIFACT_PCT) {
      return { valid: false, reason: "noisy", nBeats: nUsed, artifactPct, spanSecs: measuredSecs };
    }

    const diffs = [];
    for (const { cleaned } of cleanedRuns) {
      const s = movingMedian(cleaned, RMSSD_SMOOTH_BEATS);
      for (let i = 1; i < s.length; i++) diffs.push(s[i] - s[i - 1]);
    }
    const rmssd = Math.sqrt(diffs.reduce((a, d) => a + d * d, 0) / diffs.length);
    const allCleaned = cleanedRuns.flatMap(r => r.cleaned);
    const mean = allCleaned.reduce((a, b) => a + b, 0) / allCleaned.length;
    const sdnn = Math.sqrt(allCleaned.reduce((a, b) => a + (b - mean) ** 2, 0) / allCleaned.length);
    const meanHr = 60000 / median(cleanedRuns.flatMap(r => r.raw));

    return {
      valid: true, marginal: artifactPct > this.maxArtifactPct, rmssd, sdnn, meanHr,
      nBeats: nUsed, artifactPct, spanSecs: measuredSecs, nSegments: usable.length,
    };
  }
}

function timeWindow(y, fs, t0, prevTpl, hrBpm) {
  const offL = Math.round(0.10 * fs); // samples before the raw peak
  const offR = Math.round(0.55 * fs); // samples after
  const L = offL + offR + 1;
  const UP = 20; 
  const X0 = 3; 
  const SINC_HALF = 6;
  const sinc = (d) => (d === 0 ? 1 : Math.sin(Math.PI * d) / (Math.PI * d));

  const interpSinc = (arr, x) => {
    const i0 = Math.floor(x);
    let s = 0;
    for (let n = i0 - SINC_HALF + 1; n <= i0 + SINC_HALF; n++) {
      const v = arr[n];
      if (v === undefined) continue;
      const d = x - n;
      if (d === 0) { s += v; continue; }
      s += v * sinc(d) * (0.54 + 0.46 * Math.cos((Math.PI * d) / SINC_HALF));
    }
    return s;
  };

  const upsampleSinc = (tpl) => {
    const half = L / 2;
    const fine = new Array((L + 2 * X0) * UP);
    for (let i = 0; i < fine.length; i++) {
      const x = i / UP - X0;
      let s = 0;
      for (let n = 0; n < L; n++) {
        const d = x - n;
        if (Math.abs(d) >= half) continue;
        s += tpl[n] * sinc(d) * (0.54 + 0.46 * Math.cos((Math.PI * d) / half));
      }
      fine[i] = s;
    }
    return fine;
  };

  // Average beat segments at fractional centers
  const buildCoarse = (centers) => {
    const coarse = new Array(L).fill(0);
    let n = 0;
    for (const c of centers) {
      const start = c - offL;
      if (start - SINC_HALF < 0 || start + L + SINC_HALF >= y.length) continue;
      for (let k = 0; k < L; k++) coarse[k] += interpSinc(y, start + k);
      n++;
    }
    if (n < 2) return null;
    for (let k = 0; k < L; k++) coarse[k] /= n;
    const m = coarse.reduce((a, b) => a + b, 0) / L;
    for (let k = 0; k < L; k++) coarse[k] -= m;
    return coarse;
  };

  const fineShift = (center, fineTpl) => {
    if (center - offL < 0 || center - offL + L > y.length) return null;
    let best = 0, bestC = -Infinity;
    for (let pi = -X0 * UP; pi <= X0 * UP; pi++) {
      let c = 0;
      for (let k = 0; k < L; k++) {
        c += y[center - offL + k] * fineTpl[(k + X0) * UP - pi];
      }
      if (c > bestC) { bestC = c; best = pi / UP; }
    }
    return best;
  };

  // Peak picking
  const sorted = y.slice().sort((a, b) => a - b);
  const lo = sorted[Math.floor(0.1 * (sorted.length - 1))];
  const hi = sorted[Math.floor(0.9 * (sorted.length - 1))];
  const thr = lo + PEAK_THRESH_FRAC * (hi - lo);

  const maxima = [];
  for (let i = 1; i < y.length - 1; i++) {
    if (y[i] > y[i - 1] && y[i] >= y[i + 1] && y[i] >= thr) maxima.push({ i, a: y[i] });
  }
  if (maxima.length < 2) return { times: [], tpl: prevTpl };

  const refr = hrBpm ? Math.max(REFRACTORY_S, (REFRACTORY_FRAC * 60) / hrBpm) : REFRACTORY_S;
  const kept = [];
  for (const m of maxima) {
    const last = kept[kept.length - 1];
    if (last) {
      const dt = (m.i - last.i) / fs;
      if (dt < refr) {
        if (m.a > last.a) kept[kept.length - 1] = m; // keep the taller peak
        continue;
      }
      const valley = lo + VALLEY_FRAC * (last.a - lo);
      let dipped = false;
      for (let i = last.i + 1; i < m.i; i++) {
        if (y[i] < valley) { dipped = true; break; }
      }
      if (!dipped) continue;
    }
    kept.push(m);
  }

  const edge = Math.round(EDGE_MARGIN_S * fs);
  const usable = kept.filter(m => m.i - offL >= 0 && m.i + offR + edge < y.length);
  if (usable.length < 2) return { times: [], tpl: prevTpl };

  const timeWith = (fineTpl) => usable.map(m => {
    const d = fineShift(m.i, fineTpl);
    return d === null ? null : t0 + (m.i + d) / fs;
  }).filter(t => t !== null);

  if (prevTpl) {
    const times = timeWith(prevTpl.fine);
    if (!times.length) return { times, tpl: prevTpl };
    // Blend this window's beats into the template
    const centers = times.map(t => (t - t0) * fs);
    const winCoarse = buildCoarse(centers);
    if (!winCoarse) return { times, tpl: prevTpl };
    const n = prevTpl.n + 1;
    const a = 1 / Math.min(n, 33);
    const coarse = prevTpl.coarse.map((v, k) => (1 - a) * v + a * winCoarse[k]);
    return { times, tpl: { coarse, fine: upsampleSinc(coarse), n } };
  }

  let centers = usable.map(m => m.i);
  let coarse = null;
  for (let iter = 0; iter < 3; iter++) {
    coarse = buildCoarse(centers);
    if (!coarse) return { times: [], tpl: null };
    const fine = upsampleSinc(coarse);
    centers = usable.map((m, i) => m.i + (fineShift(Math.round(centers[i]), fine) ?? 0));
  }
  coarse = buildCoarse(centers); // final average at the converged centers
  if (!coarse) return { times: [], tpl: null };
  const fine = upsampleSinc(coarse);
  const times = timeWith(fine);
  return { times, tpl: { coarse, fine, n: 1 } };
}

function median(arr) {
  if (!arr?.length) return 0;
  const s = arr.slice().sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function movingMedian(arr, w) {
  if (!w || w < 3) return arr.slice();
  const h = Math.floor(w / 2), out = arr.slice();
  for (let i = h; i < arr.length - h; i++) out[i] = median(arr.slice(i - h, i + h + 1));
  return out;
}
