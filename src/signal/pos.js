// windowed POS pulse extraction from per-ROI RGB means

const WIN_SEC = 2.5;          // POS window length (s)
const F_LO = 0.8, F_HI = 3.0; // band used for ROI quality (Hz)
const F_STEP = 0.05;
const PEAK_HALFWIDTH = 0.2;   // Hz around the peak counted as signal
const AGREE_SIGMA = 0.12;
const SNR_CAP = 50;

export class PosExtractor {
  /**
   * @param {{seconds?: number, fps?: number, winSec?: number, weighting?: 'equal'|'quality',
   *          method?: 'pos'|'ratio'}} opts
   */
  constructor({ seconds = 10, fps = 30, winSec = WIN_SEC, weighting = 'equal', method = 'pos' } = {}) {
    this.method = method;
    this.weighting = weighting;
    this.seconds = seconds;
    this.fps = fps;
    this.L = Math.max(8, Math.round(winSec * fps));
    /** @type {Array<{t:number, rgb:Array<number[]|null>}>} */
    this.samples = [];
    this.cache = null;
    this.cacheT = -Infinity;
    this.chromCache = null;
    this.chromCacheT = -Infinity;
    this.weights = [];
    this.snr = [];
  }

  /**
   * Read the mean R,G,B of every ROI from the current frame and store them.
   * @returns {boolean} true if a new sample was stored
   */
  push(frameCtx, rois, tsMs) {
    const t = tsMs / 1000;
    const rgb = rois.map(roi => roiMeanRgb(frameCtx, roi));
    if (rgb.every(v => v === null)) return false;

    const prev = this.samples[this.samples.length - 1];
    if (prev && sameFrame(prev.rgb, rgb)) return false;

    this.samples.push({ t, rgb });
    const limit = t - this.seconds;
    while (this.samples.length > 0 && this.samples[0].t < limit) this.samples.shift();
    return true;
  }

  /**
   * Evenly resampled pulse signal for the buffered window.
   * @returns {{ y: number[], t0: number, dt: number, n: number }}
   */
  values(maxAgeSec = 0.1) {
    const S = this.samples;
    if (S.length < 2) return { y: [], t0: 0, dt: 0, n: 0 };

    const tNew = S[S.length - 1].t;
    if (this.cache && tNew - this.cacheT < maxAgeSec) return this.cache;

    const t0 = S[0].t;
    const dt = 1 / this.fps;
    const n = Math.max(2, Math.floor((tNew - t0) / dt) + 1);
    const nRoi = S[0].rgb.length;

    const sigs = [], snrs = [], peaks = [];
    for (let k = 0; k < nRoi; k++) {
      const pts = S.filter(s => s.rgb[k]);
      if (pts.length < this.L + 2 || pts.length < 0.6 * S.length) {
        sigs.push(null); snrs.push(0); peaks.push(null); continue;
      }
      const ts = pts.map(p => p.t);
      const ch = [0, 1, 2].map(c => resample(ts, pts.map(p => p.rgb[k][c]), t0, dt, n));
      const h = this.method === 'ratio' ? ratioSignal(ch) : posWindowed(ch, this.L);
      if (!h) { sigs.push(null); snrs.push(0); peaks.push(null); continue; }
      const q = bandSnr(h, this.fps);
      sigs.push(h); snrs.push(q.snr); peaks.push(q.freq);
    }

    // only ROIs with good SNR contribute
    const GOOD_ROI_SNR = 3.5;
    const valid = sigs.map(s => s !== null);
    const nv = valid.filter(Boolean).length;
    let good = valid.map((v, k) => (v && snrs[k] >= GOOD_ROI_SNR ? 1 : 0));
    if (!good.some(Boolean)) good = valid.map(v => (v ? 1 : 0));
    const ng = good.reduce((a, b) => a + b, 0);
    let w = good.map(g => (g ? 1 / ng : 0));
    if (this.weighting === 'quality') {
      const pf = peaks.filter(f => f !== null);
      const consensus = median(pf);
      const q = sigs.map((s, k) => {
        if (!valid[k]) return 0;
        const agree = pf.length >= 2
          ? Math.exp(-0.5 * ((peaks[k] - consensus) / AGREE_SIGMA) ** 2)
          : 1;
        return snrs[k] * agree;
      });
      const sumQ = q.reduce((a, b) => a + b, 0);
      if (sumQ > 1e-9) w = q.map(v => v / sumQ);
    }

    const y = new Array(n).fill(0);
    for (let k = 0; k < nRoi; k++) {
      if (!sigs[k] || w[k] === 0) continue;
      for (let i = 0; i < n; i++) y[i] += w[k] * sigs[k][i];
    }

    this.weights = w;
    this.snr = snrs;
    this.cache = { y, t0, dt, n };
    this.cacheT = tNew;
    return this.cache;
  }

  /**
   * CHROM projection of the buffered RGB means:
   * Averaged over ROIs with enough valid data.
   * @param {number} maxAgeSec
   * @returns {{ y: number[], t0: number, dt: number, n: number }}
   */
  chromValues(maxAgeSec = 0.1) {
    const S = this.samples;
    if (S.length < 2) return { y: [], t0: 0, dt: 0, n: 0 };

    const tNew = S[S.length - 1].t;
    if (this.chromCache && tNew - this.chromCacheT < maxAgeSec) return this.chromCache;

    const t0 = S[0].t;
    const dt = 1 / this.fps;
    const n = Math.max(2, Math.floor((tNew - t0) / dt) + 1);
    const nRoi = S[0].rgb.length;

    const sigs = [];
    for (let k = 0; k < nRoi; k++) {
      const pts = S.filter(s => s.rgb[k]);
      if (pts.length < MIN_CHROM_SAMPLES || pts.length < 0.6 * S.length) continue;
      const ts = pts.map(p => p.t);
      const ch = [0, 1, 2].map(c => resample(ts, pts.map(p => p.rgb[k][c]), t0, dt, n));
      const s = chromSignal(ch);
      if (s) sigs.push(s);
    }
    if (!sigs.length) return { y: [], t0, dt, n: 0 };

    const y = new Array(n).fill(0);
    for (const s of sigs) {
      for (let i = 0; i < n; i++) y[i] += s[i] / sigs.length;
    }

    this.chromCache = { y, t0, dt, n };
    this.chromCacheT = tNew;
    return this.chromCache;
  }

  /** Dump the stored raw per-ROI RGB means as CSV. */
  dumpCsv() {
    const lines = ["t_s,roi,r_mean,g_mean,b_mean"];
    for (const s of this.samples) {
      s.rgb.forEach((v, k) => {
        lines.push(v
          ? `${s.t.toFixed(3)},${k},${v[0].toFixed(2)},${v[1].toFixed(2)},${v[2].toFixed(2)}`
          : `${s.t.toFixed(3)},${k},,,`);
      });
    }
    return lines.join("\n");
  }
}

const CLIP_LEVEL = 250;
const CLIP_FRAC = 0.05;
const BRIGHT_MEAN = 200;
const MIN_CHROM_SAMPLES = 64; // chromPeak needs at least 64 samples

function roiMeanRgb(frameCtx, roi) {
  const { x, y, w, h } = roi;
  if (w <= 0 || h <= 0) return null;
  const img = frameCtx.getImageData(x, y, w, h).data;
  const n = w * h;
  if (n === 0) return null;
  let sr = 0, sg = 0, sb = 0, nClip = 0;
  for (let i = 0; i < img.length; i += 4) {
    const r = img[i], g = img[i + 1], b = img[i + 2];
    sr += r; sg += g; sb += b;
    if (r >= CLIP_LEVEL || g >= CLIP_LEVEL || b >= CLIP_LEVEL) nClip++;
  }
  const r = sr / n, g = sg / n, b = sb / n;
  if (r < 1 || g < 1 || b < 1) return null;   // black frame
  if (nClip / n > CLIP_FRAC) return null;     // sunlight
  if (r > BRIGHT_MEAN || g > BRIGHT_MEAN || b > BRIGHT_MEAN) return null;
  return [r, g, b];
}

function sameFrame(a, b) {
  if (a.length !== b.length) return false;
  for (let k = 0; k < a.length; k++) {
    if ((a[k] === null) !== (b[k] === null)) return false;
    if (a[k] && (a[k][0] !== b[k][0] || a[k][1] !== b[k][1] || a[k][2] !== b[k][2])) return false;
  }
  return true;
}

/** Linear interpolation of (ts, vs) onto t0 + i*dt, i = 0..n-1. */
function resample(ts, vs, t0, dt, n) {
  const out = new Array(n);
  let j = 0;
  const last = ts.length - 1;
  for (let i = 0; i < n; i++) {
    const tg = t0 + i * dt;
    while (j < last - 1 && ts[j + 1] < tg) j++;
    if (tg <= ts[j]) { out[i] = vs[j]; continue; }
    if (tg >= ts[j + 1]) { out[i] = vs[j + 1]; continue; }
    const a = (tg - ts[j]) / (ts[j + 1] - ts[j]);
    out[i] = vs[j] + a * (vs[j + 1] - vs[j]);
  }
  return out;
}

/**
 * Windowed POS projection. ch = [R, G, B], equal length, evenly sampled.
 * @returns {number[]|null}
 */
function posWindowed(ch, L) {
  const [R, G, B] = ch;
  const n = R.length;
  if (n < L) return null;

  const out = new Array(n).fill(0);
  const cnt = new Array(n).fill(0);
  const s1 = new Array(L), s2 = new Array(L);

  for (let s = 0; s + L <= n; s++) {
    let mr = 0, mg = 0, mb = 0;
    for (let i = s; i < s + L; i++) { mr += R[i]; mg += G[i]; mb += B[i]; }
    mr /= L; mg /= L; mb /= L;
    if (mr <= 0 || mg <= 0 || mb <= 0) continue;

    // Temporal normalisation and projection onto the two POS axes
    let m1 = 0, m2 = 0;
    for (let i = 0; i < L; i++) {
      const rn = R[s + i] / mr, gn = G[s + i] / mg, bn = B[s + i] / mb;
      s1[i] = gn - bn;
      s2[i] = -2 * rn + gn + bn;
      m1 += s1[i]; m2 += s2[i];
    }
    m1 /= L; m2 /= L;
    let v1 = 0, v2 = 0;
    for (let i = 0; i < L; i++) { v1 += (s1[i] - m1) ** 2; v2 += (s2[i] - m2) ** 2; }
    const sd1 = Math.sqrt(v1 / L), sd2 = Math.sqrt(v2 / L);
    const alpha = sd2 > 1e-12 ? sd1 / sd2 : 0;

    let mh = 0;
    const h = new Array(L);
    for (let i = 0; i < L; i++) { h[i] = s1[i] + alpha * s2[i]; mh += h[i]; }
    mh /= L;
    for (let i = 0; i < L; i++) { out[s + i] += h[i] - mh; cnt[s + i]++; }
  }

  // Average the overlapping windows
  for (let i = 0; i < n; i++) out[i] = cnt[i] ? -out[i] / cnt[i] : 0;
  return out;
}

/**
 * Narrow-band SNR in F_LO..F_HI: power within +-PEAK_HALFWIDTH of the strongest
 * peak divided by the rest of the band. Also returns the peak frequency.
 */
function bandSnr(x, fs) {
  const N = x.length;
  if (N < 32) return { snr: 0, freq: null };
  let m = 0; for (const v of x) m += v; m /= N;
  const xw = new Array(N);
  for (let i = 0; i < N; i++) xw[i] = (x[i] - m) * 0.5 * (1 - Math.cos((2 * Math.PI * i) / (N - 1)));

  const freqs = [], pw = [];
  for (let f = F_LO; f <= F_HI + 1e-9; f += F_STEP) {
    const om = (2 * Math.PI * f) / fs;
    let re = 0, im = 0;
    for (let i = 0; i < N; i++) { re += xw[i] * Math.cos(om * i); im -= xw[i] * Math.sin(om * i); }
    freqs.push(f); pw.push(re * re + im * im);
  }
  let pk = 0;
  for (let i = 1; i < pw.length; i++) if (pw[i] > pw[pk]) pk = i;
  const fp = freqs[pk];
  let sig = 0, tot = 0;
  for (let i = 0; i < pw.length; i++) {
    tot += pw[i];
    if (Math.abs(freqs[i] - fp) <= PEAK_HALFWIDTH) sig += pw[i];
  }
  const noise = tot - sig;
  const snr = noise > 1e-18 ? Math.min(SNR_CAP, sig / noise) : (sig > 0 ? SNR_CAP : 0);
  return { snr, freq: fp };
}

function median(a) {
  if (!a.length) return null;
  const s = a.slice().sort((p, q) => p - q), m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/**
 * CHROM chrominance signal: channels normalised by their window means, then
 * X = 3R - 2G, Y = 1.5R + G - 1.5B, S = X - alpha*Y with alpha = std(X)/std(Y).
 * Band-passing is left to the caller (chromPeak filters 0.87-3 Hz).
 * @param {number[][]} ch [R, G, B], equal length, evenly sampled
 * @returns {number[]|null}
 */
function chromSignal(ch) {
  const [R, G, B] = ch;
  const n = R.length;
  if (n < MIN_CHROM_SAMPLES) return null;
  const mr = mean(R), mg = mean(G), mb = mean(B);
  if (mr <= 0 || mg <= 0 || mb <= 0) return null;
  const X = new Array(n), Y = new Array(n);
  for (let i = 0; i < n; i++) {
    const rn = R[i] / mr, gn = G[i] / mg, bn = B[i] / mb;
    X[i] = 3 * rn - 2 * gn;
    Y[i] = 1.5 * rn + gn - 1.5 * bn;
  }
  const sy = std(Y);
  if (sy < 1e-12) return null;
  const alpha = std(X) / sy;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = X[i] - alpha * Y[i];
  return out;
}

function mean(a) {
  let s = 0; for (const v of a) s += v;
  return s / a.length;
}

function std(a) {
  const m = mean(a);
  let v = 0; for (const x of a) v += (x - m) ** 2;
  return Math.sqrt(v / a.length);
}

function ratioSignal([R, G, B]) {
  const out = R.map((r, i) => 2 * r / G[i] + B[i] / G[i] - 3);
  let m = 0; for (const v of out) m += v; m /= out.length;
  return out.map(v => v - m);
}
