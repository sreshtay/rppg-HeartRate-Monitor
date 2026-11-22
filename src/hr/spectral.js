// rPPG BPM estimator. Band-passes the window to 0.87-3 Hz, picks
// the FFT peak with a soft continuity prior and a harmonic guard, then
// median-smooths a short history.

const MAX_HISTORY = 3;    // accepted readings kept for the median
const SNR_THRESHOLD = 3.0;
const PRIOR_SIGMA = 0.35;
const PRIOR_WEIGHT = 0.25; // continuity prior strength
const OUTLIER_BPM = 15;   // max deviation from the last accepted reading

export function estimateBpmFromWindow(x, fs) {
  return estimateBpmDetailed(x, fs).bpm;
}
const bpmHistory = [];
let rejectStreak = 0;
let lastHz = null;
let dspResetCount = 0;   // lets callers detect the internal 3-rejection reset

export function estimateBpmDetailed(x, fs) {
  if (!x || x.length < 64 || !Number.isFinite(fs) || fs <= 0) {
    return { bpm: null, snrOk: false };
  }

  let y = x.slice();
  const mean = y.reduce((a, b) => a + b, 0) / y.length;
  y = y.map(v => v - mean);

  const fHP = 0.87;
  const fLP = 3.0;
  y = biquadHighpass(y, fs, fHP);
  y = biquadLowpass(y, fs, fLP);

  const w = hann(y.length);
  const yw = y.map((v, i) => v * w[i]);
  const mag = rfftMag(yw);

  const kMin = Math.max(1, Math.ceil(fHP * y.length / fs));
  const kMax = Math.min(mag.length - 2, Math.floor(fLP * y.length / fs));
  if (kMax <= kMin) return { bpm: null, snrOk: false, filtered: y };

  const bandMag = mag.slice(kMin, kMax + 1);
  const noiseFloor = median(bandMag);
  const peakRaw = Math.max(...bandMag);
  const snr = noiseFloor > 0 ? peakRaw / noiseFloor : 0;
  if (noiseFloor <= 0 || snr < SNR_THRESHOLD) {
    return { bpm: null, snrOk: false, filtered: y, snr };
  }

  const weights = new Array(kMax - kMin + 1).fill(1.0);
  if (lastHz !== null) {
    const kPrior = lastHz * y.length / fs;
    for (let k = kMin; k <= kMax; k++) {
      const diffHz = (k - kPrior) * fs / y.length;
      const gauss = Math.exp(-(diffHz * diffHz) / (2 * PRIOR_SIGMA * PRIOR_SIGMA));
      weights[k - kMin] = 1.0 - PRIOR_WEIGHT + PRIOR_WEIGHT * gauss;
    }
  }

  let bestK = kMin, bestVal = -Infinity;
  for (let k = kMin; k <= kMax; k++) {
    const v = mag[k] * weights[k - kMin];
    if (v > bestVal) { bestVal = v; bestK = k; }
  }

  // prefer the sub-harmonic bin if the 2nd harmonic dominates.
  const kHalf = Math.round(bestK / 2);
  if (kHalf >= kMin && mag[kHalf] >= 0.6 * mag[bestK]) {
    bestK = kHalf;
  }

  // Parabolic interpolation for sub-bin accuracy
  let freqHz;
  if (bestK > 0 && bestK < mag.length - 1) {
    const alpha = mag[bestK - 1], beta = mag[bestK], gamma = mag[bestK + 1];
    const denom = alpha - 2 * beta + gamma;
    const delta = denom !== 0 ? 0.5 * (alpha - gamma) / denom : 0;
    freqHz = ((bestK + Math.max(-0.5, Math.min(0.5, delta))) * fs) / y.length;
  } else {
    freqHz = (bestK * fs) / y.length;
  }

  const rawBpm = freqHz * 60;
  if (rawBpm < 52 || rawBpm > 180) {
    return { bpm: null, snrOk: false, filtered: y, rawBpm, snr };
  }

  // reject readings too far from the last accepted one
  if (lastHz !== null) {
    const priorBpm = lastHz * 60;
    if (Math.abs(rawBpm - priorBpm) > OUTLIER_BPM) {
      rejectStreak++;
      if (rejectStreak >= 3) resetDsp();
      return { bpm: null, snrOk: true, filtered: y, rawBpm, snr };
    }
  }
  rejectStreak = 0;

  lastHz = freqHz;
  bpmHistory.push(rawBpm);
  if (bpmHistory.length > MAX_HISTORY) bpmHistory.shift();

  return { bpm: median(bpmHistory), snrOk: true, filtered: y, rawBpm, snr };
}

export function chromPeak(x, fs) {
  if (!x || x.length < 64 || !Number.isFinite(fs) || fs <= 0) {
    return { bpm: null, snr: 0 };
  }
  let y = x.slice();
  const mean = y.reduce((a, b) => a + b, 0) / y.length;
  y = y.map(v => v - mean);
  y = biquadHighpass(y, fs, 0.87);
  y = biquadLowpass(y, fs, 3.0);
  const w = hann(y.length);
  const mag = rfftMag(y.map((v, i) => v * w[i]));
  const kMin = Math.max(1, Math.ceil(0.87 * y.length / fs));
  const kMax = Math.min(mag.length - 2, Math.floor(3.0 * y.length / fs));
  if (kMax <= kMin) return { bpm: null, snr: 0 };
  const bandMag = mag.slice(kMin, kMax + 1);
  const noiseFloor = median(bandMag);
  const peakRaw = Math.max(...bandMag);
  const snr = noiseFloor > 0 ? peakRaw / noiseFloor : 0;
  let bestK = kMin;
  for (let k = kMin; k <= kMax; k++) if (mag[k] > mag[bestK]) bestK = k;
  let freqHz;
  if (bestK > 0 && bestK < mag.length - 1) {
    const alpha = mag[bestK - 1], beta = mag[bestK], gamma = mag[bestK + 1];
    const denom = alpha - 2 * beta + gamma;
    const delta = denom !== 0 ? 0.5 * (alpha - gamma) / denom : 0;
    freqHz = ((bestK + Math.max(-0.5, Math.min(0.5, delta))) * fs) / y.length;
  } else {
    freqHz = (bestK * fs) / y.length;
  }
  return { bpm: freqHz * 60, snr };
}

export function resetDsp() {
  bpmHistory.length = 0;
  lastHz = null;
  rejectStreak = 0;
  dspResetCount++;
}

export function getDspResetCount() {
  return dspResetCount;
}

function biquadLowpass(x, fs, fc) {
  const w0 = 2 * Math.PI * fc / fs, c = Math.cos(w0), s = Math.sin(w0);
  const alpha = s / (2 * 0.7071);
  const b0 = (1 - c) / 2, b1 = 1 - c, b2 = (1 - c) / 2;
  const a0 = 1 + alpha, a1 = -2 * c, a2 = 1 - alpha;
  return applyBiquad(x, b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
}

function biquadHighpass(x, fs, fc) {
  const w0 = 2 * Math.PI * fc / fs, c = Math.cos(w0), s = Math.sin(w0);
  const alpha = s / (2 * 0.7071);
  const b0 = (1 + c) / 2, b1 = -(1 + c), b2 = (1 + c) / 2;
  const a0 = 1 + alpha, a1 = -2 * c, a2 = 1 - alpha;
  return applyBiquad(x, b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
}

function applyBiquad(x, b0, b1, b2, a1, a2) {
  const y = new Array(x.length).fill(0);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const xi = x[i];
    const yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    y[i] = yi; x2 = x1; x1 = xi; y2 = y1; y1 = yi;
  }
  return y;
}

function hann(N) {
  return Array.from({ length: N }, (_, n) =>
    N <= 1 ? 1 : 0.5 * (1 - Math.cos(2 * Math.PI * n / (N - 1))));
}

function rfftMag(x) {
  const N = x.length, K = Math.floor(N / 2) + 1;
  const mag = new Array(K);
  for (let k = 0; k < K; k++) {
    let re = 0, im = 0;
    const f = -2 * Math.PI * k / N;
    for (let n = 0; n < N; n++) { re += x[n] * Math.cos(f * n); im += x[n] * Math.sin(f * n); }
    mag[k] = Math.sqrt(re * re + im * im);
  }
  return mag;
}

function median(arr) {
  if (!arr?.length) return null;
  const s = arr.slice().sort((a, b) => a - b), mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
