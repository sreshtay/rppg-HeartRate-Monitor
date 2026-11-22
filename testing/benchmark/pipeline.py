"""Python version of the pipeline
"""
import math
import numpy as np

# ── pos.js constants ─────────────────────────────────────────────────────────
WIN_SEC = 2.5
F_LO, F_HI = 0.8, 3.0
F_STEP = 0.05
PEAK_HALFWIDTH = 0.2
AGREE_SIGMA = 0.12
SNR_CAP = 50

# ── spectral.js constants ────────────────────────────────────────────────────
MAX_HISTORY = 3
SNR_THRESHOLD = 3.0
PRIOR_SIGMA = 0.35
PRIOR_WEIGHT = 0.25
OUTLIER_BPM = 15
F_HP, F_LP = 0.87, 3.0

# ── hrv/index.js constants ───────────────────────────────────────────────────
REFRACTORY_S = 0.25
PEAK_THRESH_FRAC = 0.5
VALLEY_FRAC = 0.3
ARTIFACT_DEV = 0.30
MAX_ARTIFACT_PCT = 5
MARGINAL_ARTIFACT_PCT = 20
RMSSD_SMOOTH_BEATS = 3
WINDOW_SECS = 60
MIN_RUN = 3
MIN_BEATS = 30
MIN_SPAN_SECS = 30
DEDUPE_S = 0.2
REFRACTORY_FRAC = 0.7
EDGE_MARGIN_S = 1.5


def _median(a):
    if a is None or len(a) == 0:
        return None
    s = sorted(a)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def resample(ts, vs, t0, dt, n):
    """Linear interpolation onto t0 + i*dt."""
    ts = list(ts); vs = list(vs)
    out = [0.0] * n
    j = 0
    last = len(ts) - 1
    for i in range(n):
        tg = t0 + i * dt
        while j < last - 1 and ts[j + 1] < tg:
            j += 1
        if tg <= ts[j]:
            out[i] = vs[j]; continue
        if tg >= ts[j + 1]:
            out[i] = vs[j + 1]; continue
        a = (tg - ts[j]) / (ts[j + 1] - ts[j])
        out[i] = vs[j] + a * (vs[j + 1] - vs[j])
    return out


def pos_windowed(ch, L):
    """POS sliding window with overlap-add."""
    R, G, B = ch
    n = len(R)
    if n < L:
        return None
    out = [0.0] * n
    cnt = [0] * n
    for s in range(0, n - L + 1):
        mr = mg = mb = 0.0
        for i in range(s, s + L):
            mr += R[i]; mg += G[i]; mb += B[i]
        mr /= L; mg /= L; mb /= L
        if mr <= 0 or mg <= 0 or mb <= 0:
            continue
        m1 = m2 = 0.0
        s1 = [0.0] * L; s2 = [0.0] * L
        for i in range(L):
            rn = R[s + i] / mr; gn = G[s + i] / mg; bn = B[s + i] / mb
            s1[i] = gn - bn
            s2[i] = -2 * rn + gn + bn
            m1 += s1[i]; m2 += s2[i]
        m1 /= L; m2 /= L
        v1 = v2 = 0.0
        for i in range(L):
            v1 += (s1[i] - m1) ** 2
            v2 += (s2[i] - m2) ** 2
        sd1 = math.sqrt(v1 / L); sd2 = math.sqrt(v2 / L)
        alpha = sd1 / sd2 if sd2 > 1e-12 else 0.0
        mh = 0.0
        h = [0.0] * L
        for i in range(L):
            h[i] = s1[i] + alpha * s2[i]
            mh += h[i]
        mh /= L
        for i in range(L):
            out[s + i] += h[i] - mh
            cnt[s + i] += 1
    for i in range(n):
        out[i] = -out[i] / cnt[i] if cnt[i] else 0.0
    return out


def band_snr(x, fs):
    """Narrow-band SNR in 0.8-3 Hz."""
    N = len(x)
    if N < 32:
        return 0.0, None
    m = sum(x) / N
    xw = [(x[i] - m) * 0.5 * (1 - math.cos(2 * math.pi * i / (N - 1))) for i in range(N)]
    freqs, pw = [], []
    f = F_LO
    while f <= F_HI + 1e-9:
        om = 2 * math.pi * f / fs
        re = im = 0.0
        for i in range(N):
            re += xw[i] * math.cos(om * i)
            im -= xw[i] * math.sin(om * i)
        freqs.append(f); pw.append(re * re + im * im)
        f += F_STEP
    pk = 0
    for i in range(1, len(pw)):
        if pw[i] > pw[pk]:
            pk = i
    fp = freqs[pk]
    sig = tot = 0.0
    for i in range(len(pw)):
        tot += pw[i]
        if abs(freqs[i] - fp) <= PEAK_HALFWIDTH:
            sig += pw[i]
    noise = tot - sig
    if noise > 1e-18:
        snr = min(SNR_CAP, sig / noise)
    else:
        snr = SNR_CAP if sig > 0 else 0.0
    return snr, fp


def chrom_signal(ch):
    """CHROM pulse signal from one ROI's [R,G,B]."""
    R, G, B = ch
    n = len(R)
    if n < 32:
        return None
    mr = sum(R) / n; mg = sum(G) / n; mb = sum(B) / n
    if mr <= 0 or mg <= 0 or mb <= 0:
        return None
    xs = [0.0] * n; ys = [0.0] * n
    mx = my = 0.0
    for i in range(n):
        rn, gn, bn = R[i] / mr, G[i] / mg, B[i] / mb
        xs[i] = 3 * rn - 2 * gn
        ys[i] = 1.5 * rn + gn - 1.5 * bn
        mx += xs[i]; my += ys[i]
    mx /= n; my /= n
    vx = vy = 0.0
    for i in range(n):
        xs[i] -= mx; ys[i] -= my
        vx += xs[i] * xs[i]; vy += ys[i] * ys[i]
    alpha = math.sqrt(vx / vy) if vy > 1e-12 else 0.0
    out = [0.0] * n
    m = 0.0
    for i in range(n):
        out[i] = xs[i] - alpha * ys[i]
        m += out[i]
    m /= n
    for i in range(n):
        out[i] -= m
    return out


class PosExtractor:
    """Port of pos.js PosExtractor."""

    def __init__(self, seconds=10, fps=30, win_sec=WIN_SEC):
        self.seconds = seconds
        self.fps = fps
        self.L = max(8, round(win_sec * fps))
        self.samples = []   # list of (t, [rgb or None per roi])
        self.cache = None
        self.cache_t = -math.inf
        self.chrom_cache = None
        self.chrom_cache_t = -math.inf
        self.weights = []
        self.snr = []

    def values(self, max_age_sec=0.1):
        S = self.samples
        if len(S) < 2:
            return None
        t_new = S[-1][0]
        if self.cache and t_new - self.cache_t < max_age_sec:
            return self.cache
        t0 = S[0][0]
        dt = 1 / self.fps
        n = max(2, math.floor((t_new - t0) / dt) + 1)
        n_roi = len(S[0][1])

        sigs, snrs, peaks = [], [], []
        for k in range(n_roi):
            pts = [(t, rgb[k]) for t, rgb in S if rgb[k] is not None]
            if len(pts) < self.L + 2 or len(pts) < 0.6 * len(S):
                sigs.append(None); snrs.append(0.0); peaks.append(None); continue
            ts = [p[0] for p in pts]
            ch = [resample(ts, [p[1][c] for p in pts], t0, dt, n) for c in range(3)]
            h = pos_windowed(ch, self.L)
            if h is None:
                sigs.append(None); snrs.append(0.0); peaks.append(None); continue
            q, freq = band_snr(h, self.fps)
            sigs.append(h); snrs.append(q); peaks.append(freq)

        valid = [s is not None for s in sigs]
        best_snr = max(snrs) if snrs else 0.0
        good = [1 if (valid[k] and snrs[k] >= 0.6 * best_snr) else 0 for k in range(n_roi)]
        ng = sum(good)
        w = [g / ng if g else 0.0 for g in good]

        y = [0.0] * n
        for k in range(n_roi):
            if sigs[k] is None or w[k] == 0:
                continue
            for i in range(n):
                y[i] += w[k] * sigs[k][i]

        self.weights = w
        self.snr = snrs
        self.cache = {"y": y, "t0": t0, "dt": dt, "n": n}
        self.cache_t = t_new
        return self.cache

    def chrom_values(self, max_age_sec=0.1):
        S = self.samples
        if len(S) < 2:
            return None
        t_new = S[-1][0]
        if self.chrom_cache and t_new - self.chrom_cache_t < max_age_sec:
            return self.chrom_cache
        t0 = S[0][0]
        dt = 1 / self.fps
        n = max(2, math.floor((t_new - t0) / dt) + 1)
        n_roi = len(S[0][1])
        sigs = []
        for k in range(n_roi):
            pts = [(t, rgb[k]) for t, rgb in S if rgb[k] is not None]
            if len(pts) < 32 or len(pts) < 0.6 * len(S):
                sigs.append(None); continue
            ts = [p[0] for p in pts]
            ch = [resample(ts, [p[1][c] for p in pts], t0, dt, n) for c in range(3)]
            sigs.append(chrom_signal(ch))
        valid_sigs = [s for s in sigs if s is not None]
        y = [0.0] * n
        if valid_sigs:
            for sig in valid_sigs:
                for i in range(n):
                    y[i] += sig[i] / len(valid_sigs)
        self.chrom_cache = {"y": y, "t0": t0, "dt": dt, "n": n}
        self.chrom_cache_t = t_new
        return self.chrom_cache


# ── spectral.js ──────────────────────────────────────────────────────────────
_bpm_history = []
_reject_streak = 0
_last_hz = None
_dsp_reset_count = 0


def reset_dsp():
    global _bpm_history, _reject_streak, _last_hz, _dsp_reset_count
    _bpm_history = []
    _reject_streak = 0
    _last_hz = None
    _dsp_reset_count += 1


def _biquad(x, b0, b1, b2, a1, a2):
    y = [0.0] * len(x)
    x1 = x2 = y1 = y2 = 0.0
    for i, xi in enumerate(x):
        yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        y[i] = yi
        x2, x1 = x1, xi
        y2, y1 = y1, yi
    return y


def biquad_lowpass(x, fs, fc):
    w0 = 2 * math.pi * fc / fs
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / (2 * 0.7071)
    a0 = 1 + alpha
    return _biquad(x, (1 - c) / 2 / a0, (1 - c) / a0, (1 - c) / 2 / a0,
                   -2 * c / a0, (1 - alpha) / a0)


def biquad_highpass(x, fs, fc):
    w0 = 2 * math.pi * fc / fs
    c, s = math.cos(w0), math.sin(w0)
    alpha = s / (2 * 0.7071)
    a0 = 1 + alpha
    return _biquad(x, (1 + c) / 2 / a0, -(1 + c) / a0, (1 + c) / 2 / a0,
                   -2 * c / a0, (1 - alpha) / a0)


def _hann(N):
    return [1.0 if N <= 1 else 0.5 * (1 - math.cos(2 * math.pi * n / (N - 1)))
            for n in range(N)]


def _moving_median(arr, w):
    if not w or w < 3:
        return list(arr)
    h = w // 2
    out = list(arr)
    for i in range(h, len(arr) - h):
        out[i] = sorted(arr[i - h:i + h + 1])[h]
    return out


def _rfft_mag(x):
    x = np.asarray(x, float)
    return np.abs(np.fft.rfft(x))


def _subbin_freq(mag, best_k, N, fs):
    if 0 < best_k < len(mag) - 1:
        a, b, g = mag[best_k - 1], mag[best_k], mag[best_k + 1]
        denom = a - 2 * b + g
        delta = 0.5 * (a - g) / denom if denom != 0 else 0.0
        delta = max(-0.5, min(0.5, delta))
        return (best_k + delta) * fs / N
    return best_k * fs / N


def estimate_bpm_detailed(x, fs):
    global _bpm_history, _reject_streak, _last_hz
    if x is None or len(x) < 64 or not math.isfinite(fs) or fs <= 0:
        return {"bpm": None, "snr_ok": False}
    y = list(x)
    mean = sum(y) / len(y)
    y = [v - mean for v in y]
    y = biquad_highpass(y, fs, F_HP)
    y = biquad_lowpass(y, fs, F_LP)
    w = _hann(len(y))
    mag = _rfft_mag([v * w[i] for i, v in enumerate(y)])
    k_min = max(1, math.ceil(F_HP * len(y) / fs))
    k_max = min(len(mag) - 2, math.floor(F_LP * len(y) / fs))
    if k_max <= k_min:
        return {"bpm": None, "snr_ok": False, "filtered": y}
    band_mag = mag[k_min:k_max + 1]
    noise_floor = float(np.median(band_mag))
    peak_raw = float(np.max(band_mag))
    snr = peak_raw / noise_floor if noise_floor > 0 else 0.0
    if noise_floor <= 0 or snr < SNR_THRESHOLD:
        return {"bpm": None, "snr_ok": False, "filtered": y, "snr": snr}
    weights = [1.0] * (k_max - k_min + 1)
    if _last_hz is not None:
        k_prior = _last_hz * len(y) / fs
        for k in range(k_min, k_max + 1):
            diff_hz = (k - k_prior) * fs / len(y)
            gauss = math.exp(-(diff_hz * diff_hz) / (2 * PRIOR_SIGMA * PRIOR_SIGMA))
            weights[k - k_min] = 1.0 - PRIOR_WEIGHT + PRIOR_WEIGHT * gauss
    best_k, best_val = k_min, -math.inf
    for k in range(k_min, k_max + 1):
        v = mag[k] * weights[k - k_min]
        if v > best_val:
            best_val, best_k = v, k
    k_half = round(best_k / 2)
    if k_half >= k_min and mag[k_half] >= 0.6 * mag[best_k]:
        best_k = k_half
    freq_hz = _subbin_freq(mag, best_k, len(y), fs)
    raw_bpm = freq_hz * 60
    if raw_bpm < 52 or raw_bpm > 180:
        return {"bpm": None, "snr_ok": False, "filtered": y, "raw_bpm": raw_bpm, "snr": snr}
    if _last_hz is not None:
        prior_bpm = _last_hz * 60
        if abs(raw_bpm - prior_bpm) > OUTLIER_BPM:
            _reject_streak += 1
            if _reject_streak >= 3:
                reset_dsp()
            return {"bpm": None, "snr_ok": True, "filtered": y, "raw_bpm": raw_bpm, "snr": snr}
    _reject_streak = 0
    _last_hz = freq_hz
    _bpm_history.append(raw_bpm)
    if len(_bpm_history) > MAX_HISTORY:
        _bpm_history.pop(0)
    return {"bpm": _median(_bpm_history), "snr_ok": True, "filtered": y,
            "raw_bpm": raw_bpm, "snr": snr}


def chrom_peak(x, fs):
    if x is None or len(x) < 64 or not math.isfinite(fs) or fs <= 0:
        return {"bpm": None, "snr": 0.0}
    y = list(x)
    mean = sum(y) / len(y)
    y = [v - mean for v in y]
    y = biquad_highpass(y, fs, 0.87)
    y = biquad_lowpass(y, fs, 3.0)
    w = _hann(len(y))
    mag = _rfft_mag([v * w[i] for i, v in enumerate(y)])
    k_min = max(1, math.ceil(0.87 * len(y) / fs))
    k_max = min(len(mag) - 2, math.floor(3.0 * len(y) / fs))
    if k_max <= k_min:
        return {"bpm": None, "snr": 0.0}
    band_mag = mag[k_min:k_max + 1]
    noise_floor = float(np.median(band_mag))
    peak_raw = float(np.max(band_mag))
    snr = peak_raw / noise_floor if noise_floor > 0 else 0.0
    best_k = k_min
    for k in range(k_min, k_max + 1):
        if mag[k] > mag[best_k]:
            best_k = k
    freq_hz = _subbin_freq(mag, best_k, len(y), fs)
    return {"bpm": freq_hz * 60, "snr": snr}


# ── hrv/index.js ─────────────────────────────────────────────────────────────
def _sinc(d):
    return 1.0 if d == 0 else math.sin(math.pi * d) / (math.pi * d)


def _time_window(y, fs, t0, prev_tpl, hr_bpm):
    off_l = round(0.10 * fs)
    off_r = round(0.55 * fs)
    L = off_l + off_r + 1
    UP = 20
    X0 = 3
    SINC_HALF = 6

    def interp_sinc(arr, x):
        i0 = math.floor(x)
        s = 0.0
        for n in range(i0 - SINC_HALF + 1, i0 + SINC_HALF + 1):
            if n < 0 or n >= len(arr):
                continue
            v = arr[n]
            d = x - n
            if d == 0:
                s += v; continue
            s += v * _sinc(d) * (0.54 + 0.46 * math.cos(math.pi * d / SINC_HALF))
        return s

    def upsample_sinc(tpl):
        half = L / 2
        fine = [0.0] * ((L + 2 * X0) * UP)
        for i in range(len(fine)):
            x = i / UP - X0
            s = 0.0
            for n in range(L):
                d = x - n
                if abs(d) >= half:
                    continue
                s += tpl[n] * _sinc(d) * (0.54 + 0.46 * math.cos(math.pi * d / half))
            fine[i] = s
        return fine

    def build_coarse(centers):
        coarse = [0.0] * L
        n = 0
        for c in centers:
            start = c - off_l
            if start - SINC_HALF < 0 or start + L + SINC_HALF >= len(y):
                continue
            for k in range(L):
                coarse[k] += interp_sinc(y, start + k)
            n += 1
        if n < 2:
            return None
        for k in range(L):
            coarse[k] /= n
        m = sum(coarse) / L
        for k in range(L):
            coarse[k] -= m
        return coarse

    def fine_shift(center, fine_tpl):
        if center - off_l < 0 or center - off_l + L > len(y):
            return None
        best, best_c = 0.0, -math.inf
        for pi in range(-X0 * UP, X0 * UP + 1):
            c = 0.0
            for k in range(L):
                c += y[center - off_l + k] * fine_tpl[(k + X0) * UP - pi]
            if c > best_c:
                best_c, best = c, pi / UP
        return best

    sorted_y = sorted(y)
    lo = sorted_y[math.floor(0.1 * (len(sorted_y) - 1))]
    hi = sorted_y[math.floor(0.9 * (len(sorted_y) - 1))]
    thr = lo + PEAK_THRESH_FRAC * (hi - lo)

    maxima = []
    for i in range(1, len(y) - 1):
        if y[i] > y[i - 1] and y[i] >= y[i + 1] and y[i] >= thr:
            maxima.append((i, y[i]))
    if len(maxima) < 2:
        return [], prev_tpl

    refr = max(REFRACTORY_S, (REFRACTORY_FRAC * 60) / hr_bpm) if hr_bpm else REFRACTORY_S
    kept = []
    for m in maxima:
        if kept:
            last = kept[-1]
            dt = (m[0] - last[0]) / fs
            if dt < refr:
                if m[1] > last[1]:
                    kept[-1] = m
                continue
            valley = lo + VALLEY_FRAC * (last[1] - lo)
            dipped = any(y[i] < valley for i in range(last[0] + 1, m[0]))
            if not dipped:
                continue
        kept.append(m)

    edge = round(EDGE_MARGIN_S * fs)
    usable = [m for m in kept if m[0] - off_l >= 0 and m[0] + off_r + edge < len(y)]
    if len(usable) < 2:
        return [], prev_tpl

    def time_with(fine_tpl):
        times = []
        for m in usable:
            d = fine_shift(m[0], fine_tpl)
            if d is not None:
                times.append(t0 + (m[0] + d) / fs)
        return times

    if prev_tpl:
        times = time_with(prev_tpl["fine"])
        if not times:
            return times, prev_tpl
        centers = [(t - t0) * fs for t in times]
        win_coarse = build_coarse(centers)
        if win_coarse is None:
            return times, prev_tpl
        n = prev_tpl["n"] + 1
        a = 1 / min(n, 33)
        coarse = [(1 - a) * prev_tpl["coarse"][k] + a * win_coarse[k] for k in range(L)]
        return times, {"coarse": coarse, "fine": upsample_sinc(coarse), "n": n}

    centers = [m[0] for m in usable]
    coarse = None
    for _ in range(3):
        coarse = build_coarse(centers)
        if coarse is None:
            return [], None
        fine = upsample_sinc(coarse)
        centers = [m[0] + (fine_shift(round(centers[i]), fine) or 0.0)
                   for i, m in enumerate(usable)]
    coarse = build_coarse(centers)
    if coarse is None:
        return [], None
    fine = upsample_sinc(coarse)
    times = time_with(fine)
    return times, {"coarse": coarse, "fine": fine, "n": 1}


class HrvTracker:
    def __init__(self, window_secs=WINDOW_SECS, min_beats=MIN_BEATS,
                 min_span_secs=MIN_SPAN_SECS, max_artifact_pct=MAX_ARTIFACT_PCT):
        self.window_secs = window_secs
        self.min_beats = min_beats
        self.min_span_secs = min_span_secs
        self.max_artifact_pct = max_artifact_pct
        self.beats = []
        self.tpl = None
        self.last_hr = None
        self.last_beat_t = None
        self.pending_break = False
        self.invalid_until = -math.inf

    def update(self, y, fs, t0=0.0, quality_ok=True, hr_bpm=None):
        have_window = y is not None and len(y) >= 16 and math.isfinite(fs) and fs > 0
        now = t0 + len(y) / fs if have_window else None
        if not quality_ok:
            self.pending_break = True
            if now is not None:
                self.invalid_until = max(self.invalid_until, now)
        if not have_window:
            return {"valid": False, "reason": "no-signal"}
        if hr_bpm is not None and math.isfinite(hr_bpm) and 30 < hr_bpm < 220:
            self.last_hr = hr_bpm
        if quality_ok:
            times, self.tpl = _time_window(y, fs, t0, self.tpl, self.last_hr)
            for t in times:
                if t <= self.invalid_until:
                    continue
                if self.last_beat_t is None or t > self.last_beat_t + DEDUPE_S:
                    ibi = None if (self.last_beat_t is None or self.pending_break) \
                        else (t - self.last_beat_t) * 1000
                    self.beats.append({"t": t, "ibi": ibi})
                    self.last_beat_t = t
                    self.pending_break = False
        while self.beats and self.beats[0]["t"] < now - self.window_secs - 2:
            self.beats.pop(0)

        runs, cur = [], []
        for b in self.beats:
            if b["ibi"] is None:
                if cur:
                    runs.append(cur)
                cur = []
            else:
                cur.append(b)
        if cur:
            runs.append(cur)
        usable = [r for r in runs if len(r) >= MIN_RUN]
        n_used = sum(len(r) for r in usable)
        measured_secs = sum(sum(b["ibi"] for b in r) for r in usable) / 1000
        if n_used < 2:
            return {"valid": False, "reason": "collecting", "n_beats": n_used, "span_secs": 0}
        if n_used < self.min_beats or measured_secs < self.min_span_secs:
            return {"valid": False, "reason": "collecting", "n_beats": n_used,
                    "span_secs": measured_secs}

        n_artifacts = 0
        cleaned_runs = []
        for run in usable:
            raw = [b["ibi"] for b in run]
            cleaned = raw[:]
            for i in range(len(raw)):
                neighbors = [raw[j] for j in range(max(0, i - 2),
                                                   min(len(raw) - 1, i + 2) + 1) if j != i]
                med = _median(neighbors)
                if med and med > 0 and abs(raw[i] - med) / med > ARTIFACT_DEV:
                    cleaned[i] = med
                    n_artifacts += 1
            cleaned_runs.append((raw, cleaned))
        artifact_pct = 100 * n_artifacts / n_used
        if artifact_pct > MARGINAL_ARTIFACT_PCT:
            return {"valid": False, "reason": "noisy", "n_beats": n_used,
                    "artifact_pct": artifact_pct, "span_secs": measured_secs}
        diffs = []
        for _, cleaned in cleaned_runs:
            s = _moving_median(cleaned, RMSSD_SMOOTH_BEATS)
            for i in range(1, len(s)):
                diffs.append(s[i] - s[i - 1])
        rmssd = math.sqrt(sum(d * d for d in diffs) / len(diffs))
        all_cleaned = [v for _, c in cleaned_runs for v in c]
        mean = sum(all_cleaned) / len(all_cleaned)
        sdnn = math.sqrt(sum((v - mean) ** 2 for v in all_cleaned) / len(all_cleaned))
        all_raw = [v for raw, _ in cleaned_runs for v in raw]
        mean_hr = 60000 / _median(all_raw)
        return {"valid": True, "marginal": artifact_pct > self.max_artifact_pct,
                "rmssd": rmssd, "sdnn": sdnn, "mean_hr": mean_hr,
                "n_beats": n_used, "artifact_pct": artifact_pct,
                "span_secs": measured_secs, "n_segments": len(usable)}
