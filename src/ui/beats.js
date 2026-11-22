// beat-detection debug view: filtered signal with detected beats,
// IBI labels in ms, and the raw FFT BPM.
//
// drawBeatPlot(ctx, W, H, trace, rawBpm)
//   trace  = null | { y, t0, fs, beats }  (filtered window, t0 of y[0] in s, sampling rate, absolute beat times from HrvTracker)
//   rawBpm = number | null

export function drawBeatPlot(ctx, W, H, trace, rawBpm) {
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "rgba(255,255,255,0.03)";
  ctx.fillRect(0, 0, W, H);

  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "left";

  if (!trace || !trace.y || trace.y.length < 4) {
    ctx.fillStyle = "rgba(255,255,255,0.25)";
    ctx.fillText("beat view: waiting for signal…", 10, H / 2);
    return;
  }

  const { y, t0, fs, beats } = trace;
  const padL = 8, padR = 90, padY = 10;

  // 5th-95th percentile
  const sorted = y.slice().sort((a, b) => a - b);
  const lo = sorted[Math.floor(0.05 * (sorted.length - 1))];
  const hi = sorted[Math.floor(0.95 * (sorted.length - 1))];
  const span = (hi - lo) || 1;
  const toX = i => padL + (i / (y.length - 1)) * (W - padL - padR);
  const toY = v => H - padY - ((v - lo) / span) * (H - 2 * padY);

  // Signal trace
  ctx.strokeStyle = "#7aa2ff";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i < y.length; i++) {
    const px = toX(i), py = toY(y[i]);
    i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
  }
  ctx.stroke();

  // Beat markers & IBI labels between consecutive beats
  ctx.strokeStyle = "#4cda7e";
  ctx.fillStyle = "#4cda7e";
  ctx.lineWidth = 1;
  const px = t => padL + ((t - t0) * fs / (y.length - 1)) * (W - padL - padR);
  let lastPx = null, lastT = null;
  for (const tb of beats) {
    if (tb < t0 || tb >= t0 + y.length / fs) continue;
    const bx = px(tb);
    ctx.beginPath();
    ctx.moveTo(bx, padY);
    ctx.lineTo(bx, H - padY);
    ctx.stroke();
    if (lastPx !== null && bx - lastPx > 34) {
      const ibi = Math.round((tb - lastT) * 1000);
      ctx.fillText(`${ibi}`, (bx + lastPx) / 2 - 10, padY + 9);
    }
    lastPx = bx; lastT = tb;
  }

  // Raw FFT BPM
  ctx.fillStyle = rawBpm != null ? "#e9ed4c" : "rgba(255,255,255,0.25)";
  ctx.fillText(rawBpm != null ? `FFT peak: ${rawBpm.toFixed(1)} BPM` : "FFT peak: —", W - padR + 6, padY + 9);
  ctx.fillStyle = "rgba(255,255,255,0.35)";
  ctx.fillText(`beats: ${beats.length}`, W - padR + 6, padY + 24);
}
