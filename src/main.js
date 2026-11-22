// rPPG demo entry point: camera + face landmarks, POS signal
// extraction, BPM estimation, BLE heart-rate comparison, HRV readout.
import {
  FaceLandmarker, FilesetResolver, DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.12";
import { getRois } from "./face/roi.js";
import { PosExtractor } from "./signal/pos.js";
import { estimateBpmDetailed, chromPeak, resetDsp } from "./hr/spectral.js";
import { drawOverlay, drawPlot } from "./ui/draw.js";
import { drawBeatPlot } from "./ui/beats.js";
import { BleHeartRate } from "./sources/ble.js";
import { HrvTracker } from "./hrv/index.js";

// ── DOM ───────────────────────────────────────────────────────────────────────
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const octx = overlay.getContext("2d");
const plot = document.getElementById("plot");
const pctx = plot.getContext("2d");
const beatPlot = document.getElementById("beats");
const bctx = beatPlot.getContext("2d");
const chart = document.getElementById("chart");
const cctx = chart.getContext("2d");
const statusEl = document.getElementById("status");
const rppgValueEl = document.getElementById("rppg-value");
const hrvValueEl = document.getElementById("hrv-value");
const bleValueEl = document.getElementById("ble-value");
const bleCard = document.getElementById("ble-card");
const btnBt = document.getElementById("btn-bt");
const btStatusEl = document.getElementById("bt-status");
const historyBody = document.getElementById("history-body");
const emptyRow = document.getElementById("empty-row");
const btnCopy = document.getElementById("btn-copy");
const btnClear = document.getElementById("btn-clear");
const btnSavePng = document.getElementById("btn-save-png");
const btnCsv = document.getElementById("btn-csv");

const frameCanvas = document.createElement("canvas");
const fctx = frameCanvas.getContext("2d", { willReadFrequently: true });

// ── State ─────────────────────────────────────────────────────────────────────
let landmarker, drawer;
const sigMethod = new URLSearchParams(location.search).get("method") === "ratio" ? "ratio" : "pos";
const pos = new PosExtractor({ seconds: 10, fps: 30, method: sigMethod });
const sigInfo = () =>
  ` · signal: ${sigMethod}` + (pos.snr.length ? ` · ROI SNR ${pos.snr.map(v => v.toFixed(1)).join("/")}` : "");

let lastBpmUpdateTs = 0;
let lastRppgBpm = null;
let lastBleBpm = null;
let readingIndex = 0;
const hrv = new HrvTracker();

// CHROM: an independent stateless spectral peak on the same RGB
// means. Agreement within CHROM_TOL_BPM colours the reading normal, disagreement red.
const CHROM_TOL_BPM = 5;
const CHROM_SNR_MIN = 1.5;
function chromCheck(win, posBpm) {
  if (typeof pos.chromValues !== "function") return null;
  const winC = pos.chromValues(0);
  const c = chromPeak(winC.y, 1 / winC.dt);
  if (c.bpm == null || c.snr < CHROM_SNR_MIN) return null;
  if (posBpm == null) return null;
  return Math.abs(c.bpm - posBpm) <= CHROM_TOL_BPM;
}

// Held values are display-only; never added to the history table or the chart.
const HOLD_KEEP = 10;
const HOLD_MAX_S = 60;       // stop holding a BPM after this long with no valid reading
const HOLD_HRV_MAX_S = 120;  // same for the HRV (RMSSD) readout
const recentBpm = []; 
let lastGoodHrv = null; 

const MIN_BUF_SECS = 9;
let hasWarmedUp = false;
let firstSampleTs = null;

// ── BLE ───────────────────────────────────────────────────────────────────────
const ble = new BleHeartRate(
  (bpm) => {
    lastBleBpm = bpm;
    bleValueEl.textContent = bpm;
  },
  (msg) => {
    btStatusEl.textContent = msg;
    bleCard.style.opacity = ble.connected ? "1" : "0.35";
    btnBt.innerHTML = ble.connected
      ? `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="6.5 6.5 17.5 17.5 12 23 12 1 17.5 6.5 6.5 17.5"/></svg> Disconnect`
      : `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="6.5 6.5 17.5 17.5 12 23 12 1 17.5 6.5 6.5 17.5"/></svg> Connect HR Monitor`;
    btnBt.classList.toggle("connected", ble.connected);
  }
);

btnBt.addEventListener("click", async () => {
  if (ble.connected) {
    await ble.disconnect();
    bleCard.style.opacity = "0.35";
    bleValueEl.textContent = "—";
    lastBleBpm = null;
  } else {
    try { await ble.connect(); }
    catch (e) { btStatusEl.textContent = "Error: " + e.message; }
  }
});

// ── Chart ─────────────────────────────────────────────────────────────────────
// Holds all session data; the visible window scrolls over the last 120 seconds.
const CHART_VIEW_S = 120;
const allChartData = []; // { t, rppg, ble }

function pushChartPoint(rppg, bleBpm) {
  allChartData.push({ t: performance.now() / 1000, rppg, ble: bleBpm ?? null });
}

function drawChart() {
  const W = chart.width, H = chart.height;
  cctx.clearRect(0, 0, W, H);

  if (allChartData.length < 2) {
    cctx.fillStyle = "rgba(255,255,255,0.15)";
    cctx.font = "13px system-ui";
    cctx.textAlign = "center";
    cctx.fillText("Waiting for data…", W / 2, H / 2);
    return;
  }

  const tNow = allChartData[allChartData.length - 1].t;
  const tMin = tNow - CHART_VIEW_S;

  const visible = allChartData.filter(d => d.t >= tMin);
  const vals = visible.flatMap(d => [d.rppg, d.ble]).filter(v => v != null);
  if (!vals.length) return;

  const yLo = Math.max(30, Math.min(...vals) - 10);
  const yHi = Math.min(200, Math.max(...vals) + 10);
  const ySpan = yHi - yLo || 1;

  const toX = t => ((t - tMin) / CHART_VIEW_S) * (W - 40) + 36;
  const toY = bpm => H - 20 - ((bpm - yLo) / ySpan) * (H - 30);

  const step = ySpan > 60 ? 20 : 10;
  cctx.font = "10px system-ui";
  for (let bpm = Math.ceil(yLo / step) * step; bpm <= yHi; bpm += step) {
    const y = toY(bpm);
    cctx.strokeStyle = "rgba(255,255,255,0.07)";
    cctx.lineWidth = 1;
    cctx.beginPath(); cctx.moveTo(36, y); cctx.lineTo(W, y); cctx.stroke();
    cctx.fillStyle = "rgba(255,255,255,0.3)";
    cctx.textAlign = "right";
    cctx.fillText(bpm, 32, y + 4);
  }

  // X axis time labels
  cctx.fillStyle = "rgba(255,255,255,0.25)";
  cctx.textAlign = "center";
  cctx.font = "9px system-ui";
  for (let s = 0; s <= CHART_VIEW_S; s += 30) {
    const x = toX(tMin + s);
    cctx.fillText(`${s}s`, x, H - 4);
  }

  // Draw a series using only points within the visible window
  function series(key, color) {
    cctx.strokeStyle = color;
    cctx.lineWidth = 2;
    cctx.lineJoin = "round";
    cctx.beginPath();
    let pen = false;
    for (const d of allChartData) {
      if (d.t < tMin - 1) continue; // 1s buffer for smooth entry
      if (d[key] == null) { pen = false; continue; }
      const x = toX(d.t), y = toY(d[key]);
      if (!pen) { cctx.moveTo(x, y); pen = true; } else cctx.lineTo(x, y);
    }
    cctx.stroke();

    // Dot + value label at the latest point
    const last = [...allChartData].reverse().find(d => d[key] != null);
    if (last && last.t >= tMin) {
      cctx.beginPath();
      cctx.arc(toX(last.t), toY(last[key]), 4, 0, Math.PI * 2);
      cctx.fillStyle = color;
      cctx.fill();
      cctx.fillStyle = color;
      cctx.font = "bold 11px system-ui";
      cctx.textAlign = "left";
      cctx.fillText(last[key].toFixed(0), toX(last.t) + 7, toY(last[key]) + 4);
    }
  }

  series("rppg", "#7aa2ff");
  if (allChartData.some(d => d.ble != null)) series("ble", "#4cda7e");
}

// Save chart as PNG
btnSavePng.addEventListener("click", () => {
  const offscreen = document.createElement("canvas");
  offscreen.width = chart.width;
  offscreen.height = chart.height;
  const octx2 = offscreen.getContext("2d");
  octx2.fillStyle = "#111";
  octx2.fillRect(0, 0, offscreen.width, offscreen.height);
  octx2.drawImage(chart, 0, 0);

  const a = document.createElement("a");
  a.download = `rppg-chart-${new Date().toISOString().slice(0, 19).replace(/:/g, "-")}.png`;
  a.href = offscreen.toDataURL("image/png");
  a.click();
});

// ── History table ─────────────────────────────────────────────────────────────
function addHistoryRow(rppg, bleBpm) {
  readingIndex++;
  if (emptyRow?.parentNode) emptyRow.parentNode.removeChild(emptyRow);
  const time = new Date().toLocaleTimeString([], {
    hour: "2-digit", minute: "2-digit", second: "2-digit"
  });
  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td>${readingIndex}</td>
    <td>${time}</td>
    <td>${rppg.toFixed(0)}</td>
    <td>${bleBpm != null ? bleBpm.toFixed(0) : "—"}</td>
  `;
  historyBody.insertBefore(tr, historyBody.firstChild);
  while (historyBody.rows.length > 500) historyBody.removeChild(historyBody.lastChild);
}

btnCopy.addEventListener("click", () => {
  const rows = Array.from(historyBody.rows);
  if (!rows.length || (rows.length === 1 && rows[0].id === "empty-row")) {
    alert("No data yet."); return;
  }
  const lines = ["#\tTime\trPPG\tBLE"];
  for (const r of [...rows].reverse()) {
    if (r.id === "empty-row") continue;
    lines.push(Array.from(r.cells).map(c => c.textContent.trim()).join("\t"));
  }
  navigator.clipboard.writeText(lines.join("\n"))
    .then(() => { btnCopy.textContent = "Copied!"; setTimeout(() => (btnCopy.textContent = "Copy as text"), 1800); })
    .catch(() => prompt("Copy:", lines.join("\n")));
});

btnClear.addEventListener("click", () => {
  historyBody.innerHTML =
    `<tr id="empty-row"><td colspan="4">No readings yet — stay still and wait ~9s</td></tr>`;
  readingIndex = 0;
  lastRppgBpm = null;
  hasWarmedUp = false;
  firstSampleTs = null;
  allChartData.length = 0;
  rppgValueEl.textContent = "—";
  hrvValueEl.textContent = "—";
  rppgValueEl.style.opacity = "1";
  hrvValueEl.style.opacity = "1";
  recentBpm.length = 0;
  lastGoodHrv = null;
  hrv.reset();
  drawBeatPlot(bctx, beatPlot.width, beatPlot.height, null, null);
  drawChart();
  resetDsp();
});

// ── Record RGB CSV ────────────────────────────────────────────────────────────
// Raw per-ROI RGB means (last ~10 s buffer), then the accepted beats (beat_t_s, ibi_ms).
btnCsv?.addEventListener("click", () => {
  const stamp = new Date().toISOString().slice(0, 19).replace(/:/g, "-");
  const beatRows = hrv.beats.map(b => `${b.t.toFixed(3)},${b.ibi == null ? "" : b.ibi.toFixed(1)}`);
  const text = pos.dumpCsv() + "\n\nbeat_t_s,ibi_ms\n" + beatRows.join("\n");
  const a = document.createElement("a");
  a.download = `rppg-rgb-${stamp}.csv`;
  a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

function heldBpm(nowS) {
  const v = recentBpm.filter(r => nowS - r.ts <= HOLD_MAX_S).map(r => r.bpm).sort((a, b) => a - b);
  if (!v.length) return null;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

function updateHrvDisplay(res, nowS) {
  if (res.valid) {
    lastGoodHrv = { res, ts: nowS };
    hrvValueEl.textContent = res.rmssd.toFixed(0) + " ms" +
      (res.marginal ? ` · low quality (${res.artifactPct.toFixed(0)}% bad)` : "");
    hrvValueEl.style.opacity = res.marginal ? "0.75" : "1";
    return;
  }
  const rem = Math.max(0, Math.ceil(hrv.minSpanSecs - (res.spanSecs ?? 0)));
  const n = res.nBeats ?? 0;
  const why = res.reason === "collecting" ? `collecting ${rem}s · ${n}/${hrv.minBeats} beats`
    : res.reason === "noisy" ? `noisy · ${res.artifactPct.toFixed(0)}% bad beats`
    : "no signal";
  if (lastGoodHrv && nowS - lastGoodHrv.ts <= HOLD_HRV_MAX_S) {
    hrvValueEl.textContent = `${lastGoodHrv.res.rmssd.toFixed(0)} ms · held (${why})`;
    hrvValueEl.style.opacity = "0.5";
  } else if (res.reason === "collecting") {
    hrvValueEl.textContent = `collecting… (${rem}s · ${n}/${hrv.minBeats} beats)`;
    hrvValueEl.style.opacity = "0.6";
  } else if (res.reason === "noisy") {
    hrvValueEl.textContent = `noisy (${res.artifactPct.toFixed(0)}% bad beats)`;
    hrvValueEl.style.opacity = "0.6";
  }
}

async function init() {
  try {
    drawChart();
    drawBeatPlot(bctx, beatPlot.width, beatPlot.height, null, null);

    statusEl.textContent = "status: requesting camera…";
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user" }, audio: false,
    });
    video.srcObject = stream;
    await new Promise(r => (video.onloadedmetadata = r));
    await video.play();

    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    frameCanvas.width = video.videoWidth;
    frameCanvas.height = video.videoHeight;

    statusEl.textContent = "status: loading model…";
    const files = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.12/wasm"
    );
    landmarker = await FaceLandmarker.createFromOptions(files, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
      },
      numFaces: 1, runningMode: "VIDEO",
    });
    drawer = new DrawingUtils(octx);
    statusEl.textContent = "status: running";
    requestAnimationFrame(loop);
  } catch (e) {
    console.error(e);
    statusEl.textContent = "error: " + e.message;
  }
}

// ── Main loop ─────────────────────────────────────────────────────────────────
function loop(ts) {
  try {
    loopBody(ts);
  } catch (e) {
    // Keep looping and show the error
    console.error(e);
    statusEl.textContent = "error: " + e.message + " (recovered, still recording)";
  }
  requestAnimationFrame(loop);
}

function loopBody(ts) {
  const res = landmarker?.detectForVideo(video, ts);
  octx.clearRect(0, 0, overlay.width, overlay.height);

  if (res?.faceLandmarks?.length) {
    const lms = res.faceLandmarks[0];
    const rois = getRois(lms, overlay.width, overlay.height);

    fctx.drawImage(video, 0, 0, frameCanvas.width, frameCanvas.height);
    pos.push(fctx, rois, ts);   // stores each ROI's mean R,G,B
    if (firstSampleTs === null) firstSampleTs = ts;

    drawOverlay(octx, drawer, lms, rois);
    drawPlot(pctx, plot.width, plot.height, pos.values().y);

    // BPM update every second
    if ((ts - lastBpmUpdateTs) > 1000) {
      lastBpmUpdateTs = ts;

      const win = pos.values(0);   // 0 = force a fresh computation
      const { bpm, snrOk, filtered, rawBpm } = estimateBpmDetailed(win.y, 1 / win.dt);
      const elapsed = firstSampleTs !== null ? (ts - firstSampleTs) / 1000 : 0;
      if (elapsed >= MIN_BUF_SECS) hasWarmedUp = true;

      if (!hasWarmedUp) {
        const rem = Math.ceil(MIN_BUF_SECS - elapsed);
        rppgValueEl.textContent = `calibrating… (${rem}s)`;
        statusEl.textContent = `status: calibrating… (${rem}s)`;
      } else {
        const nowS = ts / 1000;
        const cross = chromCheck(win, bpm);
        if (bpm != null && Number.isFinite(bpm)) {
          lastRppgBpm = bpm;
          recentBpm.push({ ts: nowS, bpm });
          if (recentBpm.length > HOLD_KEEP) recentBpm.shift();
          rppgValueEl.textContent = bpm.toFixed(0);
          rppgValueEl.style.opacity = "1";
          rppgValueEl.style.color = cross === false ? "#e5484d" : "";
          statusEl.textContent = "status: running" + sigInfo();
          addHistoryRow(bpm, lastBleBpm);
          pushChartPoint(bpm, lastBleBpm);
        } else {
          // No good signal: show the median of recent valid readings
          const held = heldBpm(nowS);
          rppgValueEl.textContent = held != null ? held.toFixed(0) : "—";
          rppgValueEl.style.color = held != null ? "#8a8a8a" : "";
          rppgValueEl.style.opacity = held != null ? "0.5" : "1";
          statusEl.textContent = (held != null
            ? "status: no good signal — showing median of recent readings"
            : "status: searching for pulse…") + sigInfo();
          if (lastBleBpm != null) pushChartPoint(null, lastBleBpm);
        }
        const hrvResult = hrv.update(filtered ?? win.y, 1 / win.dt, win.t0, snrOk, lastRppgBpm);
        updateHrvDisplay(hrvResult, nowS);
        drawChart();
      }

      drawBeatPlot(
        bctx, beatPlot.width, beatPlot.height,
        filtered ? { y: filtered, t0: win.t0, fs: 1 / win.dt, beats: hrv.beats.map(b => b.t) } : null,
        rawBpm ?? null
      );
    }
  }

}

init();
