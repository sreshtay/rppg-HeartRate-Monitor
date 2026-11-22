"""Benchmark figures: app pipeline vs published baselines on UBFC-rPPG."""
import os, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

APP = "#0279EE"       
BASE = "#9aa0a6"     
GT = "#75A025"      
WARN = "#FF9400"

APP_HR = "POS + quality gates"
APP_CHROM = "CHROM cross-check"
PUB_POS = "POS, published\n(rPPG-Toolbox)"
PUB_CHROM = "CHROM, published\n(rPPG-Toolbox)"

def save(fig, out, name):
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=150)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    hr = pd.read_csv(os.path.join(args.results, "hr_windows.csv"))
    hrv = pd.read_csv(os.path.join(args.results, "hrv_subjects.csv"))

    # HR accuracy
    pos = hr.dropna(subset=["pos_err"])
    chrom = hr.dropna(subset=["chrom_err"])
    pub = {PUB_POS: (4.08, 7.72), PUB_CHROM: (4.06, 8.83)}
    labels = [APP_HR, APP_CHROM] + list(pub)
    maes = [pos.pos_err.abs().mean(), chrom.chrom_err.abs().mean()] + [v[0] for v in pub.values()]
    rmses = [np.sqrt((pos.pos_err ** 2).mean()), np.sqrt((chrom.chrom_err ** 2).mean())] + [v[1] for v in pub.values()]
    colors = [APP, APP, BASE, BASE]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4.4))
    b1 = ax.bar(x - 0.2, maes, 0.4, color=colors, label="MAE (BPM)")
    b2 = ax.bar(x + 0.2, rmses, 0.4, color=colors, alpha=0.45, label="RMSE (BPM)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12,
                f"{b.get_height():.1f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    for xi, c in zip(x, colors):
        ax.axvspan(xi - 0.45, xi + 0.45, color=c, alpha=0.06)
    ax.set_ylabel("Error vs pulse oximeter (BPM)")
    ax.set_title("Heart-rate accuracy on UBFC-rPPG (42 subjects)\napp (blue) vs published baselines (grey)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, args.out, "hr_comparison")

    # Bland-Altman
    d = hr.dropna(subset=["pos_err"])
    m = (d.pos_bpm + d.gt_hr) / 2
    e = d.pos_err
    bias, loa = e.mean(), 1.96 * e.std()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter(m, e, s=8, alpha=0.35, color=APP, edgecolors="none",
               label="%s, 10 s windows (n=%d)" % (APP_HR, len(d)))
    ax.axhline(bias, color="#000000", lw=1)
    ax.axhline(bias + loa, color=WARN, ls="--", lw=1)
    ax.axhline(bias - loa, color=WARN, ls="--", lw=1)
    ax.text(ax.get_xlim()[1], bias, f"  bias {bias:+.1f}", va="center", fontsize=9)
    ax.text(ax.get_xlim()[1], bias + loa, f"  +1.96 SD {bias+loa:+.1f}", va="center", fontsize=9)
    ax.text(ax.get_xlim()[1], bias - loa, f"  -1.96 SD {bias-loa:+.1f}", va="center", fontsize=9)
    ax.set_xlabel("Mean of app HR and oximeter HR (BPM)")
    ax.set_ylabel("App HR − oximeter HR (BPM)")
    ax.set_title("App vs pulse oximeter (ground truth)")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, args.out, "bland_altman_hr")

    # RMSSD
    sm = pd.DataFrame()
    f = os.path.join(args.results, "rmssd_experiments.csv")
    if os.path.exists(f):
        sm = pd.read_csv(f).set_index("subject")
    d = hrv.dropna(subset=["rmssd_ours", "rmssd_gt"])
    lim = max(d.rmssd_ours.max(), d.rmssd_gt.max()) * 1.08
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    ax.plot([0, lim], [0, lim], color="#000000", lw=1, label="perfect agreement")
    ax.plot([0, lim], [0, 2 * lim], color=WARN, ls=":", lw=1, label="2× lines")
    ax.plot([0, lim], [0, lim / 2], color=WARN, ls=":", lw=1)
    ax.scatter(d.rmssd_gt, d.rmssd_ours, s=30, color=APP, zorder=3,
               label="as shipped")
    if "rmssd_sm3" in sm.columns:
        dd = sm.dropna(subset=["rmssd_sm3", "rmssd_gt"])
        ax.scatter(dd.rmssd_gt, dd.rmssd_sm3, s=30, color=GT, marker="D", zorder=3,
                   label="+ 3-beat IBI smoothing (shipped fix)")
    ax.set_xlabel("Ground-truth RMSSD from pulse oximeter (ms)")
    ax.set_ylabel("App RMSSD (ms)")
    ax.set_title("RMSSD: app vs pulse oximeter\n(every point = 1 subject, ~60 s)")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, args.out, "rmssd_scatter")

    # Error vs window SNR
    d = hr.dropna(subset=["pos_err"]).copy()
    d["abs_err"] = d.pos_err.abs()
    bins = np.arange(2, 12, 1.0)
    d["snr_bin"] = pd.cut(d.snr, bins)
    g = d.groupby("snr_bin", observed=True).agg(mae=("abs_err", "mean"), n=("abs_err", "size"))
    g = g[g.n >= 10]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.bar([f"{i.left:.0f}–{i.right:.0f}" for i in g.index], g.mae,
           color=[GT if v < 5 else WARN if v < 12 else "#e5484d" for v in g.mae])
    ax.set_xlabel("Composite window SNR (app quality metric)")
    ax.set_ylabel("App HR mean absolute error (BPM)")
    ax.set_title("App HR error vs window signal quality")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    save(fig, args.out, "error_vs_snr")

    print("figures written to", args.out)

if __name__ == "__main__":
    main()
