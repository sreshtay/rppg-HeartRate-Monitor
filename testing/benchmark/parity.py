"""compare Python port vs JS session outputs on every subject.
"""
import json, glob, os, sys
import pandas as pd

js_dir = sys.argv[1] if len(sys.argv) > 1 else "."
rows = []
for jsf in sorted(glob.glob(os.path.join(js_dir, "*_session.json"))):
    if jsf.endswith("_session_py.json"):
        continue
    S = os.path.basename(jsf)[:-len("_session.json")]
    pyf = os.path.join(js_dir, f"{S}_session_py.json")
    if not os.path.exists(pyf):
        continue
    js = json.load(open(jsf)); py = json.load(open(pyf))
    for a, b in zip(js["rows"], py["rows"]):
        rows.append(dict(
            subject=S, snr_ok_js=a["snrOk"], snr_ok_py=b["snrOk"],
            bpm_js=a["bpm"], bpm_py=b["bpm"],
            rmssd_js=a["rmssd"], rmssd_py=b["rmssd"]))

d = pd.DataFrame(rows)
same_acc = (d.snr_ok_js == d.snr_ok_py).mean() * 100
bpm_diff = (d.bpm_js - d.bpm_py).abs().dropna()
print(f"windows compared: {len(d)} | snrOk agreement: {same_acc:.1f}%")
print(f"median |bpm diff| {bpm_diff.median():.3f} | max {bpm_diff.max():.3f}")
r = d.dropna(subset=["rmssd_js", "rmssd_py"])
print(f"RMSSD rows: {len(r)} | median |rmssd diff| {(r.rmssd_js - r.rmssd_py).abs().median():.2f} ms | "
      f"corr {r[['rmssd_js', 'rmssd_py']].corr().iloc[0, 1]:.4f}")
