"""Synthetic dim-room degradation of UBFC clips (gain x gamma + noise), ROI
re-extracted with the saved boxes: out = clip_8bit(255*gain*(in/255)^gamma + N(0,sigma)).
"""
import os, sys, glob, argparse
import numpy as np
import pandas as pd
import cv2

LEVELS = {
    "mild": dict(gain=0.55, gamma=1.1, sigma=2.5),
    "dim":  dict(gain=0.30, gamma=1.2, sigma=4.0),
}

def degrade_frame(frame, gain, gamma, sigma, rng):
    x = frame.astype(np.float32) / 255.0
    x = 255.0 * gain * np.power(x, gamma)
    x += rng.normal(0, sigma, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--boxes", required=True, help="dir with *_boxes.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", required=True, choices=list(LEVELS))
    ap.add_argument("--subjects", nargs="*", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lv = LEVELS[args.level]
    rng = np.random.default_rng(42)
    meta = pd.read_csv(os.path.join(args.clips, "metadata.csv"))

    subjects = args.subjects or sorted(set(
        f.split("_")[1] for f in meta.subject_id.astype(str)))
    for subject in subjects:
        box_path = os.path.join(args.boxes, f"{subject}_boxes.npy")
        if not os.path.exists(box_path):
            print(f"{subject}: no boxes, skip"); continue
        boxes = np.load(box_path)
        clips = sorted(glob.glob(os.path.join(args.clips, f"clip_{subject}_*.avi")))
        n = min(len(clips), len(boxes))
        rows = []
        for k in range(n):
            if np.isnan(boxes[k][0, 0]):
                continue
            cap = cv2.VideoCapture(clips[k])
            cap.set(cv2.CAP_PROP_POS_FRAMES, 2)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                continue
            t = (k + 2) / 29.264
            frame = degrade_frame(frame, lv["gain"], lv["gamma"], lv["sigma"], rng)
            for ridx in range(3):
                x, y, w, h = [int(v) for v in boxes[k][ridx]]
                if w < 4 or h < 4:
                    continue
                patch = frame[y:y+h, x:x+w].astype(np.float64)
                rows.append((t, ridx, patch[:, :, 2].mean(), patch[:, :, 1].mean(),
                             patch[:, :, 0].mean()))
        out = pd.DataFrame(rows, columns=["t_s", "roi", "r_mean", "g_mean", "b_mean"])
        out.to_csv(os.path.join(args.out, f"{subject}_rgb.csv"), index=False)
        print(f"{subject}[{args.level}]: {len(out)//3} frames degraded")

if __name__ == "__main__":
    main()
