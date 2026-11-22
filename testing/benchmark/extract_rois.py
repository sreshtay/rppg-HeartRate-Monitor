"""Extract the app's three skin ROIs from UBFC-rPPG-Faces clips.

Writes per subject: <out>/<S>_rgb.csv (t_s, roi, r_mean, g_mean, b_mean),
<S>_gt.csv (t_s, ppg), <S>_boxes.npy
"""
import os, sys, glob, argparse
import numpy as np
import pandas as pd
import cv2
import mediapipe as mp

BROW_TOP = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
MID_FOREHEAD = [54, 68, 104, 69, 108, 151, 337, 299, 333, 298]
FOREHEAD = BROW_TOP + MID_FOREHEAD
LEFT_CHEEK = [117, 118, 101, 36, 205, 187, 123]
RIGHT_CHEEK = [346, 347, 330, 266, 425, 411, 352]
PAD = 0.08

def roi_from_landmarks(lm, W, H, idx):
    pts = np.array([[lm[i].x, lm[i].y] for i in idx])
    mn, mx = pts.min(0), pts.max(0)
    x, y = mn[0] * W, mn[1] * H
    w, h = (mx[0] - mn[0]) * W, (mx[1] - mn[1]) * H
    px, py = w * PAD, h * PAD
    x, y, w, h = x - px, y - py, w + 2 * px, h + 2 * py
    x = max(0, x); y = max(0, y)
    w = min(w, W - x); h = min(h, H - y)
    w = max(w, 8); h = max(h, 8)
    return np.array([round(x), round(y), round(w), round(h)], dtype=float)

def get_rois(lm, W, H):
    boxes = [roi_from_landmarks(lm, W, H, FOREHEAD),
             roi_from_landmarks(lm, W, H, LEFT_CHEEK),
             roi_from_landmarks(lm, W, H, RIGHT_CHEEK)]
    max_brow_y = max(lm[i].y for i in BROW_TOP) * H
    b = boxes[0]
    if b[1] + b[3] > max_brow_y:
        b[3] = max(8, round(max_brow_y - b[1]))
    return boxes

def roi_mean(frame, box):
    x, y, w, h = [int(v) for v in box]
    if w < 4 or h < 4:
        return None
    patch = frame[y:y + h, x:x + w].astype(np.float64)
    b, g, r = patch[:, :, 0].mean(), patch[:, :, 1].mean(), patch[:, :, 2].mean()
    return (r, g, b)

def extract_subject(subject, clip_dir, meta, out_dir, detect_every=5):
    clips = sorted(glob.glob(os.path.join(clip_dir, f"clip_{subject}_*.avi")))
    if not clips:
        print(f"{subject}: no clips"); return
    cap = cv2.VideoCapture(clips[0])
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.264
    cap.release()

    mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True)

    n = len(clips)
    boxes = np.full((n, 3, 4), np.nan)
    rgb_rows = []
    gt_t, gt_ppg = [], []
    last_boxes = None
    last_det_t = -1e9

    for k, clip in enumerate(clips):
        cap = cv2.VideoCapture(clip)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 2)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            continue
        t = (k + 2) / fps

        if last_boxes is None or (t - last_det_t) * fps >= detect_every:
            res = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                last_boxes = get_rois(lm, frame.shape[1], frame.shape[0])
                last_det_t = t
        if last_boxes is not None:
            boxes[k] = last_boxes

        for ridx, box in enumerate(last_boxes if last_boxes is not None else []):
            m = roi_mean(frame, box)
            if m is not None:
                rgb_rows.append((t, ridx, m[0], m[1], m[2]))

        row = meta[meta.clip_filename == os.path.basename(clip)]
        if len(row):
            gt_t.append(t); gt_ppg.append(row.ppg_signal.values[0])

    rgb = pd.DataFrame(rgb_rows, columns=["t_s", "roi", "r_mean", "g_mean", "b_mean"])
    rgb.to_csv(os.path.join(out_dir, f"{subject}_rgb.csv"), index=False)
    gt = pd.DataFrame({"t_s": gt_t, "ppg": gt_ppg})
    gt.to_csv(os.path.join(out_dir, f"{subject}_gt.csv"), index=False)
    np.save(os.path.join(out_dir, f"{subject}_boxes.npy"), boxes)
    n_det = int((~np.isnan(boxes[:, 0, 0])).sum())
    print(f"{subject}: {n} frames, {n_det} with face ({100*n_det/n:.0f}%), "
          f"fps={fps:.3f}, dur={n/fps:.1f}s")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subjects", nargs="*", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    meta = pd.read_csv(os.path.join(args.clips, "metadata.csv"))
    meta["subject_id"] = meta.subject_id.astype(str)
    subjects = args.subjects or sorted(meta.subject_id.unique())
    for s in subjects:
        extract_subject(s, args.clips, meta, args.out)

if __name__ == "__main__":
    main()
