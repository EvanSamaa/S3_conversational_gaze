"""Per-frame head rotation (MediaPipe Face Mesh + PnP) and gaze (ETH-XGaze txt) for a clip.

Head pose: the 468 Face Mesh landmarks are fitted to MediaPipe's canonical face model
with cv2.solvePnP (the same idea as MediaPipe's face-geometry pipeline). Gaze: the
ETH-XGaze output written by the research fork of ptgaze, one line per frame:
    <True|False> [face_center xyz] [face_center + L * gaze_vector xyz]
in OpenCV camera coordinates (x right, y down, z away from the camera).

Both are expressed as camera-space angles in degrees:
    yaw   + = toward image right,  pitch + = up,  roll + = top of head toward image right
Output: <out>/<clip>.npz with head [N,3], gaze [N,2], valid [N], gaze_flag [N], fps.

    python tools/rhythmic_head/extract_head_pose.py --video clip.avi --gaze clip.txt \
        --face-model canonical_face_model.obj --out out_dir
"""
import argparse
import os
import re

import cv2
import numpy as np

FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def load_canonical(path):
    v = [list(map(float, l.split()[1:4])) for l in open(path) if l.startswith("v ")]
    v = np.asarray(v, np.float64)
    # canonical model: x right, y up, z toward the viewer  ->  OpenCV-aligned object frame
    return v * np.array([1.0, -1.0, -1.0])


def dir_to_angles(d):
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    yaw = np.degrees(np.arctan2(d[..., 0], -d[..., 2]))
    pitch = np.degrees(np.arctan2(-d[..., 1], np.hypot(d[..., 0], d[..., 2])))
    return yaw, pitch


def load_gaze(path, n):
    rows = []
    for line in open(path):
        nums = [float(x) for x in re.findall(FLOAT, line)]
        if len(nums) != 6:
            continue
        rows.append((line.strip().startswith("True"), nums[:3], nums[3:]))
    flag = np.array([r[0] for r in rows], bool)
    p0 = np.array([r[1] for r in rows]); p1 = np.array([r[2] for r in rows])
    yaw, pitch = dir_to_angles(p1 - p0)
    g = np.stack([yaw, pitch], 1)
    if len(g) != n:
        print("warning: {} gaze rows for {} frames; truncating/padding".format(len(g), n))
        pad = max(0, n - len(g))
        g = np.concatenate([g[:n], np.full((pad, 2), np.nan)])
        flag = np.concatenate([flag[:n], np.zeros(pad, bool)])
    return g, flag


def head_pose(video, model_pts):
    import mediapipe as mp
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                           refine_landmarks=False, min_detection_confidence=0.5,
                                           min_tracking_confidence=0.5)
    out, valid, err = [], [], []
    rvec = tvec = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            out.append([np.nan] * 3); valid.append(False); err.append(np.nan); continue
        lm = res.multi_face_landmarks[0].landmark
        img = np.array([[p.x * w, p.y * h] for p in lm[:468]], np.float64)
        f = float(max(w, h))
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
        if rvec is None:
            ok, rvec, tvec = cv2.solvePnP(model_pts, img, K, None, flags=cv2.SOLVEPNP_EPNP)
        ok, rvec, tvec = cv2.solvePnP(model_pts, img, K, None, rvec, tvec, useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(model_pts, rvec, tvec, K, None)
        e = float(np.sqrt(((proj[:, 0] - img) ** 2).sum(1)).mean() / (0.01 * w))  # % of width
        R, _ = cv2.Rodrigues(rvec)
        fwd = R @ np.array([0, 0, -1.0])
        up = R @ np.array([0, -1.0, 0])
        yaw, pitch = dir_to_angles(fwd)
        roll = np.degrees(np.arctan2(up[0], -up[1]))
        out.append([yaw, pitch, roll]); valid.append(ok and tvec[2, 0] > 0); err.append(e)
    cap.release()
    return np.asarray(out), np.asarray(valid), np.asarray(err), fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--gaze", required=True)
    ap.add_argument("--face-model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    head, valid, err, fps = head_pose(a.video, load_canonical(a.face_model))
    gaze, flag = load_gaze(a.gaze, len(head))
    valid = valid & np.all(np.isfinite(gaze), 1) & (np.abs(head[:, 0]) < 60) & (err < 3)
    os.makedirs(a.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(a.video))[0]
    np.savez(os.path.join(a.out, name + ".npz"), head=head, gaze=gaze, valid=valid, gaze_flag=flag,
             fps=fps, reproj_err=err)
    ok = valid
    c = [np.corrcoef(head[ok, i], gaze[ok, i])[0, 1] for i in range(2)]
    print("{}: {} frames @ {:.2f} fps, valid {:.1%}, reproj err {:.2f}% w, corr(head,gaze) yaw {:.2f} pitch {:.2f}, "
          "head yaw [{:.0f},{:.0f}] gaze yaw [{:.0f},{:.0f}]".format(
              name, len(head), fps, ok.mean(), np.nanmedian(err), c[0], c[1],
              *np.nanpercentile(head[ok, 0], [5, 95]), *np.nanpercentile(gaze[ok, 0], [5, 95])))


if __name__ == "__main__":
    main()
