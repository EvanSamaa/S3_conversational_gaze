"""Render a comparison grid: source video on top, then one row per separation variant,
columns [raw head | rhythmic only | gaze-directed only], on a gray head mesh whose eyes
follow the measured gaze. Under each head, a +-4 s strip of yaw (blue) and pitch (orange).

    python tools/rhythmic_head/render_grid.py --pose clip.npz --video clip.avi --out clip_grid.mp4

The eyes always point along the measured world gaze, so the three columns differ only in
head rotation; eye-in-head is clamped to +-40 degrees.
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from s3gaze.preprocessing.rhythmic_head import separate  # noqa: E402

ROWS = [("A", "A  literal", "paper text as written"),
        ("B", "B  paper intent", "band + gain, tau = mean"),
        ("S", "S  soft", "soft tau gate, 1.5 s"),
        ("F", "F  fit-gated", "gate on fit, 3 s windows"),
        ("D", "D  gaussian", "old notebook method")]
COLS = ["raw", "rhythmic only (x2)", "gaze-directed only"]
RHYTHM_GAIN = 2.0
CELL, STRIP, LABEL_W, HEADER_H = 220, 56, 170, 30
SS = 2  # supersampling


# ----------------------------------------------------------------------------- geometry

def sphere(nu, nv):
    u = np.linspace(0, 2 * np.pi, nu + 1)[:-1]
    v = np.linspace(0, np.pi, nv + 1)
    V = np.array([[np.sin(b) * np.cos(a), np.cos(b), np.sin(b) * np.sin(a)] for b in v for a in u])
    F = []
    for i in range(nv):
        for j in range(nu):
            a, b = i * nu + j, i * nu + (j + 1) % nu
            c, d = a + nu, b + nu
            if i > 0:
                F.append([a, b, d])
            if i < nv - 1:
                F.append([a, d, c])
    return V, np.array(F)


def rot(yaw, pitch, roll=0.0):
    """Object (OpenCV frame, face toward -z) -> camera. R @ (0,0,-1) has the given yaw/pitch."""
    a, b, c = np.radians(-yaw), np.radians(-pitch), np.radians(roll)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def rot_image_roll(yaw, pitch, roll):
    """Like rot(), but `roll` is the tilt of the head's up vector seen in the image (the
    definition used by extract_head_pose.py); solved by fixed-point iteration."""
    c = roll
    for _ in range(6):
        up = rot(yaw, pitch, c) @ np.array([0, -1.0, 0])
        c += roll - np.degrees(np.arctan2(up[0], -up[1]))
    return rot(yaw, pitch, c)


def angles_of(d):
    d = d / np.linalg.norm(d)
    return np.degrees(np.arctan2(d[0], -d[2])), np.degrees(np.arctan2(-d[1], np.hypot(d[0], d[2])))


class HeadMesh:
    def __init__(self):
        V, F = sphere(28, 18)
        self.head_V = V * np.array([0.72, 0.95, 0.82])
        self.head_F = F
        n = V * np.array([0.72, 0.95, 0.82])
        nV, nF = sphere(10, 6)
        self.nose_V = nV * np.array([0.10, 0.20, 0.16]) + np.array([0, 0.10, -0.84])
        self.nose_F = nF
        eV, eF = sphere(16, 12)
        self.eye_r = 0.135
        self.eye_V = eV * self.eye_r
        self.eye_F = eF
        cen = self.eye_V[eF].mean(1)
        self.eye_iris = (-cen[:, 2] / self.eye_r) > 0.72  # faces near the eye's -z pole
        self.eye_centers = [np.array([-0.25, -0.16, -0.69]), np.array([0.25, -0.16, -0.69])]
        self.light = np.array([-0.35, -0.45, -1.0]); self.light /= np.linalg.norm(self.light)

    def render(self, yaw, pitch, roll, gaze_yaw, gaze_pitch, size):
        R = rot_image_roll(yaw, pitch, roll)
        g = rot(gaze_yaw, gaze_pitch) @ np.array([0, 0, -1.0])
        ey, ep = angles_of(R.T @ g)
        Re = rot(np.clip(ey, -40, 40), np.clip(ep, -40, 40))
        tris, cols = [], []
        def add(V, F, colour):
            W = V @ R.T
            T = W[F]
            tris.append(T); cols.append(colour)
        add(self.head_V, self.head_F, np.full(len(self.head_F), 0.62))
        add(self.nose_V, self.nose_F, np.full(len(self.nose_F), 0.62))
        for c in self.eye_centers:
            add(self.eye_V @ Re.T + c, self.eye_F, np.where(self.eye_iris, 0.08, 0.95))
        T = np.concatenate(tris); C = np.concatenate(cols)
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        vis = nrm[:, 2] < 0
        T, C, nrm = T[vis], C[vis], nrm[vis]
        shade = 0.30 + 0.70 * np.clip(nrm @ self.light, 0, 1)
        order = np.argsort(-T[:, :, 2].mean(1))
        S = size * SS
        img = np.full((S, S, 3), 255, np.uint8)
        pts = (T[:, :, :2] * (0.42 * S) + S / 2).astype(np.int32)
        val = np.clip(C * shade * 255, 0, 255).astype(np.uint8)
        for i in order:
            v = int(val[i]); cv2.fillConvexPoly(img, pts[i], (v, v, v))
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- strips

def strip(series, t, fps, w, h, rng=12.0, span_s=4.0):
    img = np.full((h, w, 3), 250, np.uint8)
    cv2.line(img, (0, h // 2), (w, h // 2), (220, 220, 220), 1)
    L = int(span_s * fps)
    lo, hi = t - L, t + L
    xs = np.linspace(0, w - 1, hi - lo)
    for k, colour in ((0, (200, 110, 30)), (1, (30, 140, 240))):  # BGR: yaw blue, pitch orange
        idx = np.clip(np.arange(lo, hi), 0, len(series) - 1)
        y = series[idx, k]
        ys = h / 2 - np.clip(y / rng, -1, 1) * (h / 2 - 3)
        cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, colour, 1, cv2.LINE_AA)
    cv2.line(img, (w // 2, 0), (w // 2, h), (120, 120, 120), 1)
    cv2.putText(img, "+-{:.0f} deg".format(rng), (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (130, 130, 130), 1, cv2.LINE_AA)
    return img


def text(img, s, org, scale=0.5, colour=(30, 30, 30), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--max-seconds", type=float, default=None)
    a = ap.parse_args()

    d = np.load(a.pose)
    fps = float(d["fps"]); head = d["head"]; valid = d["valid"]
    gaze_vis = ndimage.gaussian_filter1d(ndimage.median_filter(d["gaze"], (5, 1)), 1.5, axis=0)
    n = len(head)
    if a.max_seconds:
        n = min(n, int(a.max_seconds * fps))
    parts = {}
    for key, _, _ in ROWS:
        r, g, _ = separate(head, d["gaze"], fps, valid, key)
        parts[key] = (r, g)
    raw = parts["A"][0] + parts["A"][1]

    mesh = HeadMesh()
    grid_w = LABEL_W + 3 * CELL
    src_w = grid_w; cap = cv2.VideoCapture(a.video)
    sw, sh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_h = int(round(src_w * sh / sw / 2) * 2)
    H = src_h + HEADER_H + len(ROWS) * (CELL + STRIP)
    W = grid_w + (grid_w % 2)
    H += H % 2
    title = a.title or os.path.splitext(os.path.basename(a.video))[0]
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                           "-preset", "veryfast", a.out], stdin=subprocess.PIPE)
    for t in range(n):
        ok, frame = cap.read()
        canvas = np.full((H, W, 3), 255, np.uint8)
        if ok:
            canvas[:src_h, :src_w] = cv2.resize(frame, (src_w, src_h), interpolation=cv2.INTER_AREA)
        text(canvas, "{}   t = {:5.1f} s".format(title[:60], t / fps), (8, src_h - 10), 0.5, (255, 255, 255), 2)
        text(canvas, "{}   t = {:5.1f} s".format(title[:60], t / fps), (8, src_h - 10), 0.5, (20, 20, 20), 1)
        y0 = src_h
        for c, name in enumerate(COLS):
            text(canvas, name, (LABEL_W + c * CELL + 8, y0 + 21), 0.55, (40, 40, 40), 1)
        y0 += HEADER_H
        gy, gp = gaze_vis[t]
        raw_img = mesh.render(*raw[t], gy, gp, CELL)
        raw_strip = strip(raw - np.median(raw, 0), t, fps, CELL, STRIP, rng=40.0)
        for ri, (key, label, sub) in enumerate(ROWS):
            r, g = parts[key]
            ry = y0 + ri * (CELL + STRIP)
            text(canvas, label, (8, ry + CELL // 2 - 6), 0.55, (20, 20, 20), 1)
            text(canvas, sub, (8, ry + CELL // 2 + 14), 0.38, (110, 110, 110), 1)
            cells = [(raw_img, raw_strip),
                     (mesh.render(*(RHYTHM_GAIN * r[t]), gy, gp, CELL), strip(r, t, fps, CELL, STRIP, rng=6.0)),
                     (mesh.render(*g[t], gy, gp, CELL), strip(g - np.median(g, 0), t, fps, CELL, STRIP, rng=40.0))]
            for ci, (im, st) in enumerate(cells):
                x = LABEL_W + ci * CELL
                canvas[ry:ry + CELL, x:x + CELL] = im
                canvas[ry + CELL:ry + CELL + STRIP, x:x + CELL] = st
            cv2.line(canvas, (0, ry), (W, ry), (225, 225, 225), 1)
        ff.stdin.write(canvas.tobytes())
    ff.stdin.close(); ff.wait(); cap.release()
    print("wrote", a.out, f"{n} frames, {W}x{H}")


if __name__ == "__main__":
    main()
