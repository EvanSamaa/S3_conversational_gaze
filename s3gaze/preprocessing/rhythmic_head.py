"""Separate rhythmic (speech-related) head rotation from gaze-driven head rotation.

This is the method used in the paper (appendix, "rhythmic head motion") to make the
training data for the head-motion model: per sliding window, head yaw/pitch is aligned to
gaze yaw/pitch with DTW (Giorgino 2009, dtw-python); where the alignment cost is low,
head and gaze are correlated and the aligned gaze is subtracted; where it is high, the
window is re-centred to the rest pose; the windows are then stitched back together.

The paper's method is variant B below, the default of `separate()` and what
`scripts/preprocess.py` stage 6 runs. The other variants are alternative readings of the
paper text, kept for comparison (tools/rhythmic_head/ renders them side by side).

All functions take angles in degrees, one row per frame:
    head  [N, 3]  yaw, pitch, roll   (camera space, + yaw = toward image right, + pitch = up)
    gaze  [N, 2]  yaw, pitch         (world/camera-space gaze, i.e. head + eye-in-head)
and return `rhythmic` [N, 3]. The gaze-driven part is `head - rhythmic`, so the two
always add up to the input exactly.

Variants
--------
A  "literal": unconstrained DTW on raw angles, subtract the aligned gaze (gain 1),
   hard threshold at tau = mean cost, high-cost windows re-centred to their mean.
B  (used in the paper) DTW on per-window normalised angles with a one-sided band (the
   head may lag gaze by 0-0.3 s), subtract k * aligned gaze with k fitted per window
   and axis on low-passed signals (the head covers only part of a gaze shift), hard
   threshold at tau, activity gate (no gaze shift -> no subtraction).
S  "soft": as B, plus a sigmoid gate instead of the hard threshold, a low-passed-head
   fallback for uncorrelated windows, a smoother aligned gaze, a finer hop and a final
   slow re-centring of the rhythmic channel.
F  "fit-gated": as S with 3 s windows, but a window counts as gaze-correlated when the
   fitted gaze-follow model explains its slow head motion (R^2 >= 0.3) instead of when
   its DTW cost is below the mean.
D  "gaussian": the earlier notebook method, x - gaussian(x, sigma=10 frames) then
   gaussian(sigma=3 frames), applied to all three axes.
"""
import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

try:
    import dtw as _dtw  # dtw-python, Giorgino 2009
except ImportError:  # pragma: no cover
    _dtw = None


# ----------------------------------------------------------------------------- helpers

def fill_invalid(x, valid):
    """PCHIP-interpolate rows where `valid` is False; hold the ends."""
    x = np.asarray(x, dtype=float).copy()
    valid = np.asarray(valid, bool) & np.all(np.isfinite(x), axis=1)
    if valid.all():
        return x
    if valid.sum() < 2:
        return np.zeros_like(x)
    t = np.arange(len(x))
    for c in range(x.shape[1]):
        f = PchipInterpolator(t[valid], x[valid, c], extrapolate=False)
        y = f(t)
        y[t < t[valid][0]] = x[valid, c][0]
        y[t > t[valid][-1]] = x[valid, c][-1]
        x[:, c] = y
    return x


def gsmooth(x, sigma):
    if sigma <= 0:
        return np.asarray(x, float)
    return ndimage.gaussian_filter1d(np.asarray(x, float), sigma, axis=0, mode="reflect")


def window_starts(n, win, hop):
    if n <= win:
        return [0]
    starts = list(range(0, n - win + 1, hop))
    if starts[-1] != n - win:
        starts.append(n - win)
    return starts


def run_dtw(h, g, band=None):
    """DTW of head (query) against gaze (reference), symmetric2 step pattern.

    band: None for unconstrained, or W (frames) to allow only 0 <= i - j <= W, i.e. the
    head may lag the gaze by up to W frames but never lead it.
    Returns (normalised cost, path_head_idx, path_gaze_idx).
    """
    if _dtw is None:
        raise ImportError("pip install dtw-python")
    kw = {}
    if band is not None:
        def win_fn(iw, jw, query_size, reference_size, window_size):
            d = iw - jw
            return (d >= 0) & (d <= window_size)
        kw = dict(window_type=win_fn, window_args={"window_size": int(band)})
    try:
        a = _dtw.dtw(h, g, step_pattern="symmetric2", distance_only=False, **kw)
    except ValueError:  # band admits no path (should not happen with square windows)
        a = _dtw.dtw(h, g, step_pattern="symmetric2", distance_only=False)
    return a.normalizedDistance, a.index1, a.index2


def aligned_reference(path_i, path_j, g, n):
    """For each head frame i, the mean of the gaze frames DTW matched to it."""
    out = np.zeros((n, g.shape[1]))
    cnt = np.zeros(n)
    np.add.at(out, path_i, g[path_j])
    np.add.at(cnt, path_i, 1)
    return out / np.maximum(cnt, 1)[:, None]


def znorm(x, floor=1.0):
    return (x - x.mean(0)) / np.maximum(x.std(0), floor)


def fit_gain(h, g, sigma):
    """Per-axis least-squares gain k (clipped to [0, 1]) of head on aligned gaze,
    on low-passed, mean-removed signals."""
    hl = gsmooth(h, sigma); hl -= hl.mean(0)
    gl = gsmooth(g, sigma); gl -= gl.mean(0)
    k = (hl * gl).sum(0) / np.maximum((gl * gl).sum(0), 1e-6)
    return np.clip(k, 0.0, 1.0)


def preprocess(head, gaze, valid, sigma_head, sigma_gaze, median=5):
    head = fill_invalid(head, valid)
    gaze = fill_invalid(gaze, valid)
    if median and median > 1:
        gaze = ndimage.median_filter(gaze, size=(median, 1), mode="reflect")
    return gsmooth(head, sigma_head), gsmooth(gaze, sigma_gaze)


def _overlap_add(n, pieces, win):
    """pieces: list of (start, [win, C] estimate). Hann-weighted overlap-add."""
    w = np.hanning(win + 2)[1:-1][:, None]
    acc = None
    wsum = np.zeros((n, 1))
    for s, est in pieces:
        if acc is None:
            acc = np.zeros((n, est.shape[1]))
        L = len(est)
        acc[s:s + L] += w[:L] * est
        wsum[s:s + L] += w[:L]
    return acc / np.maximum(wsum, 1e-9)


# ----------------------------------------------------------------------------- variants

def _dtw_variant(head, gaze, fps, valid, *, win_s, hop_s, band_s, normalise, gain,
                 gaze_lp_s, soft, fallback_lp_s, activity_deg, recentre_s,
                 sigma_head, sigma_gaze, roll_mode, gate="mean", r2_min=0.3):
    n = len(head)
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    H, G = preprocess(head, gaze, valid, sigma_head, sigma_gaze)
    win = max(8, int(round(win_s * fps)))
    win = min(win, n)
    hop = max(1, int(round(hop_s * fps)))
    band = None if band_s is None else max(1, int(round(band_s * fps)))
    Hxy = H[:, :2]
    H_slow = gsmooth(Hxy, fallback_lp_s * fps) if fallback_lp_s else None

    starts = window_starts(n, win, hop)
    costs, cand, active, r2s = [], [], [], []
    for s in starts:
        h = Hxy[s:s + win]; g = G[s:s + win]
        hq, gr = (znorm(h), znorm(g)) if normalise else (h, g)
        cost, pi, pj = run_dtw(hq, gr, band)
        ga = aligned_reference(pi, pj, g, len(h))
        if gaze_lp_s:
            ga = gsmooth(ga, gaze_lp_s * fps)
        elif normalise:  # remove DTW staircase plateaus
            ga = gsmooth(ga, 2.0)
        k = fit_gain(h, ga, 0.25 * fps) if gain else np.ones(2)
        est_corr = h.mean(0) + k * (ga - ga.mean(0))
        hl = gsmooth(h, 0.25 * fps); el = gsmooth(est_corr, 0.25 * fps)
        r2s.append(1 - ((hl - el) ** 2).sum() / max(((hl - hl.mean(0)) ** 2).sum(), 1e-6))
        est_ind = H_slow[s:s + win] if H_slow is not None else np.repeat(h.mean(0, keepdims=True), len(h), 0)
        costs.append(cost)
        cand.append((s, est_corr, est_ind))
        gaze_range = np.ptp(g, axis=0).max()
        active.append(gaze_range >= activity_deg if activity_deg else True)

    costs = np.asarray(costs)
    tau = costs.mean()
    r2s = np.asarray(r2s)
    if gate == "all":
        wgt = np.ones_like(costs)
    elif gate == "fit":  # correlated when the gaze-follow model explains the slow head motion
        wgt = 1.0 / (1.0 + np.exp(-np.clip((r2s - r2_min) / 0.1, -50, 50))) if soft else (r2s >= r2_min).astype(float)
    elif soft:
        scale = 0.25 * max(costs.std(), 1e-6)
        wgt = 1.0 / (1.0 + np.exp(-np.clip((tau - costs) / scale, -50, 50)))
    else:
        wgt = (costs <= tau).astype(float)
    wgt = wgt * np.asarray(active, float)

    pieces = [(s, wv * ec + (1 - wv) * ei) for (s, ec, ei), wv in zip(cand, wgt)]
    gaze_xy = _overlap_add(n, pieces, win)
    rhythmic_xy = Hxy - gaze_xy

    roll = H[:, 2:3]
    if roll_mode == "window_mean":
        roll_gaze = _overlap_add(n, [(s, np.repeat(roll[s:s + win].mean(0, keepdims=True), len(roll[s:s + win]), 0))
                                     for s in starts], win)
    else:  # slow trend, sigma 1 s
        roll_gaze = gsmooth(roll, 1.0 * fps)
    rhythmic = np.concatenate([rhythmic_xy, roll - roll_gaze], axis=1)

    if recentre_s:
        rhythmic = rhythmic - gsmooth(rhythmic, recentre_s * fps)

    info = {"tau": float(tau), "costs": costs, "r2": r2s, "weights": wgt, "starts": np.asarray(starts), "win": win}
    return rhythmic, info


def variant_A(head, gaze, fps, valid=None):
    """Literal reading of the paper text."""
    return _dtw_variant(head, gaze, fps, valid, win_s=1.5, hop_s=0.75, band_s=None, normalise=False,
                        gain=False, gaze_lp_s=None, soft=False, fallback_lp_s=None, activity_deg=None,
                        recentre_s=None, sigma_head=2.0, sigma_gaze=2.0, roll_mode="window_mean")


def variant_B(head, gaze, fps, valid=None):
    """The method used in the paper: banded, normalised DTW with a fitted gain.

    Head and gaze are denoised with Gaussian filters (1.5 and 2.5 frames; gaze also gets a
    5-frame median filter). Each 1.5 s window (0.5 s hop) is aligned with DTW
    (symmetric2 steps, cost normalised by path length) on per-window z-normalised angles,
    allowing the head to lag the gaze by 0-0.3 s but never lead it. Where the cost is at
    or below the shot's mean (tau) and the gaze moves by at least 3 degrees, the gaze-driven
    head is mean(head) + k * (aligned gaze - its mean) (the aligned gaze smoothed by 2
    frames to remove DTW staircase steps), with k fitted per axis on low-passed
    signals and clipped to [0, 1], because the head covers only part of a gaze shift;
    elsewhere it is the window's mean pose. Windows are overlap-added with Hann weights.
    Roll is not compared; its slow trend (Gaussian, 1 s) counts as gaze-driven.
    """
    return _dtw_variant(head, gaze, fps, valid, win_s=1.5, hop_s=0.5, band_s=0.3, normalise=True,
                        gain=True, gaze_lp_s=None, soft=False, fallback_lp_s=None, activity_deg=3.0,
                        recentre_s=None, sigma_head=1.5, sigma_gaze=2.5, roll_mode="slow")


def variant_S(head, gaze, fps, valid=None):
    """Soft-gated, slow-follow version expected to look best."""
    return _dtw_variant(head, gaze, fps, valid, win_s=1.5, hop_s=0.25, band_s=0.3, normalise=True,
                        gain=True, gaze_lp_s=0.15, soft=True, fallback_lp_s=0.4, activity_deg=3.0,
                        recentre_s=1.5, sigma_head=1.5, sigma_gaze=2.5, roll_mode="slow")


def variant_F(head, gaze, fps, valid=None):
    """As S, but a window counts as gaze-correlated when the fitted gaze-follow model
    explains its slow head motion (R^2 >= 0.3), instead of the paper's tau = mean DTW
    cost, which always discards about half the windows. 3 s windows."""
    return _dtw_variant(head, gaze, fps, valid, win_s=3.0, hop_s=0.25, band_s=0.3, normalise=True,
                        gain=True, gaze_lp_s=0.15, soft=True, fallback_lp_s=0.4, activity_deg=3.0,
                        recentre_s=1.5, sigma_head=1.5, sigma_gaze=2.5, roll_mode="slow", gate="fit")


def variant_D(head, gaze, fps, valid=None, sigma_slow=10, sigma_out=3):
    """The earlier notebook method (Remove_gaze_contribution_of_head.ipynb), all axes."""
    n = len(head)
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    h = fill_invalid(head, valid)
    rhythmic = gsmooth(h - gsmooth(h, sigma_slow), sigma_out)
    return rhythmic, {}


VARIANTS = {"A": variant_A, "B": variant_B, "S": variant_S, "F": variant_F, "D": variant_D}


def separate(head, gaze, fps, valid=None, variant="B"):
    """Return (rhythmic [N,3], gaze_driven [N,3], info). rhythmic + gaze_driven == head
    (after filling invalid frames)."""
    head_f = fill_invalid(head, np.ones(len(head), bool) if valid is None else valid)
    rhythmic, info = VARIANTS[variant](head, gaze, fps, valid)
    return rhythmic, head_f - rhythmic, info
