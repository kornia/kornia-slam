"""Replays the tracker's KLT on saved raw fisheye frames with other residual models (S7 redesign 9, T3).

usage: klt_replay.py <tracks.txt> <DATA> <seq> [--every 4] [--cam 0]

tracks.txt: a raw-fisheye --vio-tracks dump with the death column (D2 a2). Every `--every`-th frame pair,
each own observation of the camera is tracked again from the exact gyro start (the lens's own ray rotated
by the integrated gyro), with the tracker's kernel: an 11x11 window, 3 pyramid levels, 5 iterations
(epsilon 0.01, OpenCV's oscillation stop), the survivor filter (status, error <= 20, 10 px border,
<= 60 px move) and a level-0 round trip from the original pixel held to 0.2 px (flow_tracker.rs:405-422).
Arms: {translation, SE2} x {raw, zero-mean residual}, and gain-normalised SE2 (Basalt's patch,
frame_to_frame_optical_flow.h). Zero-mean subtracts the window's mean difference from each residual,
the change T4 would make in kornia-imgproc's track_template: b' = b - (sum diff / N)(sum Ix, sum Iy).
Prints, per arm, fb failures / tracks (all, theta < 45 deg, frames with |delta log mean| >= 3 %) and
forward failures; the control's per-frame correlation with the tracker's own fb deaths; and the
residual of the tracks only zero-mean saves (fb in translation-raw and SE2-raw, kept by
translation-zero-mean) to the exact start.
"""

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d, map_coordinates
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from handeye_rot import gyro, integrate  # noqa: E402

WIN, LEVELS, ITERS, EPS, OSC = 11, 3, 5, 0.01, 0.01
ROUND_TRIP_PX, MAX_ERROR, BORDER_PX, MAX_MOVE_PX = 0.2, 20.0, 10.0, 60.0
# kornia's MIN_EIGEN_THRESHOLD 1e-4 on unscaled Scharr (x32) at FLT_SCALE 2^-20: 1e-4 * 1024 in grey levels.
MIN_EIG = 1e-4 * 1024.0
HALF = (WIN - 1) / 2.0
OFF = np.stack(np.meshgrid(np.arange(WIN) - HALF, np.arange(WIN) - HALF), -1).reshape(-1, 2)  # (x, y)
ARMS = [("T", "raw"), ("T", "zm"), ("SE2", "raw"), ("SE2", "zm"), ("SE2", "gain")]


class Lens:
    """Aria RAD_TAN_THIN_PRISM_FISHEYE (kornia-3d Fisheye624Camera)."""

    def __init__(self, p):
        self.f, self.cx, self.cy = p[0], p[2], p[3]
        self.k, self.p, self.s = np.array(p[4:10]), p[10:12], p[12:16]

    def _tan(self, a, b):
        p0, p1 = self.p
        s0, s1, s2, s3 = self.s
        r2 = a * a + b * b
        t = 2.0 * (p0 * a + p1 * b)
        return a * (1 + t) + r2 * (p0 + s0 + s1 * r2), b * (1 + t) + r2 * (p1 + s2 + s3 * r2)

    def project(self, x):
        r = np.hypot(x[:, 0], x[:, 1])
        th = np.arctan2(r, x[:, 2])
        th2 = th * th
        thd = th * (1 + sum(k * th2 ** (i + 1) for i, k in enumerate(self.k)))
        s = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 1.0)
        g0, g1 = self._tan(s * x[:, 0], s * x[:, 1])
        ok = x[:, 2] > 1e-6
        return np.where(ok[:, None], np.stack([self.f * g0 + self.cx, self.f * g1 + self.cy], 1), np.nan)

    def unproject(self, uv):
        m = np.stack([(uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f], 1)
        ab = m.copy()
        for _ in range(20):  # tangential inverse, numeric Jacobian
            g = np.stack(self._tan(ab[:, 0], ab[:, 1]), 1)
            h = 1e-7
            ga = np.stack(self._tan(ab[:, 0] + h, ab[:, 1]), 1)
            gb = np.stack(self._tan(ab[:, 0], ab[:, 1] + h), 1)
            j = np.stack([(ga - g) / h, (gb - g) / h], 2)
            ab = ab - np.linalg.solve(j, (g - m)[:, :, None])[:, :, 0]
        rho = np.hypot(ab[:, 0], ab[:, 1])
        grid = np.linspace(0.0, 1.55, 20000)
        g2 = grid * grid
        thd = grid * (1 + sum(k * g2 ** (i + 1) for i, k in enumerate(self.k)))
        rising = np.flatnonzero(np.diff(thd) <= 0)
        end = rising[0] + 1 if len(rising) else len(grid)
        th = np.interp(rho, thd[:end], grid[:end])
        e = np.where(rho[:, None] > 1e-12, ab / np.maximum(rho, 1e-12)[:, None], 0.0)
        return np.stack([np.sin(th) * e[:, 0], np.sin(th) * e[:, 1], np.cos(th)], 1)


def pyr_down(img):
    k = np.array([1, 4, 6, 4, 1], float) / 16.0
    sm = convolve1d(convolve1d(img, k, axis=0, mode="mirror"), k, axis=1, mode="mirror")
    return sm[::2, ::2]


def scharr(img):
    d = np.array([-1.0, 0.0, 1.0])
    s = np.array([3.0, 10.0, 3.0])
    ix = convolve1d(convolve1d(img, -d, axis=1, mode="mirror"), s, axis=0, mode="mirror") / 32.0
    iy = convolve1d(convolve1d(img, -d, axis=0, mode="mirror"), s, axis=1, mode="mirror") / 32.0
    return ix, iy


def pyramid(path):
    img = np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    levels = [img]
    for _ in range(LEVELS - 1):
        levels.append(pyr_down(levels[-1]))
    return [(lv, *scharr(lv)) for lv in levels]


def sample(img, pts):
    """Bilinear samples at pts (N, M, 2) as (x, y)."""
    return map_coordinates(img, [pts[..., 1].ravel(), pts[..., 0].ravel()], order=1, mode="nearest").reshape(pts.shape[:-1])


def inside(pts_c, shape):
    """kornia's corner(): the window's top-left floor and its far edge + 1 inside the plane."""
    x0, y0 = np.floor(pts_c[:, 0] - HALF), np.floor(pts_c[:, 1] - HALF)
    return (x0 >= 0) & (y0 >= 0) & (x0 + WIN < shape[1]) & (y0 + WIN < shape[0])


def template(level, centre):
    img, ix, iy = level
    pts = centre[:, None, :] + OFF[None]
    return sample(img, pts), sample(ix, pts), sample(iy, pts), inside(centre, img.shape)


def solve(tmpl, level, start, model, resid, iters):
    """One level of the inverse-compositional solve; start (N, 2) level pixels. Returns pixel, status, error."""
    t, gx, gy, ok_t = tmpl
    img = level[0]
    n = len(start)
    if model == "T":
        jac = np.stack([gx, gy], -1)
    else:
        jac = np.stack([gx, gy, -gx * OFF[None, :, 1] + gy * OFF[None, :, 0]], -1)
    tm = t.mean(1, keepdims=True)
    if resid == "gain":
        jac = jac / tm[..., None]
    h = np.einsum("npi,npj->nij", jac, jac)
    h2 = np.einsum("npi,npj->nij", np.stack([gx, gy], -1), np.stack([gx, gy], -1))
    tr, det = h2[:, 0, 0] + h2[:, 1, 1], h2[:, 0, 0] * h2[:, 1, 1] - h2[:, 0, 1] ** 2
    min_eig = (tr - np.sqrt(np.maximum((h2[:, 0, 0] - h2[:, 1, 1]) ** 2 + 4 * h2[:, 0, 1] ** 2, 0))) / (2 * WIN * WIN)
    status = ok_t & (min_eig >= MIN_EIG) & (det > 1e-9) & np.isfinite(start).all(1)
    hinv = np.linalg.inv(h + np.eye(h.shape[1]) * 1e-12)
    pos, ang = start.copy(), np.zeros(n)
    prev = np.zeros((n, 2))
    active = status.copy()
    for it in range(iters):
        if not active.any():
            break
        inb = inside(pos, img.shape)
        status &= ~(active & ~inb)
        active &= inb
        c, s = np.cos(ang), np.sin(ang)
        rot = np.stack([c[:, None] * OFF[None, :, 0] - s[:, None] * OFF[None, :, 1],
                        s[:, None] * OFF[None, :, 0] + c[:, None] * OFF[None, :, 1]], -1)
        i = sample(img, pos[:, None, :] + rot)
        if resid == "raw":
            r = i - t
        elif resid == "zm":
            r = (i - t) - (i - t).mean(1, keepdims=True)
        else:
            r = i / np.maximum(i.mean(1, keepdims=True), 1e-6) - t / tm
        d = np.einsum("nij,nj->ni", hinv, np.einsum("npi,np->ni", jac, r))
        dt = d[:, :2]
        if model == "SE2":
            ang_new = ang - d[:, 2]
            cn, sn = np.cos(ang_new), np.sin(ang_new)
            step = -np.stack([cn * dt[:, 0] - sn * dt[:, 1], sn * dt[:, 0] + cn * dt[:, 1]], 1)
            ang = np.where(active, ang_new, ang)
        else:
            step = -dt
        pos = np.where(active[:, None], pos + step, pos)
        conv = (step ** 2).sum(1) <= EPS * EPS
        osc = (it > 0) & (np.abs(step + prev) < OSC).all(1) & ~conv
        pos = np.where((active & osc)[:, None], pos - 0.5 * step, pos)
        prev = step
        active &= ~(conv | osc)
    inb = inside(pos, img.shape)
    status &= inb
    c, s = np.cos(ang), np.sin(ang)
    rot = np.stack([c[:, None] * OFF[None, :, 0] - s[:, None] * OFF[None, :, 1],
                    s[:, None] * OFF[None, :, 0] + c[:, None] * OFF[None, :, 1]], -1)
    i = sample(img, pos[:, None, :] + rot)
    if resid == "raw":
        err = np.abs(i - t).mean(1)
    elif resid == "zm":
        err = np.abs((i - t) - (i - t).mean(1, keepdims=True)).mean(1)
    else:
        err = np.abs(i / np.maximum(i.mean(1, keepdims=True), 1e-6) - t / tm).mean(1) * tm[:, 0]
    return pos, status, err


def track(prev, cur, px, start, model, resid):
    """Forward pyramidal solve, survivor filter, level-0 round trip. Returns (fwd_ok, fb_fail, pixel)."""
    guess = start.copy()
    for lv in range(LEVELS - 1, 0, -1):
        sc = 2.0 ** lv
        tm = template(prev[lv], px / sc)
        pos, ok, _ = solve(tm, cur[lv], guess / sc, model, resid, ITERS)
        guess = np.where(ok[:, None], pos * sc, guess)
    tm = template(prev[0], px)
    pos, ok, err = solve(tm, cur[0], guess, model, resid, ITERS)
    h, w = cur[0][0].shape
    ok &= np.isfinite(err) & (err <= MAX_ERROR)
    ok &= (pos[:, 0] >= BORDER_PX) & (pos[:, 1] >= BORDER_PX) & (pos[:, 0] <= w - BORDER_PX) & (pos[:, 1] <= h - BORDER_PX)
    ok &= ((pos - px) ** 2).sum(1) <= MAX_MOVE_PX ** 2
    back_t = template(cur[0], pos)
    back, bok, _ = solve(back_t, prev[0], px, model, resid, ITERS)
    fb = ok & (~bok | (np.hypot(*(back - px).T) > ROUND_TRIP_PX))
    return ok, fb, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracks"); ap.add_argument("data"); ap.add_argument("seq")
    ap.add_argument("--every", type=int, default=4); ap.add_argument("--cam", type=int, default=0)
    a = ap.parse_args()
    cal = json.load(open(os.path.join(a.data, a.seq, "aria_calibrations", f"{a.seq}.json")))[f"cam{a.cam}"]
    lens = Lens(cal["params"])
    r_bc = Rotation.from_quat(cal["T_b_s"]["qvec"]).as_matrix()  # imu_from_cam, xyzw (handeye_rot.py)
    images = os.path.join(a.data, a.seq, "asl_raw", a.seq, "aria", f"cam{a.cam}", "data")

    obs, nxt = {}, {}
    for line in open(a.tracks):
        if line[0] == "#":
            continue
        f = line.split()
        if int(f[1]) != a.cam or f[6] != "1":
            continue
        s, tid = int(f[0]), int(f[2])
        if f[7] == "-":
            obs.setdefault(s, []).append((tid, float(f[3]), float(f[4])))
            nxt.setdefault(s, {})[tid] = "-"
        else:
            nxt.setdefault(s, {})[tid] = f[7]
    frames = sorted(obs)
    t_g, w = gyro(a.data, a.seq)
    rows = []  # per track: pair, theta, dlog, log_fb, then per arm fwd_ok, fb, pixel; start, tracked
    per_arm = {arm: {"ok": [], "fb": [], "pix": []} for arm in ARMS}
    meta = []
    for i in range(0, len(frames) - 1, a.every):
        fa, fb_ = frames[i], frames[i + 1]
        tracks = obs[fa]
        ids = np.array([t[0] for t in tracks])
        px = np.array([[t[1], t[2]] for t in tracks])
        r_imu = Rotation.from_rotvec(integrate(t_g, w, fa, fb_)).as_matrix().T  # R_cur_prev of the IMU
        r_cam = r_bc.T @ r_imu @ r_bc
        start = lens.project(lens.unproject(px) @ r_cam.T)
        start = np.where(np.isfinite(start), start, px)
        prev, cur = pyramid(os.path.join(images, f"{fa}.jpg")), pyramid(os.path.join(images, f"{fb_}.jpg"))
        dlog = abs(np.log(cur[0][0].mean()) - np.log(prev[0][0].mean()))
        ray = lens.unproject(px)
        theta = np.degrees(np.arccos(np.clip(ray[:, 2] / np.linalg.norm(ray, axis=1), -1, 1)))
        after = nxt.get(fb_, {})
        logged = np.array([after.get(t, "gone") for t in ids])
        tracked = np.array([[np.nan, np.nan]] * len(ids))
        for k, t in enumerate(ids):
            if logged[k] == "-":
                hit = [o for o in obs[fb_] if o[0] == t]
                if hit:
                    tracked[k] = hit[0][1:]
        for arm in ARMS:
            ok, fb, pos = track(prev, cur, px, start, *arm)
            per_arm[arm]["ok"].append(ok); per_arm[arm]["fb"].append(fb); per_arm[arm]["pix"].append(pos)
        meta.append((np.full(len(ids), i), theta, np.full(len(ids), dlog), logged == "fb", start, tracked))
    pair = np.concatenate([m[0] for m in meta]); theta = np.concatenate([m[1] for m in meta])
    dlog = np.concatenate([m[2] for m in meta]); log_fb = np.concatenate([m[3] for m in meta])
    start = np.concatenate([m[4] for m in meta]); tracked = np.concatenate([m[5] for m in meta])
    res = {arm: {k: np.concatenate(v) for k, v in d.items()} for arm, d in per_arm.items()}
    n = len(pair)
    near, step = theta < 45.0, dlog >= 0.03
    print(f"pairs={len(meta)} tracks={n} logged_fb_hazard={log_fb.mean():.4f} near45={near.mean() * 100:.1f}% "
          f"step3={step.mean() * 100:.1f}% start_to_tracked_med={np.nanmedian(np.hypot(*(start - tracked).T)):.2f}px")
    base = res[("T", "raw")]["fb"]
    for arm in ARMS:
        r = res[arm]
        fb = r["fb"]
        cut = lambda m: (1 - fb[m].sum() / max(base[m].sum(), 1)) * 100  # noqa: E731
        print(f"{arm[0]}-{arm[1]}: fb_hazard={fb.mean():.4f} fwd_fail={(~r['ok']).mean():.4f} "
              f"fb_near45={fb[near].mean():.4f} fb_step3_near45={fb[near & step].mean():.4f} "
              f"cut_vs_T-raw all={cut(np.ones(n, bool)):+.1f}% near45={cut(near):+.1f}% step3_near45={cut(near & step):+.1f}% "
              f"step3={cut(step):+.1f}%")
    rates = np.array([[base[pair == p].mean(), log_fb[pair == p].mean()] for p in np.unique(pair)])
    print(f"control T-raw: hazard {base.mean():.4f} vs logged {log_fb.mean():.4f} "
          f"({(base.mean() / log_fb.mean() - 1) * 100:+.1f}%), per-frame corr {np.corrcoef(rates.T)[0, 1]:.2f}")
    zm = res[("T", "zm")]
    saved = base & zm["ok"] & ~zm["fb"]
    only = saved & res[("SE2", "raw")]["fb"]
    for name, m in (("saved_by_T-zm", saved), ("saved_only_by_zm", only)):
        d = np.hypot(*(zm["pix"][m] - start[m]).T)
        dt = np.hypot(*(zm["pix"][m] - tracked[m]).T)
        print(f"{name}: n={m.sum()} residual_to_exact_start med={np.median(d):.2f}px p90={np.percentile(d, 90):.2f} "
              f"to_logged_track(med, n)={np.nanmedian(dt) if np.isfinite(dt).any() else float('nan'):.2f}/{np.isfinite(dt).sum()}")
    kept = zm["ok"] & ~zm["fb"] & ~base & res[("T", "raw")]["ok"]
    print(f"reference: kept by both T-raw and T-zm, residual to exact start med="
          f"{np.median(np.hypot(*(zm['pix'][kept] - start[kept]).T)):.2f}px")


if __name__ == "__main__":
    main()
