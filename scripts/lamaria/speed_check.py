"""Speed, tilt, scale, forward-velocity and yaw drift of a `--vio-states` file (or a pose-only
trajectory) against pseudo-GT, for scripts/lamaria/check.sh.

usage: speed_check.py STATES PGT_IMU_TXT [MAX_S]

STATES is the app's `--vio-states` file (ns stamp, world_from_imu pose tx ty tz qx qy qz qw, then
vx vy vz bg(3) ba(3) ... segment links) or an 8-column world_from_imu trajectory (`TRAJ=`, pose
columns only). PGT_IMU_TXT is pseudo-GT already in world_from_imu (`pgt_to_imu.py`). MAX_S keeps
only the first MAX_S seconds of states. Prints
  speed_err_3s=<|v| error 3 s after the first state, m/s> speed_err_med=<median |v| error, m/s>
  tilt0= tilt_med= tilt_p90=<deg between world z seen from the body, at exact pseudo-GT stamps>
  scale_min= scale_max= scale_bins=a/b/..<estimated / pseudo-GT path over 10 s bins of 1 s chords>
  fwd_err_max=<largest 5 s bin mean of the forward body-velocity error, m/s>
  yaw_rate=<linear drift of the yaw of R_est R_pgt^T, deg/min> ba_p90=<|accel bias| p90, m/s^2>
  scale_med= scale_std=<median, std (%) of the 10 s bin scale after the bin's own rotation>
  ate2d_med= along_ate= cross_ate=<median 2D Sim3 ATE, m: full, along-track and cross-track errors only>
  cross_bin_std=<std over 20 s bins of atan2(sum of signed cross-track increment errors, path), deg>
  path_yaw_rate=<Theil-Sen slope of the 2D increment yaw of 30 s windows stepped 15 s, deg/min>
  yaw_span=<max - min of the 30 s window means of the orientation yaw error, deg>
  yaw_rw=<rms difference of consecutive non-overlapping 30 s path yaws / sqrt(0.5 min), deg/sqrt(min)>
  scale_fast= scale_slow= scale_speed_corr=<10 s bin ratio of summed 4-sample chord lengths, mean over
    bins whose pseudo-GT speed is above / at most 1.0 m/s, and its correlation with that speed>
  vcp=<score of virtual control points: 20 s position means every 40 s, Sim3, the evaluator's curve>
  bg_std=<largest per-axis std of the gyro bias after 20 s, deg/min>
  bg_std60=<the same after 60 s: a tight bias walk is still settling over 20-60 s (S7 redesign 5, G1)>
Pseudo-GT is gravity-aligned, so tilt is the gravity error of the estimate; scale drift shows as a
path ratio away from 1 (S7 redesign 2). Pose columns use only states whose stamp equals a
pseudo-GT stamp: pseudo-GT has gaps up to 1 s, and a slerp across a head turn read 4.9° of tilt
on a still start that is 0.77° at the exact stamps (S7 redesign 3, step J).
The evaluator fits a Sim3 and scores 2D errors, so a constant scale costs nothing; the columns
from scale_med on judge dispersion and drift rates instead (S7 redesign 4, step J2).
A tracker's path yaw over 240 s is a few steps, not a line: a least-squares fit read -0.09 to -1.45
deg/min on one R_11 run depending on the windowing, so the rate is a Theil-Sen slope and the
steps show as yaw_span and yaw_rw. Refined scale splits by walking speed, not by convergence
(fast 1.059, slow 1.004 on R_11 100-340), hence the fast / slow columns (S7 redesign 5, step J3).
"""

import sys

import numpy as np
from scipy.spatial.transform import Rotation

AT_S = 3.0
BIN_S, CHORD_S, BIN_MIN_PATH_M = 10.0, 1.0, 3.0
FWD_BIN_S, FWD_MIN_SAMPLES, FWD_MIN_SPEED = 5.0, 5, 0.8
BIN_MIN_SAMPLES = 8
YAW_WIN_S, YAW_STEP_S = 30.0, 15.0
FAST_MPS, SPEED_CHORD = 1.0, 4
VCP_FIRST_S, VCP_EVERY_S, VCP_SPAN_S, VCP_MIN = 5.0, 40.0, 20.0, 4
BG_SKIP_S, BG_SKIP_LATE_S = 20.0, 60.0
CROSS_BIN_S = 20.0
# lamaria/utils/metrics.py piecewise_linear_scoring
SCORE_X = [0.00, 0.05, 0.20, 0.50, 1.00, 2.00, 5.00, 10.00]
SCORE_Y = [20, 20, 18, 15, 12, 8, 4, 0]


def table(path, width=None):
    rows = [line.split() for line in open(path) if line.strip() and not line.startswith("#")]
    rows = [r for r in rows if width is None or len(r) == width]
    return np.array([int(r[0]) for r in rows], dtype=np.int64), np.array([[float(x) for x in r[1:]] for r in rows])


def pgt_speed(path):
    """Pseudo-GT speed: central finite difference of its positions (also used by still_spans.py)."""
    t, g = table(path, width=8)
    return t, np.linalg.norm(np.gradient(g[:, 0:3], t.astype(np.float64) * 1e-9, axis=0), axis=1)


def interp(t_query, t, values):
    return np.stack([np.interp(t_query, t, values[:, i]) for i in range(values.shape[1])], axis=1)


def scale_bins(ts, pos, seg, tg, pg):
    """Path ratio per 10 s bin; chords that cross a reset (segment change) are left out."""
    ratios = []
    for start in np.arange(ts[0], ts[-1], BIN_S):
        k = np.arange(start, min(start + BIN_S, ts[-1]), CHORD_S)
        if len(k) < 2:
            continue
        same = np.diff(np.interp(k, ts, seg)) == 0
        est = np.linalg.norm(np.diff(interp(k, ts, pos), axis=0), axis=1)[same].sum()
        ref = np.linalg.norm(np.diff(interp(k, tg, pg), axis=0), axis=1)[same].sum()
        if ref >= BIN_MIN_PATH_M:
            ratios.append(est / ref)
    return ratios


def umeyama(src, dst):
    """Scale, rotation and translation with dst ~ c R src + t (least squares)."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - md
    u, d, vt = np.linalg.svd(b.T @ a / len(src))
    e = np.eye(3)
    e[2, 2] = np.sign(np.linalg.det(u @ vt))
    r = u @ e @ vt
    c = (d * np.diag(e)).sum() / (a * a).sum(axis=1).mean()
    return c, r, md - c * r @ ms


def sim3_apply(src, dst):
    c, r, t = umeyama(src, dst)
    return c * src @ r.T + t


def cp_score(err):
    """Mean score of 2D errors on the evaluator's curve, 0-100."""
    return float(np.mean(np.interp(err, SCORE_X, SCORE_Y, right=0.0))) * 5.0


def theil_sen(x, y):
    """Median of the pairwise slopes."""
    i, j = np.triu_indices(len(x), 1)
    return float(np.median((y[j] - y[i]) / (x[j] - x[i])))


def window_columns(tc, p, g, seg, q_est, q_ref):
    """Dispersion and drift columns at exact pseudo-GT stamps: tc s, p estimate, g pseudo-GT, q xyzw."""
    same = seg[1:] == seg[:-1]
    path = np.linalg.norm(np.diff(g, axis=0), axis=1)

    def windows(first, every, span):
        lo = tc[0] + first
        while lo + span <= tc[-1]:
            k = (tc >= lo) & (tc < lo + span)
            yield lo, np.flatnonzero(k)
            lo += every

    def rich(k):
        return len(k) >= BIN_MIN_SAMPLES and path[k[:-1]][same[k[:-1]]].sum() >= BIN_MIN_PATH_M

    # Scale per 10 s bin after the bin's own rotation, so heading drift does not read as scale.
    ratios = []
    for _, k in windows(0.0, BIN_S, BIN_S):
        if not rich(k):
            continue
        _, r, _ = umeyama(p[k], g[k])
        keep = same[k[:-1]]
        dp, dg = (np.diff(p[k], axis=0) @ r.T)[keep], np.diff(g[k], axis=0)[keep]
        ratios.append((dp * dg).sum() / (dg * dg).sum())
    if ratios:
        med = np.median(ratios)
        scale = f"scale_med={med:.3f} scale_std={100.0 * np.std(ratios) / med:.2f}%"
    else:
        scale = "scale_med=NA scale_std=NA"
    # Sim3 over the run; the increment errors split along / across the pseudo-GT heading and
    # re-integrated tell a scale error (along) from a heading error (cross).
    a = sim3_apply(p, g)
    ate = np.median(np.linalg.norm((a - g)[:, :2], axis=1))
    e = (np.diff(a, axis=0) - np.diff(g, axis=0))[:, :2] * same[:, None]
    dg = np.diff(g, axis=0)[:, :2]
    u = dg / np.maximum(np.linalg.norm(dg, axis=1), 1e-9)[:, None]
    along = (e * u).sum(axis=1)[:, None] * u
    parts = []
    for err in (along, e - along):
        q = g.copy()
        q[1:, :2] += np.cumsum(err, axis=0)
        parts.append(np.median(np.linalg.norm((sim3_apply(q, g) - g)[:, :2], axis=1)))
    # Heading error gained per 20 s bin: signed cross-track error over the path walked. Its std,
    # unlike cross_ate, is not re-aligned away by the run's Sim3 (S7 redesign 9, F6).
    cross = u[:, 0] * e[:, 1] - u[:, 1] * e[:, 0]
    walked = np.linalg.norm(dg, axis=1) * same
    heading = [np.degrees(np.arctan2(cross[k[:-1]].sum(), walked[k[:-1]].sum()))
               for _, k in windows(0.0, CROSS_BIN_S, CROSS_BIN_S) if len(k) >= 2]
    cbs = f"{np.std(heading):.2f}" if len(heading) >= 2 else "NA"
    # Heading of the path itself: the 2D rotation that best maps the pseudo-GT increments of a
    # 30 s window onto the estimate's, beside the window mean of the orientation yaw error.
    oyaw = np.degrees(np.unwrap((Rotation.from_quat(q_est) * Rotation.from_quat(q_ref).inv()).as_euler("ZYX")[:, 0]))
    nw, tw, yw, ow = [], [], [], []
    for n, (lo, k) in enumerate(windows(0.0, YAW_STEP_S, YAW_WIN_S)):
        if rich(k):
            keep = same[k[:-1]]
            dp, dg = np.diff(p[k, :2], axis=0)[keep], np.diff(g[k, :2], axis=0)[keep]
            nw.append(n)
            tw.append((lo + YAW_WIN_S / 2) / 60.0)
            yw.append(np.arctan2((dg[:, 0] * dp[:, 1] - dg[:, 1] * dp[:, 0]).sum(), (dg * dp).sum()))
            ow.append(oyaw[k].mean())
    yaw = "path_yaw_rate=NA yaw_span=NA yaw_rw=NA"
    if len(tw) >= 2:
        nw, yw = np.array(nw), np.degrees(np.unwrap(yw))
        # Windows 30 s apart do not overlap: their yaw difference is the 30 s heading random walk.
        e = np.flatnonzero(nw % 2 == 0)
        d = np.diff(yw[e])[np.diff(nw[e]) == 2]
        rw = f"{np.sqrt((d**2).mean()) / np.sqrt(0.5):.2f}" if len(d) else "NA"
        yaw = (
            f"path_yaw_rate={theil_sen(np.array(tw), yw):.3f} yaw_span={max(ow) - min(ow):.2f} yaw_rw={rw}"
        )
    # Rotation-free scale on 1 s chords per 10 s bin, split by the bin's pseudo-GT speed.
    sf, ss, sv = [], [], []
    c = SPEED_CHORD
    for _, k in windows(0.0, BIN_S, BIN_S):
        if not rich(k) or len(k) <= c:
            continue
        ok = seg[k[c:]] == seg[k[:-c]]
        ratio = (np.linalg.norm(p[k[c:]] - p[k[:-c]], axis=1)[ok].sum()
                 / np.linalg.norm(g[k[c:]] - g[k[:-c]], axis=1)[ok].sum())
        v = path[k[:-1]][same[k[:-1]]].sum() / (tc[k[-1]] - tc[k[0]])
        (sf if v > FAST_MPS else ss).append(ratio)
        sv.append((ratio, v))
    split = " ".join(f"{name}={np.mean(r):.3f}" if r else f"{name}=NA" for name, r in (("scale_fast", sf), ("scale_slow", ss)))
    corr = f"{np.corrcoef(np.array(sv).T)[0, 1]:.2f}" if len(sv) >= 3 else "NA"
    # Virtual control points: position means, Sim3, the evaluator's 2D error and curve.
    vp, vg = [], []
    for _, k in windows(VCP_FIRST_S, VCP_EVERY_S, VCP_SPAN_S):
        if len(k):
            vp.append(p[k].mean(axis=0))
            vg.append(g[k].mean(axis=0))
    vcp = "NA"
    if len(vp) >= VCP_MIN:
        vp, vg = np.array(vp), np.array(vg)
        vcp = f"{cp_score(np.linalg.norm((sim3_apply(vp, vg) - vg)[:, :2], axis=1)):.1f}"
    return (
        f"{scale} ate2d_med={ate:.3f} along_ate={parts[0]:.3f} cross_ate={parts[1]:.3f} cross_bin_std={cbs} "
        f"{yaw} {split} scale_speed_corr={corr} vcp={vcp}"
    )


def exact_columns(t, s, seg, tg, g):
    """tilt, forward-velocity error and yaw drift at the states whose stamp is a pseudo-GT stamp."""
    common, i, j = np.intersect1d(t, tg, return_indices=True)
    if len(common) < 3:
        return "tilt0=NA tilt_med=NA tilt_p90=NA fwd_err_max=NA yaw_rate=NA"
    tc, seg = common.astype(np.float64) * 1e-9, seg[i]
    r_est, r_ref = Rotation.from_quat(s[i, 3:7]), Rotation.from_quat(g[j, 3:7])
    up = np.array([0.0, 0.0, 1.0])
    tilt = np.degrees(np.arccos(np.clip((r_est.inv().apply(up) * r_ref.inv().apply(up)).sum(axis=1), -1.0, 1.0)))
    # Body-frame velocities from both position tracks; the error along the pseudo-GT direction is
    # the forward ramp that the creep pays for with along-track tilt (S7 redesign 3, fact 2).
    v_est = r_est.inv().apply(np.gradient(s[i, 0:3], tc, axis=0))
    v_ref = r_ref.inv().apply(np.gradient(g[j, 0:3], tc, axis=0))
    speed = np.linalg.norm(v_ref, axis=1)
    fwd = ((v_est - v_ref) * v_ref / np.maximum(speed, 1e-9)[:, None]).sum(axis=1)
    # A difference across a reset is not a velocity.
    same = np.ones(len(tc), dtype=bool)
    same[1:] &= seg[1:] == seg[:-1]
    same[:-1] &= seg[1:] == seg[:-1]
    bins = np.floor((tc - t[0] * 1e-9) / FWD_BIN_S).astype(int)
    means = []
    for b in np.unique(bins):
        k = (bins == b) & same
        if k.sum() >= FWD_MIN_SAMPLES and speed[k].mean() >= FWD_MIN_SPEED:
            means.append(fwd[k].mean())
    fmax = f"{max(means):.3f}" if means else "NA"
    # Slope with one yaw offset per segment: each reset starts a new world.
    yaw = np.unwrap((r_est * r_ref.inv()).as_euler("ZYX")[:, 0])
    dt, dy = tc / 60.0, np.degrees(yaw)
    for sg in np.unique(seg):
        k = seg == sg
        dt[k] -= dt[k].mean()
        dy[k] -= dy[k].mean()
    rate = f"{(dt * dy).sum() / (dt * dt).sum():.3f}" if (dt * dt).sum() > 0 else "NA"
    return (
        f"tilt0={tilt[0]:.2f} tilt_med={np.median(tilt):.2f} tilt_p90={np.percentile(tilt, 90):.2f} "
        f"fwd_err_max={fmax} yaw_rate={rate}"
    )


def main(states_path, pgt_path, max_s=None):
    t, s = table(states_path)
    tg, g = table(pgt_path, width=8)
    _, speed_ref = pgt_speed(pgt_path)
    keep = (t >= tg[0]) & (t <= tg[-1])
    if max_s is not None:
        keep &= t <= t[0] + int(float(max_s) * 1e9)
    if not keep.any():
        print("speed_err_3s=NA speed_err_med=NA")
        return
    t, s = t[keep], s[keep]
    pose_only = s.shape[1] == 7
    seg = np.zeros(len(t)) if pose_only else s[:, 22]
    ts, tgs = t.astype(np.float64) * 1e-9, tg.astype(np.float64) * 1e-9
    ratios = scale_bins(ts, s[:, 0:3], seg, tgs, g[:, 0:3])
    smin, smax = (f"{min(ratios):.3f}", f"{max(ratios):.3f}") if ratios else ("NA", "NA")
    pose = (
        f"{exact_columns(t, s, seg, tg, g)} scale_min={smin} scale_max={smax} "
        f"scale_bins={'/'.join(f'{r:.3f}' for r in ratios) or 'NA'}"
    )
    common, i, j = np.intersect1d(t, tg, return_indices=True)
    if len(common) >= BIN_MIN_SAMPLES:
        pose += " " + window_columns(common.astype(np.float64) * 1e-9, s[i, 0:3], g[j, 0:3], seg[i], s[i, 3:7], g[j, 3:7])
    if pose_only:
        print(pose)
        return
    def bg_std(skip):
        late = ts >= ts[0] + skip
        return f"{np.degrees(s[late, 10:13].std(axis=0).max()) * 60.0:.2f}" if late.sum() > 1 else "NA"

    err = np.abs(np.linalg.norm(s[:, 7:10], axis=1) - np.interp(ts, tgs, speed_ref))
    at = np.searchsorted(t, t[0] + int(AT_S * 1e9))
    e3 = f"{err[at]:.3f}" if at < len(t) else "NA"
    ba = np.linalg.norm(s[:, 13:16], axis=1)
    print(f"speed_err_3s={e3} speed_err_med={np.median(err):.3f} {pose} ba_p90={np.percentile(ba, 90):.3f} bg_std={bg_std(BG_SKIP_S)} bg_std60={bg_std(BG_SKIP_LATE_S)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
