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
Pseudo-GT is gravity-aligned, so tilt is the gravity error of the estimate; scale drift shows as a
path ratio away from 1 (S7 redesign 2). Pose columns use only states whose stamp equals a
pseudo-GT stamp: pseudo-GT has gaps up to 1 s, and a slerp across a head turn read 4.9° of tilt
on a still start that is 0.77° at the exact stamps (S7 redesign 3, step J).
"""

import sys

import numpy as np
from scipy.spatial.transform import Rotation

AT_S = 3.0
BIN_S, CHORD_S, BIN_MIN_PATH_M = 10.0, 1.0, 3.0
FWD_BIN_S, FWD_MIN_SAMPLES, FWD_MIN_SPEED = 5.0, 5, 0.8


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
    if pose_only:
        print(pose)
        return
    err = np.abs(np.linalg.norm(s[:, 7:10], axis=1) - np.interp(ts, tgs, speed_ref))
    at = np.searchsorted(t, t[0] + int(AT_S * 1e9))
    e3 = f"{err[at]:.3f}" if at < len(t) else "NA"
    ba = np.linalg.norm(s[:, 13:16], axis=1)
    print(f"speed_err_3s={e3} speed_err_med={np.median(err):.3f} {pose} ba_p90={np.percentile(ba, 90):.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
