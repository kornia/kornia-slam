"""Speed, tilt, scale and accel bias of a `--vio-states` file against pseudo-GT, for
scripts/lamaria/check.sh.

usage: speed_check.py STATES PGT_IMU_TXT [MAX_S]

STATES is the app's `--vio-states` file (ns stamp, world_from_imu pose tx ty tz qx qy qz qw, then
vx vy vz bg(3) ba(3) ... segment links). PGT_IMU_TXT is pseudo-GT already in world_from_imu
(`pgt_to_imu.py`). MAX_S keeps only the first MAX_S seconds of states. Prints
  speed_err_3s=<|v| error 3 s after the first state, m/s> speed_err_med=<median |v| error, m/s>
  tilt0= tilt_p90=<deg between world z seen from the body, estimate against slerped pseudo-GT>
  scale_min= scale_max=<estimated / pseudo-GT path over 10 s bins of 1 s chords, bins >= 3 m>
  ba_p90=<90th percentile of |accel bias|, m/s^2>
Speed, tilt and path length need no world alignment: pseudo-GT is gravity-aligned, so tilt is
the gravity error of the estimate; scale drift shows as a path ratio away from 1 (S7 redesign 2).
"""

import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

AT_S = 3.0
BIN_S, CHORD_S, BIN_MIN_PATH_M = 10.0, 1.0, 3.0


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
    ts, tgs = t.astype(np.float64) * 1e-9, tg.astype(np.float64) * 1e-9
    err = np.abs(np.linalg.norm(s[:, 7:10], axis=1) - np.interp(ts, tgs, speed_ref))
    at = np.searchsorted(t, t[0] + int(AT_S * 1e9))
    e3 = f"{err[at]:.3f}" if at < len(t) else "NA"

    up = np.array([0.0, 0.0, 1.0])
    z_est = Rotation.from_quat(s[:, 3:7]).inv().apply(up)
    z_ref = Slerp(tgs, Rotation.from_quat(g[:, 3:7]))(ts).inv().apply(up)
    tilt = np.degrees(np.arccos(np.clip((z_est * z_ref).sum(axis=1), -1.0, 1.0)))
    ratios = scale_bins(ts, s[:, 0:3], s[:, 22], tgs, g[:, 0:3])
    smin, smax = (f"{min(ratios):.3f}", f"{max(ratios):.3f}") if ratios else ("NA", "NA")
    ba = np.linalg.norm(s[:, 13:16], axis=1)
    print(
        f"speed_err_3s={e3} speed_err_med={np.median(err):.3f} tilt0={tilt[0]:.1f} "
        f"tilt_p90={np.percentile(tilt, 90):.1f} scale_min={smin} scale_max={smax} "
        f"ba_p90={np.percentile(ba, 90):.3f}"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
