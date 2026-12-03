"""Speed of a `--vio-states` file against pseudo-GT, for scripts/lamaria/check.sh.

usage: speed_check.py STATES PGT_IMU_TXT

STATES is the app's `--vio-states` file (ns stamp, world_from_imu pose, then vx vy vz ...).
PGT_IMU_TXT is pseudo-GT already in world_from_imu (`pgt_to_imu.py`). Speed is a norm, so the
two worlds need no alignment. Pseudo-GT speed is the central finite difference of its positions,
interpolated to each state stamp. Prints
  speed_err_3s=<|v| error 3 s after the first state, m/s> speed_err_med=<median |v| error, m/s>
A wrong start velocity shows as a large error at 3 s; the median is the whole window's.
"""

import sys

import numpy as np

AT_S = 3.0


def states(path):
    rows = [line.split() for line in open(path) if line.strip() and not line.startswith("#")]
    t = np.array([int(r[0]) for r in rows], dtype=np.int64)
    v = np.array([[float(x) for x in r[8:11]] for r in rows])
    return t, np.linalg.norm(v, axis=1)


def pgt_speed(path):
    rows = [line.split() for line in open(path) if len(line.split()) == 8]
    t = np.array([int(r[0]) for r in rows], dtype=np.int64)
    p = np.array([[float(x) for x in r[1:4]] for r in rows])
    ts = t.astype(np.float64) * 1e-9
    v = np.gradient(p, ts, axis=0)
    return t, np.linalg.norm(v, axis=1)


def main(states_path, pgt_path):
    t, s = states(states_path)
    tg, sg = pgt_speed(pgt_path)
    inside = (t >= tg[0]) & (t <= tg[-1])
    if not inside.any():
        print("speed_err_3s=NA speed_err_med=NA")
        return
    t, s = t[inside], s[inside]
    err = np.abs(s - np.interp(t.astype(np.float64), tg.astype(np.float64), sg))
    at = np.searchsorted(t, t[0] + int(AT_S * 1e9))
    e3 = f"{err[at]:.3f}" if at < len(t) else "NA"
    print(f"speed_err_3s={e3} speed_err_med={np.median(err):.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
