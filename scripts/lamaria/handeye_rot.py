"""Residual cam0-IMU rotation of a LaMAria calibration, fitted from the gyro against pseudo-GT.

usage: handeye_rot.py DATA SEQ START END [--calib CALIB_JSON] [--write OUT_JSON]

Between consecutive pseudo-GT stamps in [START, END] s (since the first cam0 frame), a is the
integrated gyro rotation (factory-rectified and moved to device time, as the app's loader does)
and b the pseudo-GT relative rotation in the calibration's IMU frame. A small rotation θ of the
cam0 extrinsic and a gyro bias β fit, by linear least squares,
    a_i - b_i = θ × b_i + β dt_i,
so the corrected extrinsic is R_new = Exp(θ) R(cam0.T_b_s.qvec) (xyzw), tvec unchanged. Prints θ
in degrees, its norm, β and the median per-interval mismatch before and after; `--write` saves a
copy of the calibration (default DATA/SEQ/pinhole_calibrations/SEQ.json) with R_new. Refitting
with the written copy as --calib should give |θ| near 0 (S7 redesign 4, fact 8).
"""

import argparse
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

FACTORY_IMU_LABEL = "imu-right"  # apps/kornia-slam-app/src/datasets/lamaria.rs
MAX_GAP_NS = 500_000_000


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def gyro(data, seq):
    """Rectified gyro samples at device time: (t_ns float, rad/s)."""
    raw = np.loadtxt(os.path.join(data, seq, "asl", seq, "aria", "imu0", "data.csv"), delimiter=",", comments="#")
    factory = json.load(open(os.path.join(data, "..", "factory", f"{seq}.factory.json")))
    g = next(c for c in factory["ImuCalibrations"] if c["Label"] == FACTORY_IMU_LABEL)["Gyroscope"]
    rect_inv = np.linalg.inv(np.array(g["Model"]["RectificationMatrix"]))
    w = (raw[:, 1:4] - np.array(g["Bias"]["Offset"])) @ rect_inv.T
    return raw[:, 0] - g.get("TimeOffsetSec_Device_Gyro", 0.0) * 1e9, w


def integrate(t, w, t0, t1):
    """Rotation vector of the gyro integrated over [t0, t1] ns (piecewise constant, clipped ends)."""
    k = np.searchsorted(t, t0, side="right") - 1
    r = Rotation.identity()
    while k + 1 < len(t) and t[k] < t1:
        a, b = max(t[k], t0), min(t[k + 1], t1)
        if b > a:
            r = r * Rotation.from_rotvec(0.5 * (w[k] + w[k + 1]) * (b - a) * 1e-9)
        k += 1
    return r.as_rotvec()


def pgt_imu(data, seq, calib):
    """Pseudo-GT world_from_imu rotations (world_from_cam0 * cam0_from_imu)."""
    rows = [line.split() for line in open(os.path.join(data, seq, "ground_truth", "pseudo_dense", f"{seq}.txt"))]
    rows = [r for r in rows if len(r) == 8]
    imu_from_cam0 = Rotation.from_quat(calib["cam0"]["T_b_s"]["qvec"])
    return np.array([int(r[0]) for r in rows]), Rotation.from_quat([[float(x) for x in r[4:8]] for r in rows]) * imu_from_cam0.inv()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("seq")
    ap.add_argument("start", type=float)
    ap.add_argument("end", type=float)
    ap.add_argument("--calib")
    ap.add_argument("--write")
    o = ap.parse_args()
    calib_path = o.calib or os.path.join(o.data, o.seq, "pinhole_calibrations", f"{o.seq}.json")
    calib = json.load(open(calib_path))
    cam0 = os.path.join(o.data, o.seq, "asl", o.seq, "aria", "cam0", "data.csv")
    t_first = next(int(line.split(",")[0]) for line in open(cam0) if line[0].isdigit())
    tg, rg = pgt_imu(o.data, o.seq, calib)
    keep = np.flatnonzero((tg >= t_first + o.start * 1e9) & (tg <= t_first + o.end * 1e9))
    t, w = gyro(o.data, o.seq)
    rows, rhs, dts = [], [], []
    for i, j in zip(keep[:-1], keep[1:]):
        if tg[j] - tg[i] > MAX_GAP_NS:
            continue
        b = (rg[i].inv() * rg[j]).as_rotvec()
        a = integrate(t, w, tg[i], tg[j])
        dt = (tg[j] - tg[i]) * 1e-9
        rows.append(np.hstack([-skew(b), dt * np.eye(3)]))
        rhs.append(a - b)
        dts.append(dt)
    a_mat, y = np.vstack(rows), np.concatenate(rhs)
    x = np.linalg.lstsq(a_mat, y, rcond=None)[0]
    before = np.median(np.linalg.norm(y.reshape(-1, 3), axis=1))
    after = np.median(np.linalg.norm((y - a_mat @ x).reshape(-1, 3), axis=1))
    theta = np.degrees(x[0:3])
    print(
        f"theta_deg={theta[0]:.3f},{theta[1]:.3f},{theta[2]:.3f} norm={np.linalg.norm(theta):.3f} "
        f"bias_deg_s={np.degrees(x[3]):.4f},{np.degrees(x[4]):.4f},{np.degrees(x[5]):.4f} "
        f"intervals={len(rhs)} mismatch_med_deg={np.degrees(before):.3f}->{np.degrees(after):.3f}"
    )
    if o.write:
        r_new = Rotation.from_rotvec(x[0:3]) * Rotation.from_quat(calib["cam0"]["T_b_s"]["qvec"])
        calib["cam0"]["T_b_s"]["qvec"] = [float(v) for v in r_new.as_quat()]
        json.dump(calib, open(o.write, "w"), indent=1)


if __name__ == "__main__":
    main()
