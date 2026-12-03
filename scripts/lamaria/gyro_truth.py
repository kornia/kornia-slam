"""The tracker's gyro bias and yaw against the raw gyro and pseudo-GT, for scripts/lamaria/check.sh.

usage: gyro_truth.py STATES DATA SEQ [--calib CALIB_JSON] [--write-factory OUT_JSON]
                     [--bias-ref X,Y,Z --late-from S --late-to S]

STATES is the app's `--vio-states` file (bias columns 10-12, rad/s). Over the pseudo-GT stamps
inside the run, the rectified gyro (handeye_rot.gyro) is dead-reckoned from the first pseudo-GT
attitude. A constant bias, linearised around the tracker's median, is fitted to the world-frame
rotation error by least squares: that is the bias the gyro wanted. Prints, in deg/min and deg:
  bg_off=<largest per-axis |tracker median bias - fitted constant|>
  bg_err_p90=<largest per-axis p90 of |tracker bias - fitted constant|, after the first 1/8>
  yaw_dr_gap=<rms of the tracker's yaw error minus the yaw error of the gyro dead-reckoned with the
    tracker's own bias trace; small means vision adds nothing to yaw>
  gyro_floor=<rms of the yaw residual with the fitted constant bias: the yaw a good bias would hold>
  turn_slope= turn_corr=<15 s blocks: slope and correlation of the tracker's yaw-error step on the
    pseudo-GT net turn; a gyro scale error shows as a slope>
  e_sym=<symmetric part of a 3x3 gyro scale E fitted with the constant bias, x1e-3, xx yy zz xy xz yz>
  bg_up_late=<with --bias-ref=X,Y,Z (deg/min, IMU frame, e.g. a full-run constant; "=" lets X be
    negative): mean over [late-from, late-to] s since the first state of (tracker bias - ref) . up,
    up the mean pseudo-GT world +z in the IMU frame over the span, not renormalised (|mean| is
    about 0.8), so the column is the mean up-projected bias error, the part that turns into yaw
    (S7 redesign 6, step J4)>
`--write-factory` saves a copy of the factory record (DATA/../factory/SEQ.factory.json) with the
imu-right gyro RectificationMatrix' = Rect (I + E_sym): the gyro model is
w_meas = (I + E) w_true + b in the rectified frame (S7 redesign 5, step J3). E comes from pseudo-GT:
diagnostics only, never a production calibration.
Fitted on one run window: R_11 100-340 w1 gives bg_off 0.75, gyro_floor 0.33, yaw_dr_gap 0.21.
On the M1 g2 full runs over 180-240 s: R_11 [0.55, 8.61, 0.33] gives bg_up_late 0.87, 1_19
[-4.43, 4.27, -0.96] gives 0.77.
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from handeye_rot import FACTORY_IMU_LABEL, gyro, pgt_imu  # noqa: E402
from speed_check import table  # noqa: E402

TURN_BLOCK_S = 15.0
DEG_MIN = np.degrees(1.0) * 60.0


def dead_reckon(tgy, w, tk, rk, bias):
    """Gyro attitude from rk[0] at the pseudo-GT stamps tk[1:]: world-frame rotation error to
    pseudo-GT, and its sensitivities to a constant bias (G, 3x3) and to a gyro scale E (H, 3x9)."""
    i0, i1 = np.searchsorted(tgy, tk[0]), np.searchsorted(tgy, tk[-1])
    tt, ww = tgy[i0 : i1 + 1], w[i0 : i1 + 1] - bias(tgy[i0 : i1 + 1])
    dts = np.diff(tt) * 1e-9
    wm = 0.5 * (ww[:-1] + ww[1:])
    dr = Rotation.from_rotvec(wm * dts[:, None]).as_matrix()
    r, g, h, kk = rk[0].copy(), np.zeros((3, 3)), np.zeros((3, 9)), 1
    es, gs, hs = [np.zeros(3)], [g.copy()], [h.copy()]
    for k in range(len(dts)):
        g += r * dts[k]
        h += np.kron(r, wm[k][None, :]) * dts[k]
        r = r @ dr[k]
        while kk < len(tk) and tt[k + 1] >= tk[kk]:
            es.append(Rotation.from_matrix(r @ rk[kk].T).as_rotvec())
            gs.append(g.copy())
            hs.append(h.copy())
            kk += 1
    return np.array(es), np.array(gs), np.array(hs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("states")
    ap.add_argument("data")
    ap.add_argument("seq")
    ap.add_argument("--calib")
    ap.add_argument("--write-factory")
    ap.add_argument("--bias-ref", help="x,y,z deg/min")
    ap.add_argument("--late-from", type=float, default=180.0)
    ap.add_argument("--late-to", type=float, default=240.0)
    o = ap.parse_args()
    calib = json.load(open(o.calib or os.path.join(o.data, o.seq, "pinhole_calibrations", f"{o.seq}.json")))
    tgy, w = gyro(o.data, o.seq)
    tg, rg = pgt_imu(o.data, o.seq, calib)
    t, s = table(o.states)
    keep = np.flatnonzero((tg >= t[0]) & (tg <= t[-1]))
    tk, rk = tg[keep], rg[keep].as_matrix()
    ts, bg = t.astype(np.float64), s[:, 10:13]

    b0 = np.median(bg, axis=0)
    e0, gm, hm = dead_reckon(tgy, w, tk, rk, lambda tt: np.tile(b0, (len(tt), 1)))
    n = len(e0)
    y = e0.reshape(-1)
    xg = np.concatenate(list(gm))
    d = np.linalg.lstsq(xg, y, rcond=None)[0]
    b_true = b0 + d
    floor = np.degrees((y - xg @ d).reshape(-1, 3)[:, 2]).std()
    xf = np.concatenate([np.concatenate([gm[k], hm[k]], axis=1) for k in range(n)])
    e = np.linalg.lstsq(xf, y, rcond=None)[0][3:12].reshape(3, 3)
    e_sym = 0.5 * (e + e.T)

    e_trk, _, _ = dead_reckon(tgy, w, tk, rk, lambda tt: np.stack([np.interp(tt, ts, bg[:, i]) for i in range(3)], 1))
    _, i, j = np.intersect1d(t, tk[:n], return_indices=True)
    yaw = np.degrees(np.unwrap((Rotation.from_quat(s[i, 3:7]) * Rotation.from_matrix(rk[j]).inv()).as_euler("ZYX")[:, 0]))
    yaw -= yaw[0]
    gap = np.std(yaw - np.degrees(e_trk[j, 2]))

    late = bg[len(bg) // 8 :] - b_true
    off = np.abs(b0 - b_true).max() * DEG_MIN
    p90 = np.percentile(np.abs(late), 90, axis=0).max() * DEG_MIN

    # Yaw-error step against the pseudo-GT net turn per 15 s block.
    tc = (tk[:n] - t[0]) * 1e-9
    tcom = (t[i] - t[0]) * 1e-9
    turn = np.degrees(np.unwrap(Rotation.from_matrix(rk[:n]).as_euler("ZYX")[:, 0]))
    step, net = [], []
    for lo in np.arange(0.0, tc[-1], TURN_BLOCK_S)[:-1]:
        a, b = np.searchsorted(tc, lo), np.searchsorted(tc, lo + TURN_BLOCK_S)
        ja, jb = np.searchsorted(tcom, lo), min(np.searchsorted(tcom, lo + TURN_BLOCK_S), len(yaw) - 1)
        step.append(yaw[jb] - yaw[ja])
        net.append(turn[b] - turn[a])
    turn_cols = "turn_slope=NA turn_corr=NA"
    if len(step) > 3:
        turn_cols = f"turn_slope={np.polyfit(net, step, 1)[0]:.2e} turn_corr={np.corrcoef(step, net)[0, 1]:.2f}"
    sym = (e_sym[0, 0], e_sym[1, 1], e_sym[2, 2], e_sym[0, 1], e_sym[0, 2], e_sym[1, 2])
    up_col = ""
    if o.bias_ref:
        ref = np.array([float(v) for v in o.bias_ref.split(",")])
        span = lambda tt: ((tt - t[0]) * 1e-9 >= o.late_from) & ((tt - t[0]) * 1e-9 <= o.late_to)  # noqa: E731
        up = rg[np.flatnonzero(span(tg))].inv().apply([0.0, 0.0, 1.0]).mean(axis=0)
        up_col = f" bg_up_late={((bg[span(t)] * DEG_MIN - ref) @ up).mean():.2f}"
    print(
        f"bg_off={off:.2f} bg_err_p90={p90:.2f} yaw_dr_gap={gap:.2f} gyro_floor={floor:.2f} {turn_cols} "
        f"e_sym={','.join(f'{v * 1e3:.2f}' for v in sym)}{up_col}"
    )
    if o.write_factory:
        path = os.path.join(o.data, "..", "factory", f"{o.seq}.factory.json")
        factory = json.load(open(path))
        imu = next(c for c in factory["ImuCalibrations"] if c["Label"] == FACTORY_IMU_LABEL)
        rect = np.array(imu["Gyroscope"]["Model"]["RectificationMatrix"])
        imu["Gyroscope"]["Model"]["RectificationMatrix"] = (rect @ (np.eye(3) + e_sym)).tolist()
        json.dump(factory, open(o.write_factory, "w"), indent=1)


if __name__ == "__main__":
    main()
