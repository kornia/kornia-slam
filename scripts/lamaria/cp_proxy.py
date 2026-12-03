"""CP score proxy from pose errors alone, without the evaluator's triangulation.

usage: cp_proxy.py TRAJ PGT_IMU_TXT CP_JSON PGT_SPARSE_NPY

TRAJ and PGT_IMU_TXT are world_from_imu (8 columns). CP_JSON is the window's control points
(check.sh writes it as cp.json). PGT_SPARSE_NPY is the evaluator's result for pseudo-GT scored as
cam0 (`sparse_eval_result.npy`, 100.0 on all 11 sequences): its triangulated points are the
control points in the pseudo-GT world. Each point is moved by T_est T_pgt^-1 at its observation
stamps (the move is taken at the exact common stamps and interpolated between them), averaged,
then a Sim3 to the surveyed points (xy weighted, height only where surveyed, as the evaluator's
covariances do) and the evaluator's 2D error curve. Prints `cp_proxy=<score>`.
On 25 saved 1_19 runs it is within 0.2 points of the real score (S7 redesign 4, fact 2).
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from speed_check import cp_score, table, umeyama  # noqa: E402

MATCH_NS = 1_000_000  # the evaluator's pose association


def poses(path):
    t, v = table(path, width=8)
    return t, Rotation.from_quat(v[:, 3:7]), v[:, 0:3]


def moved_points(est, pgt, x):
    """x (pseudo-GT world) seen through T_est T_pgt^-1 at each common stamp."""
    (te, re, pe), (tg, rg, pg) = est, pgt
    common, i, j = np.intersect1d(te, tg, return_indices=True)
    local = rg[j].inv().apply(x - pg[j])
    return common, re[i].apply(local) + pe[i]


def fit_sim3(src, dst, w):
    """Sim3 minimising the whitened residuals w * (s R src + t - dst)."""
    usable = w[:, 2] > 0
    c, r, t = umeyama(src[usable], dst[usable]) if usable.sum() >= 3 else umeyama(src, dst)

    def res(x):
        rot = Rotation.from_rotvec(x[0:3])
        return (w * (np.exp(x[6]) * rot.apply(src) + x[3:6] - dst)).ravel()

    x0 = np.concatenate([Rotation.from_matrix(r).as_rotvec(), t, [np.log(c)]])
    x = least_squares(res, x0).x
    return np.exp(x[6]) * Rotation.from_rotvec(x[0:3]).apply(src) + x[3:6]


def main(traj, pgt_imu, cp_json, sparse_npy):
    est, pgt = poses(traj), poses(pgt_imu)
    d = json.load(open(cp_json))
    # Our own evaluator output (it pickles a pycolmap Sim3d), not downloaded data.
    summary = np.load(sparse_npy, allow_pickle=True).item()["cp_summary"].values()
    by_name = {cp["name"]: cp for cp in summary}
    est_t = est[0]
    src, dst, w = [], [], []
    for name, cp in d["control_points"].items():
        ref = by_name.get(name)
        if ref is None:
            continue
        cov = np.diag(np.asarray(ref["covariance"], dtype=float))
        dst.append(np.asarray(ref["topo"], dtype=float))
        w.append(np.where(cov < 1e6, 1.0 / np.sqrt(cov), 0.0))
        if ref["triangulated"] is None:
            src.append(np.full(3, np.nan))
            continue
        stamps = np.array([d["images"][n]["timestamp"] for n in cp["image_names"]], dtype=np.int64)
        k = np.clip(np.searchsorted(est_t, stamps), 1, len(est_t) - 1)
        posed = np.minimum(np.abs(est_t[k] - stamps), np.abs(est_t[k - 1] - stamps)) <= MATCH_NS
        tc, y = moved_points(est, pgt, np.asarray(ref["triangulated"], dtype=float))
        stamps = stamps[posed & (stamps >= tc[0]) & (stamps <= tc[-1])] if len(tc) else stamps[:0]
        if len(stamps) == 0:
            src.append(np.full(3, np.nan))
            continue
        tq = (stamps - tc[0]) * 1e-9
        src.append(np.array([np.interp(tq, (tc - tc[0]) * 1e-9, y[:, a]).mean() for a in range(3)]))
    src, dst, w = np.array(src), np.array(dst), np.array(w)
    ok = ~np.isnan(src).any(axis=1)
    err = np.full(len(src), 1e6)
    if ok.sum() >= 3:
        err[ok] = np.linalg.norm((fit_sim3(src[ok], dst[ok], w[ok]) - dst[ok])[:, :2], axis=1)
    print(f"cp_proxy={cp_score(err):.1f}" if len(err) else "cp_proxy=NA")


if __name__ == "__main__":
    main(*sys.argv[1:])
