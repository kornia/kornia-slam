"""SLAM Dunk rebuild: revisit edges from seed positions and PnP (paper Table 5).

usage: revisit.py SEED FRONT OUT [--pgt PGT_IMU]

FRONT is frontend.py's OUT prefix (FRONT.tracks.npz, FRONT.desc.npz). Candidates use the SEED
keyframe positions only: for keyframe a, earlier keyframes b more than 30 s before and within the
band (default 0-25 m); one per 20 s bin of b's time (the nearest), at most 8 per a (the nearest
bins). The chance control runs the same rule on pairs 60-150 m apart.
Verification: b's triangulated landmarks (in b's seed body frame, one descriptor per observation
at b) against a's keypoints, per camera of a: mutual NN, ratio 0.78, L2 <= 0.7, then PnP RANSAC
at 0.008 on normalised rays; kept with >= 18 inliers and >= 35 % of the matches (the better camera).
The edge is T_b^-1 T_a (body). Writes OUT.npz (edges, read by pgo.py) and, with --pgt, OUT.diag.txt:
the pGT columns are diagnostics only and never written into OUT.npz.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from frontend import mutual

GAP_S, BIN_S, PER_KF = 30.0, 20.0, 8
PNP_RAD, MIN_INL, MIN_SHARE = 0.008, 18, 0.35
BAND, CONTROL = (0.0, 25.0), (60.0, 150.0)  # m between the seed positions: tested, chance control
OUTLIER_M = 1.0  # diagnostic: an edge whose translation is this far from pGT's


def poses_at(path, ns):
    """world_from_body at ns: slerp / linear between the file's stamps."""
    v = np.loadtxt(path)
    v = v[np.argsort(v[:, 0])]
    t = (v[:, 0] - v[0, 0]) * 1e-9
    q = (ns - v[0, 0]) * 1e-9
    ok = (q >= t[0]) & (q <= t[-1])
    r = Slerp(t, Rotation.from_quat(v[:, 4:8]))(np.clip(q, t[0], t[-1]))
    p = np.c_[[np.interp(q, t, v[:, 1 + k]) for k in range(3)]].T
    return r, p, ok


def candidates(t, p, lo, hi):
    """(a, b) with b earlier by > 30 s and lo <= |p_a - p_b| < hi; per a the nearest b of each
    20 s bin, at most 8 bins (the nearest)."""
    out = []
    for a in range(len(t)):
        b = np.where((t[a] - t > GAP_S))[0]
        d = np.linalg.norm(p[b] - p[a], axis=1)
        keep = (d >= lo) & (d < hi)
        b, d = b[keep], d[keep]
        best = {}
        for j, dj in zip(b, d):
            k = int(t[j] // BIN_S)
            if k not in best or dj < best[k][1]:
                best[k] = (j, dj)
        for j, _ in sorted(best.values(), key=lambda x: x[1])[:PER_KF]:
            out.append((a, j))
    return out


class Front:
    def __init__(self, prefix):
        z = np.load(f"{prefix}.tracks.npz")
        self.ns, self.kf, self.cam, self.bear = z["kf_ns"], z["kp_kf"], z["kp_cam"], z["kp_bear"]
        self.cam_from = z["cam_from"]  # body_from_cam per camera
        self.desc = np.load(f"{prefix}.desc.npz")["desc"].astype(np.float32)
        valid = z["valid"][z["obs_track"]]
        self.lm_kp, self.lm_track, self.xyz = z["obs_kp"][valid], z["obs_track"][valid], z["xyz"]
        self.lm_kf = self.kf[self.lm_kp]

    def landmarks_at(self, b):
        """Landmark rows observed at keyframe b: (world xyz, descriptor of that observation)."""
        m = self.lm_kf == b
        return self.xyz[self.lm_track[m]], self.desc[self.lm_kp[m]]

    def keypoints(self, a, c):
        m = (self.kf == a) & (self.cam == c)
        return self.bear[m], self.desc[m]


def verify(front, rb, pb, a, b):
    """(body b_from_a as 4x4, inliers, share) of the better camera of a, or None."""
    xw, db = front.landmarks_at(b)
    if len(xw) < MIN_INL:
        return None
    xb = rb.inv().apply(xw - pb)
    best = None
    for c in range(2):
        bear, da = front.keypoints(a, c)
        m = mutual(db, da)
        if len(m) < MIN_INL:
            continue
        img = bear[m[:, 1], :2] / bear[m[:, 1], 2:]
        ok, rvec, tvec, inl = cv2.solvePnPRansac(xb[m[:, 0]], img, np.eye(3), None, iterationsCount=1000,
                                                 reprojectionError=PNP_RAD, confidence=0.999)
        n = 0 if not ok or inl is None else len(inl)
        if n >= MIN_INL and n >= MIN_SHARE * len(m) and (best is None or n > best[1]):
            cam_from_b = np.eye(4)
            cam_from_b[:3, :3], cam_from_b[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
            best = (np.linalg.inv(cam_from_b) @ np.linalg.inv(front.cam_from[c]), n, n / len(m))
    return best


def run(front, r, p, pairs):
    rows = []
    for a, b in pairs:
        v = verify(front, r[b], p[b], a, b)
        if v is not None:
            rows.append((a, b, v[0], v[1], v[2]))
    return rows


def rel(r, p, a, b):
    """body b_from_a."""
    t = np.eye(4)
    t[:3, :3] = (r[b].inv() * r[a]).as_matrix()
    t[:3, 3] = r[b].inv().apply(p[a] - p[b])
    return t


def main():
    ap = argparse.ArgumentParser()
    for name in ("seed", "front", "out"):
        ap.add_argument(name)
    ap.add_argument("--pgt")
    args = ap.parse_args()
    cv2.setNumThreads(2)
    front = Front(args.front)
    r, p, _ = poses_at(args.seed, front.ns)
    t = (front.ns - front.ns[0]) * 1e-9
    tested = candidates(t, p, *BAND)
    control = candidates(t, p, *CONTROL)
    edges, ctrl = run(front, r, p, tested), run(front, r, p, control)
    dist = lambda rows: np.array([np.linalg.norm(p[a] - p[b]) for a, b, *_ in rows])
    d_t, d_e = dist(tested), dist(edges)
    rate = len(ctrl) / max(len(control), 1)
    n5, t5 = int((d_e >= 5).sum()), int((d_t >= 5).sum())
    np.savez(f"{args.out}.npz", a_ns=np.array([front.ns[a] for a, *_ in edges], np.int64),
             b_ns=np.array([front.ns[b] for _, b, *_ in edges], np.int64),
             b_from_a=np.array([e[2] for e in edges]).reshape(-1, 4, 4), inliers=np.array([e[3] for e in edges]),
             share=np.array([e[4] for e in edges]), seed_dist=d_e)
    line = (f"[sd_revisit] keyframes={len(t)} tested={len(tested)} verified={len(edges)} "
            f"verified_ge5m={n5} (tested {t5}) control_tested={len(control)} control_verified={len(ctrl)} "
            f"net_ge5m={n5 - rate * t5:.1f} inliers_med={np.median([e[3] for e in edges]) if edges else 0:.0f} "
            f"share_med={np.median([e[4] for e in edges]) if edges else 0:.2f}")
    if args.pgt:  # diagnostics: pGT never feeds the edges
        rg, pg, cover = poses_at(args.pgt, front.ns)
        err = []
        with open(f"{args.out}.diag.txt", "w") as f:
            f.write("a_ns b_ns seed_dist pgt_dist inliers share err_t err_r_deg seed_err_t control\n")
            for rows, is_ctrl in ((edges, 0), (ctrl, 1)):
                for a, b, z, n, s in rows:
                    g, s0 = rel(rg, pg, a, b), rel(r, p, a, b)
                    if not (cover[a] and cover[b]):
                        continue
                    et = np.linalg.norm(z[:3, 3] - g[:3, 3])
                    er = np.degrees(Rotation.from_matrix(g[:3, :3].T @ z[:3, :3]).magnitude())
                    f.write(f"{front.ns[a]} {front.ns[b]} {np.linalg.norm(p[a] - p[b]):.3f} "
                            f"{np.linalg.norm(pg[a] - pg[b]):.3f} {n} {s:.3f} {et:.3f} {er:.3f} "
                            f"{np.linalg.norm(s0[:3, 3] - g[:3, 3]):.3f} {is_ctrl}\n")
                    if not is_ctrl:
                        err.append((et, er, np.linalg.norm(s0[:3, 3] - g[:3, 3])))
        e = np.array(err).reshape(-1, 3)
        if len(e):
            line += (f" pgt_scored={len(e)} err_t_med={np.median(e[:, 0]):.3f} err_r_med={np.median(e[:, 1]):.2f}deg "
                     f"outliers_gt{OUTLIER_M:g}m={(e[:, 0] > OUTLIER_M).mean():.3f} seed_err_t_med={np.median(e[:, 2]):.3f}")
    print(line + f" -> {args.out}.npz")


if __name__ == "__main__":
    main()
