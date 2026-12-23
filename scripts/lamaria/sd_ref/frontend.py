"""SLAM Dunk rebuild: RootSIFT descriptor tracks on the pinhole crops or the raw images (paper Table 5).

usage: frontend.py DATA SEQ SEED OUT [--start S] [--end E] [--raw]

Keyframes are SEED stamps every max(0.6 s, T / 1500) inside [S, E] (s from the first cam0 image).
Per keyframe and camera: OpenCV SIFT (900, contrast 0.006, edge 12) on the pinhole crop (`asl`,
758x572), RootSIFT, bearings through the pinhole_calibrations K. With --raw: on the 640x480 fisheye
image (`asl_raw`, raw_keyframes.py), bearings through the aria_calibrations Fisheye624 model.
Matches: same camera at keyframe lags 1, 2, 4, 8, 16, 32 and cam0-cam1 at each keyframe; mutual
nearest neighbours, ratio 0.78, RootSIFT L2 <= 0.7; essential-matrix RANSAC at 0.004 on
normalised rays (x/z, y/z). Union-find tracks (a track with two keypoints in one image is
dropped), triangulated at the SEED poses (world_from_imu). The seed enters only here; pGT never.
Writes OUT.tracks.npz (keypoints, observations, landmarks) and OUT.desc.npz (float16 RootSIFT).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from sift_tracks import Fisheye624, body_from_cam, find, image_paths, root

LAGS = (1, 2, 4, 8, 16, 32)
RATIO, MAX_L2, RANSAC = 0.78, 0.7, 0.004
MIN_Z = 0.1  # bearings closer than 84 deg to the image plane do not fit the x/z, y/z essential solve
# Fill (paper silent): a landmark keeps observations within the PnP threshold of its rays and
# needs 1 deg of parallax, so far points do not enter the revisit PnP with an unknown depth.
TRI_RAD, MIN_PARALLAX = 0.008, np.deg2rad(1.0)
BF = cv2.BFMatcher(cv2.NORM_L2)


class Pinhole:
    """pinhole_calibrations PINHOLE: params fx fy cx cy, no distortion."""

    def __init__(self, params):
        self.f, self.c = np.array(params[:2], float), np.array(params[2:4], float)

    def unproject(self, px):
        b = np.c_[(px - self.c) / self.f, np.ones(len(px))]
        return b / np.linalg.norm(b, axis=1)[:, None]


def keyframes(stamps, t0, start, end):
    """SEED stamps every max(0.6 s, T / 1500) in the window (Table 5)."""
    ns = np.array(sorted(s for s in stamps if t0 + start * 1e9 <= s <= t0 + end * 1e9))
    gap = max(0.6, (ns[-1] - ns[0]) * 1e-9 / 1500)
    out = []
    for t in ns:
        if not out or t - out[-1] >= gap * 1e9 - 1e6:  # 1 ms slack: 20 Hz stamps jitter
            out.append(t)
    return np.array(out, np.int64), gap


def mutual(da, db):
    """Mutual nearest neighbours passing the ratio test and the L2 gate, as (i, j)."""
    if len(da) < 2 or len(db) < 2:
        return np.zeros((0, 2), int)
    back = {m.queryIdx: m.trainIdx for m in BF.match(db, da)}
    out = [(m.queryIdx, m.trainIdx) for m, n in (p for p in BF.knnMatch(da, db, k=2) if len(p) == 2)
           if m.distance < RATIO * n.distance and m.distance <= MAX_L2 and back.get(m.trainIdx) == m.queryIdx]
    return np.array(out, int).reshape(-1, 2)


def essential_inliers(ba, bb):
    """Mask of the essential-matrix RANSAC inliers on normalised rays; None when it fails."""
    if len(ba) < 5:
        return None
    a, b = ba[:, :2] / ba[:, 2:], bb[:, :2] / bb[:, 2:]
    try:
        e, mask = cv2.findEssentialMat(a, b, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=RANSAC)
    except cv2.error:  # degenerate 5-point sample
        return None
    return None if e is None or mask is None else mask.ravel().astype(bool)


def triangulate(origins, dirs):
    """Least-squares point closest to the rays (unit dirs)."""
    a, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in zip(origins, dirs):
        p = np.eye(3) - np.outer(d, d)
        a += p
        b += p @ o
    return np.linalg.lstsq(a, b, rcond=None)[0]


def seed_poses(path):
    v = np.loadtxt(path)
    return {int(r[0]): (Rotation.from_quat(r[4:8]).as_matrix(), r[1:4]) for r in v}


def landmark(obs, cams, kf_pose, bear):
    """Triangulate one track; returns (xyz, kept observation mask) or (None, mask)."""
    o, d = [], []
    for k, c in obs:
        rw, pw = kf_pose[k]
        rc, pc = cams[c][:3, :3], cams[c][:3, 3]
        o.append(rw @ pc + pw)
        d.append(rw @ rc @ bear[(k, c)])
    o, d = np.array(o), np.array(d)
    keep = np.ones(len(o), bool)
    for _ in range(2):
        if keep.sum() < 2:
            return None, keep
        x = triangulate(o[keep], d[keep])
        v = x - o
        cos = (v * d).sum(1) / np.maximum(np.linalg.norm(v, axis=1), 1e-12)
        keep = (np.arccos(np.clip(cos, -1, 1)) <= TRI_RAD) & ((v * d).sum(1) > 0)
    rays = v[keep] / np.linalg.norm(v[keep], axis=1)[:, None]
    if keep.sum() < 2 or np.arccos(np.clip((rays @ rays.T).min(), -1, 1)) < MIN_PARALLAX:
        return None, keep
    return x, keep


def check_same_focal(aria, pinhole):
    """The solver's raw pixel noise (`raw_fisheye_noise`) takes the raw image and the crop to have one focal length."""
    for c in range(2):
        raw, crop = aria[f"cam{c}"]["params"][:2], pinhole[f"cam{c}"]["params"][:2]
        assert np.allclose(raw, crop, rtol=1e-6, atol=0), f"cam{c}: raw focal {raw} differs from the crop's {crop}"


def main():
    ap = argparse.ArgumentParser()
    for name in ("data", "seq", "seed", "out"):
        ap.add_argument(name)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--raw", action="store_true")
    args = ap.parse_args()
    cv2.setNumThreads(2)
    data, seq = args.data, args.seq
    cal = json.load(open(f"{data}/{seq}/pinhole_calibrations/{seq}.json"))  # the crops keep the raw T_b_s
    model = [Pinhole(cal[f"cam{c}"]["params"]) for c in range(2)]
    folder = "asl"
    if args.raw:
        aria = json.load(open(f"{data}/{seq}/aria_calibrations/{seq}.json"))
        check_same_focal(aria, cal)
        model, folder = [Fisheye624(aria[f"cam{c}"]["params"]) for c in range(2)], "asl_raw"
    cams = [body_from_cam(cal, c) for c in range(2)]
    poses = seed_poses(args.seed)
    t0 = min(int(r.split(",")[0]) for r in open(f"{data}/{seq}/asl/{seq}/aria/cam0/data.csv") if r[0].isdigit())
    ns, gap = keyframes(poses, t0, args.start, args.end)
    n = len(ns)
    sift = cv2.SIFT_create(900, contrastThreshold=0.006, edgeThreshold=12)
    tic = time.perf_counter()
    kp = {"kf": [], "cam": [], "px": [], "bear": [], "size": [], "desc": []}
    span, near_plane = {}, 0  # span[(k, c)] = (first, last) global keypoint index
    for c in range(2):
        for k, path in enumerate(image_paths(data, seq, ns, c, folder)):
            pts, ds = sift.detectAndCompute(cv2.imread(path, cv2.IMREAD_GRAYSCALE), None)
            px = np.array([p.pt for p in pts], float).reshape(-1, 2)
            b = model[c].unproject(px) if len(px) else np.zeros((0, 3))
            ok = b[:, 2] > MIN_Z
            near_plane += int((~ok).sum())
            first = sum(len(x) for x in kp["kf"])
            for key, val in (("kf", np.full(ok.sum(), k)), ("cam", np.full(ok.sum(), c)), ("px", px[ok]),
                             ("bear", b[ok]), ("size", np.array([p.size for p in pts])[ok] if len(pts) else np.zeros(0)),
                             ("desc", root(ds[ok]) if ds is not None else np.zeros((0, 128), np.float32))):
                kp[key].append(val)
            span[(k, c)] = (first, first + int(ok.sum()))
    kp = {key: np.concatenate(v) for key, v in kp.items()}
    t_extract = time.perf_counter() - tic

    tic = time.perf_counter()
    parent, n_match, n_inl, per_lag, failed = {}, 0, 0, {lag: 0 for lag in (*LAGS, "stereo")}, 0
    pairs = [((k, c), (k + lag, c), lag) for c in range(2) for k in range(n) for lag in LAGS if k + lag < n]
    pairs += [((k, 0), (k, 1), "stereo") for k in range(n)]
    for a, b, lag in pairs:
        (a0, a1), (b0, b1) = span[a], span[b]
        m = mutual(kp["desc"][a0:a1], kp["desc"][b0:b1]) + [a0, b0]
        mask = essential_inliers(kp["bear"][m[:, 0]], kp["bear"][m[:, 1]]) if len(m) else None
        failed += len(m) >= 5 and mask is None
        n_match += len(m)
        inl = m[mask] if mask is not None else m[:0]
        n_inl += len(inl)
        per_lag[lag] += len(inl)
        for i, j in inl:
            ri, rj = find(parent, int(i)), find(parent, int(j))
            parent[max(ri, rj)] = min(ri, rj)
    t_match = time.perf_counter() - tic

    groups = {}
    for node in list(parent):
        groups.setdefault(find(parent, node), []).append(node)
    tracks = [sorted(g) for g in groups.values()
              if len({(kp["kf"][i], kp["cam"][i]) for i in g}) == len(g)]
    kf_pose = [poses[int(t)] for t in ns]
    bear = kp["bear"]
    obs_track, obs_kp, xyz, valid, kept = [], [], [], [], 0
    for t, g in enumerate(tracks):
        x, keep = landmark([(kp["kf"][i], kp["cam"][i]) for i in g], cams, kf_pose,
                           {(kp["kf"][i], kp["cam"][i]): bear[i] for i in g})
        obs_track += [t] * len(g)
        obs_kp += g
        xyz.append(x if x is not None else np.full(3, np.nan))
        valid.append(x is not None)
        kept += int(keep.sum()) if x is not None else 0
    lens = np.array([len(g) for g in tracks])
    seen = len({(kp["kf"][i]) for g in tracks for i in g})
    np.savez(f"{args.out}.tracks.npz", kf_ns=ns, kp_kf=kp["kf"], kp_cam=kp["cam"], kp_px=kp["px"],
             kp_bear=kp["bear"], kp_size=kp["size"], obs_track=np.array(obs_track, int), obs_kp=np.array(obs_kp, int),
             xyz=np.array(xyz).reshape(-1, 3), valid=np.array(valid, bool), cam_from=np.array(cams),
             model="fisheye624" if args.raw else "pinhole")
    np.savez(f"{args.out}.desc.npz", desc=kp["desc"].astype(np.float16))
    print(f"[sd_frontend] {seq} {args.start:g}-{args.end:g}s keyframes={n} gap={gap:.3f}s "
          f"keypoints_per_image={len(kp['kf']) / (2 * n):.0f} near_plane_dropped={near_plane} "
          f"mutual_matches={n_match} inliers={n_inl} inlier_share={n_inl / max(n_match, 1):.3f} "
          f"per_lag={per_lag} ransac_failed={failed} tracks={len(tracks)} dropped={len(groups) - len(tracks)} "
          f"tracks_per_keyframe={len(tracks) / n:.1f} obs_per_track={lens.mean():.2f} "
          f"landmarks={int(np.sum(valid))} landmark_obs={kept} keyframes_with_tracks={seen} "
          f"extract={t_extract:.0f}s match={t_match:.0f}s -> {args.out}.tracks.npz")


if __name__ == "__main__":
    main()
